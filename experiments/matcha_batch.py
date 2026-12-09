"""Run, resume and verify one or more frozen MAtCha scene comparisons on the cluster."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import fmean
import zipfile

from e1.io import read_json, sha, write_json
from . import stability


DEV = (24,37,40,106)
INDEPENDENT = (55,63,65,69,83,97)
GROUPS = ("shared_native","full_spatial","full_selected","depth_spatial","depth_selected")
STAGES = ("prepare","sfm","align","views","charts","budget","native","shared","score")


@contextmanager
def shared_record(base, name):
    import fcntl
    base.mkdir(parents=True,exist_ok=True)
    with (base/(name+".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        yield


def event(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(utc=datetime.now(timezone.utc).isoformat(), **values)
    line = json.dumps(row, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as f:
        print(line,file=f,flush=True)
    print(line,flush=True)


def setup_protocol(a):
    base=a.root/"runs/round2_matcha"
    code=Path(__file__).resolve().parent
    spec=dict(development=DEV, independent=INDEPENDENT, reference=25, input_views=[22,25,28],
              groups=GROUPS, requested_initial_count=100000, calibration_scan=a.dev_scan,
              train_iterations=7000, densify_until=3500, output_unit="metres",
              source_code={p.name:sha(p) for p in sorted(code.glob("matcha_*.py"))})
    spec=json.loads(json.dumps(spec))
    with shared_record(base,"protocol"):
        path=base/"protocol.json"
        if path.exists() and read_json(path)!=spec:
            old=read_json(path)
            before=dict(spec["source_code"])
            before["matcha_views.py"]="293c582fa732d9f8f9ae1caa21b292ef524de5eef82e2b8e419fe42278303413"
            before["matcha_batch.py"]="dad0610345d2206d0fce0779fd080a344193db0bb202dbe861a155dc1d37f60c"
            if old!={**spec,"source_code":before}:
                raise ValueError("Frozen settings/code differ; select a separate task root")
            write_json(base/"export-log-fix.json",dict(frozen=sha(path), exporter=spec["source_code"]["matcha_views.py"],
                       driver=spec["source_code"]["matcha_batch.py"], change="repair completed export event only"))
        if not path.exists():
            write_json(path,spec)
    return base,sha(path)


def summarize(a,base,spec):
    with shared_record(base,"summary"):
        result={"protocol":spec,"expected":list(INDEPENDENT),"stages":{}}
        for stage in ("initial","final"):
            rows={}
            for scan in INDEPENDENT:
                result_dir=a.root/"e2"/f"scan{scan}"/"metrics"/stage
                rows[str(scan)]={}
                for group in (("native",*GROUPS) if stage=="final" else GROUPS):
                    file=result_dir/group/"metrics.json"
                    if file.exists():
                        m=read_json(file)
                        rows[str(scan)][group]={k:m[k] for k in ("accuracy_mm","completeness_mm","chamfer_mm",
                            "prediction_points_retained","scan_points_retained")}
            pairs={}
            for start,end in (("shared_native","full_spatial"),("full_spatial","full_selected"),
                              ("shared_native","depth_spatial"),("depth_spatial","depth_selected")):
                diffs={s:r[end]["chamfer_mm"]-r[start]["chamfer_mm"] for s,r in rows.items() if start in r and end in r}
                info=dict(n=len(diffs),missing=[s for s in rows if s not in diffs],paired_difference_mm=diffs)
                if len(diffs)==len(INDEPENDENT):
                    info.update(macro_difference_mm=fmean(diffs.values()),
                                leave_one_out_mm={s:fmean(x for k,x in diffs.items() if k!=s) for s in diffs})
                pairs[start+"_to_"+end]=info
            result["stages"][stage]=dict(per_scan=rows,pairs=pairs)
        write_json(base/"summary.json",result)


class SceneRun:
    def __init__(self,a,scan,base,spec):
        self.a=a
        self.scan=scan
        self.base=base
        self.spec=spec
        self.scene=a.root/"e2"/f"scan{scan}"
        self.inp=self.scene/"input"
        self.native=self.scene/"native"
        self.logs=self.scene/"logs"
        self.logs.mkdir(parents=True,exist_ok=True)
        self.events=self.scene/"events.jsonl"
        self.views={v:a.root/f"runs/matcha-views/scan{scan}/ref{v}/camera{v}.npz" for v in (22,25,28)}

    def invoke(self,label,module,args,features=False):
        interpreter=self.a.features_python if features else self.a.matcha_python
        command=[str(interpreter),"-u","-m","experiments."+module,*map(str,args)]
        env=os.environ.copy()
        source=str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"]=os.pathsep.join(filter(None,[source,env.get("PYTHONPATH")]))
        env["PYTHONUNBUFFERED"]="1"
        dest=self.logs/(label+".log")
        event(self.events,scan=self.scan,group=label,status="started",command=command,log=str(dest),protocol=self.spec)
        with dest.open("ab",buffering=0) as stream:
            proc=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=self.scene)
        if proc.returncode:
            event(self.events,scan=self.scan,group=label,status="failed",returncode=proc.returncode,log=str(dest))
            raise RuntimeError(f"{label} failed with {proc.returncode}, see {dest}")
        event(self.events,scan=self.scan,group=label,status="complete",log=str(dest))

    def official(self,label,stage,scene,out,*extra):
        self.invoke(label,"matcha_stage",[stage,"--root",self.a.allowed_root,"--repo",self.a.repo,
                                        "--scene",scene,"--out",out,*extra])

    def chart_scene(self,group):
        return self.native if group in ("native","shared_native") else self.scene/"charts"/group

    def chart_mesh(self,group):
        scene=self.chart_scene(group)
        dest=self.scene/"initial_meshes"/(group+".ply")
        meta=dest.with_suffix(".json")
        if (meta.exists() and dest.exists() and read_json(meta)["mesh"]==sha(dest) and
                read_json(meta)["charts"]==sha(scene/"charts_data.npz")):
            return dest
        self.invoke("chart_mesh_"+group,"matcha_mesh",["chart","--repo",self.a.repo,"--scene",scene,"--out",dest])
        return dest

    def budget(self):
        target=self.base/"gaussian_budget.json"
        with shared_record(self.base,"budget"):
            if target.exists():
                value=read_json(target)
                if value["protocol"]!=self.spec or value["scan"]!=self.a.dev_scan:
                    raise ValueError("Gaussian budget belongs to another protocol")
                return value["count"]
            if self.scan!=self.a.dev_scan:
                raise ValueError(f"Run charts and budget on declared development scan {self.a.dev_scan} first")
            counts={}
            hashes={}
            for group in GROUPS:
                mesh=self.chart_mesh(group)
                meta=read_json(mesh.with_suffix(".json"))
                counts[group]=int(meta["faces"])
                hashes[group]=meta["mesh"]
            # The pinned native constructor uses one Gaussian per accepted face.
            count=min(100000,min(counts.values()))
            if count <= 0:
                raise ValueError("One development chart group has no admissible triangle")
            write_json(target,dict(protocol=self.spec,scan=self.scan,count=count,faces=counts,mesh_hashes=hashes))
            event(self.events,scan=self.scan,group="gaussian_budget",status="complete",count=count,counts=counts)
            return count

    def run_group(self,group):
        scene=self.chart_scene(group)
        model=self.scene/"models"/group
        mesh=self.scene/"final_meshes"/group
        extra=[] if group=="native" else ["--initial-count",self.budget()]
        if self.a.resume and not (model/"round2-refine.json").exists():
            checkpoints=[k for k in range(1000,7000,1000) if (model/f"chkpnt{k}.pth").exists()]
            for k in reversed(checkpoints):
                try:
                    with zipfile.ZipFile(model/f"chkpnt{k}.pth") as z:
                        if z.testzip() is not None:
                            continue
                    extra+=["--resume-from",k]
                    break
                except zipfile.BadZipFile:
                    continue
        self.official("refine_"+group,"refine",scene,model,*extra)
        self.official("mesh_"+group,"mesh",scene,mesh,"--model",model)
        final=mesh/"tetra_mesh_binary_search_7.ply"
        event(self.events,scan=self.scan,group=group,status="mesh_complete",mesh=str(final),sha256=sha(final))

    def score(self):
        if not self.a.evaluator:
            raise ValueError("score requires a pinned DTUeval-python eval.py passed with --evaluator")
        dataset=self.a.root/"data/dtu_mesh_eval"
        self.invoke("fetch_masks_points","matcha_mesh",["fetch","--dataset",dataset,"--scans",self.scan],features=True)
        pfm=self.a.root/f"data/audit/scan{self.scan}_25.pfm"
        if not pfm.exists():
            self.invoke("fetch_depth","matcha_mesh",["pfm","--root",self.a.root,"--scan",self.scan],features=True)
        for stage in ("initial","final"):
            meshargs=[]
            for group in ("native",*GROUPS):
                if stage=="initial":
                    if group=="native":
                        continue
                    mesh=self.chart_mesh(group)
                else:
                    mesh=self.scene/"final_meshes"/group/"tetra_mesh_binary_search_7.ply"
                dest=self.scene/"metrics"/stage/group
                self.invoke("score_"+stage+"_"+group,"matcha_mesh",
                            ["score","--mesh",mesh,"--dataset",dataset,"--eval-script",self.a.evaluator,
                             "--scan",self.scan,"--out",dest,"--workers",self.a.workers])
                meshargs+=["--mesh",group,mesh]
            self.invoke("visible_"+stage,"matcha_visible",
                        ["--scan",self.scan,"--input",self.inp,"--reference",self.views[25],"--pfm",pfm,
                         *meshargs,"--out",self.scene/"metrics"/stage/"visible"])

    def run(self,stage):
        if stage=="prepare":
            self.invoke("prepare","matcha_input",["--source",self.a.root/f"data/scan{self.scan}","--out",self.inp],features=True)
        elif stage=="sfm":
            self.official(stage,stage,self.inp,self.native)
        elif stage=="align":
            self.official(stage,stage,self.native,self.native)
        elif stage=="views":
            if self.scan in INDEPENDENT and not (self.a.root/f"runs/round2_depth/scan{self.scan}/frozen.json").exists():
                self.invoke("depth25_freeze","round2_depth",["freeze","--root",self.a.root],features=True)
                self.invoke("depth25_predict","round2_depth",["predict","--root",self.a.root,"--scan",self.scan],features=True)
            for ref in (25,22,28):
                self.invoke(f"depth{ref}","matcha_views",["--root",self.a.root,"--scan",self.scan,"--ref",ref],features=True)
        elif stage=="charts":
            for method in ("spatial","selected"):
                dest=self.chart_scene("depth_"+method)
                fields=[]
                for v,p in self.views.items():
                    fields+=["--depth",v,p,method]
                self.invoke("depth_charts_"+method,"matcha_charts",["--input",self.inp,"--native-scene",self.native,
                            "--out",dest,*fields],features=True)
                self.invoke("full_charts_"+method,"matcha_full",["--input",self.inp,"--root",self.a.root,"--scan",self.scan,
                            "--shared-scene",dest,"--out",self.chart_scene("full_"+method)],features=True)
            for group in GROUPS:
                self.chart_mesh(group)
        elif stage=="budget":
            self.budget()
        elif stage=="native":
            self.run_group("native")
        elif stage=="shared":
            for group in GROUPS:
                self.run_group(group)
        else:
            self.score()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stages",nargs="+",choices=STAGES,default=list(STAGES))
    p.add_argument("--scans",nargs="+",type=int,choices=DEV+INDEPENDENT,required=True)
    p.add_argument("--dev-scan",type=int,choices=DEV,default=24)
    for name in ("root","repo","allowed-root","matcha-python","features-python"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--evaluator",type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--resume",action="store_true",help="Resume official optimizer; camera sample ordering restarts")
    a=p.parse_args()
    a.root=a.root.resolve(strict=True)
    a.allowed_root=a.allowed_root.resolve(strict=True)
    if a.allowed_root not in a.root.parents or a.allowed_root not in a.repo.resolve(strict=True).parents:
        p.error("Run and official code must be below the permitted server root")
    base,spec=setup_protocol(a)
    failed=[]
    for scan in sorted(dict.fromkeys(a.scans),key=lambda s:s!=a.dev_scan):
        r=SceneRun(a,scan,base,spec)
        stage=None
        try:
            with stability.writer(r.scene/"batch-lock"):
                for stage in a.stages:
                    r.run(stage)
                event(r.events,scan=scan,stages=a.stages,status="requested_stages_complete")
        except Exception as exc:
            failed.append(scan)
            event(r.events,scan=scan,stage=stage,status="batch_failed",error=str(exc))
        finally:
            summarize(a,base,spec)
    if failed:
        sys.exit("Failed scans: "+str(failed))


if __name__=="__main__":
    main()
