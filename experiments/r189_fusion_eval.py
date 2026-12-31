"""Paired T&T extraction ablation on the same sealed R189 20-camera Pile fields.

  "$MP" -Bu "$R/r189_fusion_eval.py" plan
  "$MP" -Bu "$R/r189_fusion_eval.py" build Barn
  (cd "$R/protocol183"; unset PYTHONPATH
   env/bin/python -Bu "$R/r189_fusion_eval.py" score Barn
   env/bin/python -Bu "$R/r189_fusion_eval.py" table --partial)
Use table without --partial for the final four-scene means. Build and score
accept multiple scenes and run serially. No training, display crop or masks.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time
import traceback
import numpy as np

ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330")
HERE = Path(__file__).absolute()
WORK = ROOT/"protocol183"
GROUP = "R189-Pile-TSDF-post"
SCENES = ("Truck", "Caterpillar", "Barn", "Ignatius")
PRF = ("precision", "recall", "f1")
MIB = 1024*1024
NOTE = ("Same 20-source Pile median depth and inputs. TSDF and component selection "
        "use the sealed probe parameters, across the entire mesh. No display "
        "selection, normals, masks, smoothing, hole filling or score-based selection. "
        "This is an extraction ablation, not DP-GS reconstruction. The scorer "
        "independently performs its standard registration for each mesh.")


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(p):
    p = Path(p)
    need(ROOT in p.parents and p.resolve()==p and not p.is_symlink(), p)
    return p


def sha(p, expected=None):
    h = hashlib.sha256()
    with safe(p).open("rb") as f:
        for b in iter(lambda:f.read(4*MIB),b""):
            h.update(b)
    result = h.hexdigest()
    need(expected is None or expected==result,"digest mismatch "+str(p))
    return result


def load(p, pin=None):
    sha(p,pin)
    return json.loads(p.read_bytes())


def save(p,obj):
    with safe(p).open("x") as f:
        json.dump(obj,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())


def singleton(folder,pattern):
    files = sorted(safe(folder).glob(pattern))
    need(len(files)==1,("expected one sealed artifact",folder,pattern,files))
    return safe(files[0])


def receipt(s):
    return singleton(WORK/"out/R189-Pile"/s,"eval-*/receipt.json")


def probe(s):
    return safe(ROOT/"video189/fusion1"/s/"probe.json")


def size(v,f):
    return 24*v+13*f+512


def remaining():
    # The mount may report cluster-wide space instead of our personal quota.
    # Count all partial builds and prior evaluations. Launch one scene at a time.
    budget=int(os.environ.get("R189_POST_MIB","2048"))*MIB
    need(0<budget<=2048*MIB,"post budget")
    used=0
    for folder in (ROOT/"out"/GROUP,WORK/"out"/GROUP,WORK/"tables189-fusion",ROOT/"logs189-fusion"):
        for file in safe(folder).rglob("*"):
            if file.is_file():
                used+=safe(file).stat().st_blocks*512
    return min(shutil.disk_usage(ROOT).free,budget-used)


def room(n):
    free=remaining()
    need(free>n+16*MIB,("insufficient post space in MiB",free//MIB,(n+16*MIB)//MIB+1))


def plan(scenes):
    sizes=[]
    for s in scenes:
        probe_data=load(probe(s))
        p=probe_data["post"]
        n=size(p["vertices"],p["triangles"])
        sizes.append((n,s))
        print("FUSION_PLAN",s,p["vertices"],p["triangles"],"binary MiB",round(n/MIB,2),
              "built",bool(list((ROOT/"out"/GROUP/s).glob("build-*/complete.json"))),flush=True)
    total=peak=0
    for n,s in sorted(sizes,reverse=True):
        peak=max(peak,total+2*n)
        total+=n
    print("BUILD_THEN_SCORE_EACH",*[s for n,s in sorted(sizes,reverse=True)],flush=True)
    print("MiB remaining, all final meshes, fresh serial peak incl 16 MiB reserve",
          *(round(n/MIB,2) for n in (remaining(),total,peak+16*MIB)),flush=True)


def provenance(s):
    # The native receipt fixes the attempt, irrespective of other training folders.
    rp=receipt(s)
    native=load(rp)
    seal=native["seal"]
    d=safe(Path(seal["attempt"]))
    need(d.parent==ROOT/"out/R189"/s and native["scene"]==s and native["method"]=="R189-Pile"
         and native["sources"]==20 and native["posed"],"native attempt")
    done=load(d/"complete.json",seal["complete_sha256"])
    pins=done["files"]
    mesh=d/"Pile/surface_world.ply"
    med=d/"Pile/median.npz"
    inp=d/"inputs.json"
    rec=load(inp,pins["inputs.json"])
    data=load(ROOT/"tnt20"/s/"input.json",seal["input_sha256"])
    q=load(probe(s))
    ident=q["identity"]
    need(rec["scene"]==data["scene"]==done["config"]["scene"]==ident["scene"]==s
         and done["config"]["sources"]==len(rec["cameras"])==len(data["photos"])==20
         and rec["input_sha256"]==seal["input_sha256"] and ident["camera_input"]==pins["inputs.json"]
         and str(mesh)==ident["mesh"]["mesh"]==native["mesh"]
         and ident["mesh"]["mesh_sha256"]==seal["mesh_sha256"]==pins["Pile/surface_world.ply"]
         and ident["median_depth"]==pins["Pile/median.npz"],"probe provenance")
    for p,c in zip(data["photos"],rec["cameras"]):
        need(p["name"]==c["name"] and p["sha256"]==c["sha256"] and
             p["K"]==c["native_K"] and p["E"]==c["original_w2c"],"input calibration")
    sha(mesh,seal["mesh_sha256"])
    sha(med,ident["median_depth"])
    need(q["post"]["triangles"]==q["cluster"]["kept_triangles"]>0 and q["post"]["vertices"]>0
         and q["tsdf"]["triangles"]==q["cluster"]["raw_triangles"]
         and len(q["per_camera"])==20,"incomplete TSDF probe")
    source=dict(scene=s,probe=str(probe(s)),probe_sha256=sha(probe(s)),receipt=str(rp),
                receipt_sha256=sha(rp),seal=seal,median_sha256=ident["median_depth"],
                camera_sha256=pins["inputs.json"])
    return source,med,rec,q


def clean(mesh,selected,q,gauge):
    x=np.asarray(mesh.vertices)
    f=np.asarray(mesh.triangles)[selected]
    need(len(f)==q["post"]["triangles"] and len(x)==q["tsdf"]["vertices"] and
         np.isfinite(x).all() and f.min()>=0 and f.max()<len(x),"raw mesh")
    used=np.zeros(len(x),bool)
    used[f]=True
    need(int(used.sum())==q["post"]["vertices"],"pre-clean post vertex count")
    # Same topological degeneracy criterion as Open3D remove_degenerate_triangles.
    good=(f[:,0]!=f[:,1]) & (f[:,0]!=f[:,2]) & (f[:,1]!=f[:,2])
    removed=int((~good).sum())
    f=f[good]
    need(len(f)>0,"empty after cleanup")
    used[:]=False
    used[f]=True
    remap=np.cumsum(used,dtype="i4")-1
    f=remap[f]
    src=x[used]
    scale,origin=float(gauge["scale"]),np.asarray(gauge["origin"],dtype=float)
    need(scale>0 and origin.shape==(3,) and f.min()==0 and f.max()==len(src)-1,"gauge or remap")
    world=src*scale+origin
    err=float(np.abs((world-origin)/scale-src).max())
    need(np.isfinite(world).all() and err<1.e-8,"world round trip")
    return world,f,dict(degenerate_faces=removed,unreferenced_vertices=len(x)-len(src),
                        solver_roundtrip_max=err,scale=scale,origin=origin.tolist())


def binary_mesh(o,p,x,f):
    # Binary double XYZ and int32 faces only. No normals, colors or raw TSDF copy.
    room(size(len(x),len(f)))
    header=("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
            "property double x\nproperty double y\nproperty double z\n"
            "element face %d\nproperty list uchar int vertex_indices\nend_header\n")%(len(x),len(f))
    with safe(p).open("xb") as h:
        h.write(header.encode("ascii"))
        x.astype("<f8",copy=False).tofile(h)
        for i in range(0,len(f),500000):
            a=f[i:i+500000]
            b=np.empty(len(a),dtype=[("n","u1"),("idx","<i4",(3,))])
            b["n"]=3
            b["idx"]=a
            b.tofile(h)
        h.flush()
        os.fsync(h.fileno())
    check=o.io.read_triangle_mesh(str(p))
    need(np.array_equal(np.asarray(check.vertices),x) and np.array_equal(np.asarray(check.triangles),f),
         "post mesh readback")
    return dict(vertices=len(x),faces=len(f),bytes=p.stat().st_size,sha=sha(p),
                coordinates="original input COLMAP",sources=20)


def built(s,src):
    cp=singleton(ROOT/"out"/GROUP/s,"build-*/complete.json")
    b=load(cp)
    mesh=cp.parent/"surface_world.ply"
    need(b["source"]==src and b["method"]==GROUP and b["world"]["sources"]==20 and
         not b["display_crop"] and b["world"]["bytes"]==mesh.stat().st_size,"wrong extraction")
    sha(mesh,b["world"]["sha"])
    return cp,b,mesh


def build(s,log):
    import r189_fusion_probe as F
    import open3d as o
    src,med,rec,q=provenance(s)
    folder=safe(ROOT/"out"/GROUP/s)
    if list(folder.glob("build-*/complete.json")):
        cp,b,_=built(s,src)
        log("REUSE_BUILD",path=str(cp),world=b["world"])
        return
    need(q["identity"]["driver"]==sha(Path(F.__file__)) and
         q["identity"]["open3d"]==o.__version__,"probe version drift")
    room(size(q["post"]["vertices"],q["post"]["triangles"]))
    dst=safe(folder/("build-%d"%time.time_ns()))
    dst.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    with np.load(med,allow_pickle=False) as data:
        z,k,e=(data[key] for key in ("z","K","E"))
    need(z.shape==(20,504,672) and k.shape==(20,3,3) and e.shape==(20,4,4)
         and np.isfinite(z).all() and z.min()>=0 and np.isfinite(k).all() and
         np.isfinite(e).all(),"median grid")
    gauge=rec["gauge"]
    centers,p=F.parameters(e.astype("f8"))
    np.testing.assert_allclose(centers,gauge["camera_centers_solver"],atol=2.e-5,rtol=2.e-5)
    np.testing.assert_allclose(e,[c["solver_w2c"] for c in rec["cameras"]],atol=2.e-5,rtol=2.e-5)
    need(q["settings"]==p,"changed TSDF settings")
    log("BEGIN",path=str(dst),voxel=p["voxel"],depth_max=p["depth_max"])
    mesh,rows=F.fuse(o,z,k,e,p,log)
    del z,k,e
    need(rows==q["per_camera"],"per-camera integration mismatch")
    selected,cc=F.cluster(mesh)
    for key,v in cc.items():
        old=q["cluster"][key]
        need(np.isclose(v,old,rtol=1.e-6,atol=1.e-10) if key.endswith("_area") else v==old,
             "component mismatch: "+key)
    x,f,cleanup=clean(mesh,selected,q,gauge)
    del mesh,selected
    gc.collect()
    world=binary_mesh(o,dst/"surface_world.ply",x,f)
    sha(med,src["median_sha256"])
    record=dict(source=src,method=GROUP,world=world,settings=p,per_camera=rows,cluster=cc,
                cleanup=cleanup,note=NOTE,display_crop=False,script=sha(HERE),
                probe_code=sha(Path(F.__file__)),open3d=o.__version__,seconds=time.monotonic()-started)
    save(dst/"complete.json",record)
    log("BUILD_OK",path=str(dst),world=world,sha=sha(dst/"complete.json"))


def inputs(S,s,upstream):
    base=ROOT/"eval/R182"/s
    source,_,_,_=provenance(s)
    cp,b,mesh=built(s,source)
    rp=receipt(s)
    native=load(rp,source["receipt_sha256"])
    truth=S.truth(base,s)
    row,_,env,_=S.collect(ROOT,WORK,s,20,upstream,truth,[rp])
    need(env==dict(python=sys.version,numpy=np.__version__,open3d=getattr(S.D.o,"__version__","binary")),
         "score with the original protocol183 Python environment")
    pose=load(rp.parent/"poses.json",native["alignment_sha256"])
    tr=native["original_to_official_colmap"]
    need(tr==pose["diagnostic"]["to_official_colmap"] and native["view"]==pose["view"]
         and native["truth_sha256"]==truth and native["upstream"]==upstream,"changed pose or scoring code")
    fixed=dict(scene=s,method=GROUP,tau_m=native["tau_m"],sources=20,posed=True,source=source,
               build=str(cp),build_sha256=sha(cp),mesh=str(mesh),world=b["world"],
               upstream=upstream,truth_sha256=truth,environment=env,view=native["view"],
               original_to_official_colmap=tr,alignment_sha256=native["alignment_sha256"],
               note=NOTE)
    return fixed,row


def paired(S,s,fixed,row):
    rp=singleton(WORK/"out"/GROUP/s,"eval-*/receipt.json")
    out=rp.parent
    obj=load(rp)
    prep=load(out/"prepared.json")
    need(all(obj[k]==v for k,v in prep.items()) and all(obj[k]==v for k,v in fixed.items())
         and obj["argv"][1:]==S.command(WORK,ROOT/"eval/R182"/s,s,out)
         and obj["converted"]["roundtrip_max_error"]==0. and
         all(obj["converted"][k]==fixed["world"][k] for k in ("vertices","faces")),"evaluation provenance")
    sha(out/"run.log",obj["log_sha256"])
    sha(out/"result.csv",obj["result_sha256"])
    need(S.read_scores(out,s)==tuple(obj[k] for k in PRF),"score receipt drift")
    v=dict(scene=s,tau_mm=row["tau_mm"],native_faces=row["faces"],post_faces=fixed["world"]["faces"])
    for k in PRF:
        v["native_"+k]=row[k]
        v["post_"+k]=obj[k]
        v["delta_"+k+"_pp"]=100*(obj[k]-row[k])
    v.update(native_receipt=row["receipt"],native_sha256=row["receipt_sha256"],
             post_receipt=str(rp),post_sha256=sha(rp))
    print("FUSION_PAIR",s,"P/R/F1 % native",S.pct(row),"post",S.pct(obj),
          "F1 pp %.6f"%v["delta_f1_pp"],flush=True)
    return v


def score(S,s,upstream,log):
    frozen,row=inputs(S,s,upstream)
    folder=safe(WORK/"out"/GROUP/s)
    if list(folder.glob("eval-*/receipt.json")):
        paired(S,s,frozen,row)
        log("REUSE_SCORE")
        return
    mesh=Path(frozen["mesh"])
    world=frozen["world"]
    room(size(world["vertices"],world["faces"]))
    out=safe(folder/("eval-%d"%time.time_ns()))
    out.mkdir(parents=True,exist_ok=False)
    log("SCORE_BEGIN",output=str(out),native_f1=row["f1"])
    ply=out/"eval_input.ply"
    converted=S.D.convert(mesh,ply,world,np.asarray(frozen["original_to_official_colmap"]))
    try:
        argv=[sys.executable]+S.command(WORK,ROOT/"eval/R182"/s,s,out)
        info=dict(frozen,argv=argv,converted=converted,driver=sha(HERE),scorer=sha(Path(S.__file__)))
        save(out/"prepared.json",info)
        t=time.monotonic()
        with (out/"run.log").open("xb") as h:
            subprocess.run(argv,cwd=str(out),stdout=h,stderr=subprocess.STDOUT,check=True)
        p,r,f1=S.read_scores(out,s)
        sha(mesh,world["sha"])
        need(S.code_hashes(WORK)==upstream,"scorer changed")
        sha(ply,converted["sha256"])
        info.update(precision=p,recall=r,f1=f1,result_sha256=sha(out/"result.csv"),
                    log_sha256=sha(out/"run.log"),score_seconds=time.monotonic()-t)
        save(out/"receipt.json",info)
        paired(S,s,frozen,row)
        log("SCORE_OK",output=str(out),sha=sha(out/"receipt.json"))
    finally:
        # Only remove this invocation's individually verified transient copy.
        sha(ply,converted["sha256"])
        safe(ply).unlink()


def table(S,upstream,partial):
    rows=[]
    missing=[]
    for s in SCENES:
        if not list(safe(WORK/"out"/GROUP/s).glob("eval-*/receipt.json")):
            missing.append(s)
            continue
        frozen,row=inputs(S,s,upstream)
        rows.append(paired(S,s,frozen,row))
    need(rows and (partial or not missing),("incomplete pairs",missing))
    summary={}
    if not missing:
        for prefix in ("native","post"):
            summary[prefix]={k:mean(v[prefix+"_"+k] for v in rows) for k in PRF}
        summary["delta_pp"]={k:mean(v["delta_"+k+"_pp"] for v in rows) for k in PRF}
        summary["f1_wins"]=sum(v["delta_f1_pp"]>0 for v in rows)
        print("FUSION_MEAN 4/4 P/R/F1 %",S.pct(summary["native"]),S.pct(summary["post"]),
              "delta pp",summary["delta_pp"],"F1 wins",summary["f1_wins"],flush=True)
    dst=safe(WORK/"tables189-fusion"/("snapshot-%d"%time.time_ns()))
    dst.mkdir(parents=True,exist_ok=False)
    with (dst/"paired.csv").open("x",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(dst/"summary.json",dict(rows=rows,missing=missing,means=summary,protocol=NOTE,
         units="fractions for PRF, percentage points for changes, arithmetic means over all four scenes"))
    save(dst/"receipt.json",dict(driver=sha(HERE),scorer=sha(Path(S.__file__)),upstream=upstream,
         files={k:sha(dst/k) for k in ("paired.csv","summary.json")},missing=missing))
    print("FUSION_TABLE",dst,sha(dst/"receipt.json"),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("plan","build","score","table"))
    ap.add_argument("scenes",nargs="*")
    ap.add_argument("--partial",action="store_true")
    a=ap.parse_args()
    need(Path(os.environ["R"])==ROOT==ROOT.resolve() and safe(HERE)==HERE,"R must be fixed workspace")
    need(set(a.scenes)<=set(SCENES) and len(a.scenes)==len(set(a.scenes)), "invalid or duplicate scene")
    need(a.mode=="table" or not a.partial,"--partial is table only")
    if a.mode=="plan":
        plan(a.scenes or SCENES)
        return
    sys.path.insert(0,str(ROOT))
    if a.mode in ("table","score"):
        import r189_score as S
        need(S.ROOT==ROOT and tuple(S.SCENES)==SCENES,"R189 helper mismatch")
        upstream=S.code_hashes(WORK)
        if a.mode=="table":
            need(not a.scenes,"table uses all scenes")
            table(S,upstream,a.partial)
            return
    need(a.scenes,"specify at least one scene")
    for s in a.scenes:
        folder=safe(ROOT/"logs189-fusion"/s)
        folder.mkdir(parents=True,exist_ok=True)
        for k in ("HOME","TMPDIR","MPLCONFIGDIR","XDG_CACHE_HOME"):
            os.environ[k]=str(folder)
        with safe(folder/("%s-%d.jsonl"%(a.mode,time.time_ns()))).open("x") as f:
            def log(stage,**info):
                f.write(json.dumps(dict(stage=stage,scene=s,time=time.time(),**info),allow_nan=False)+"\n")
                f.flush()
                os.fsync(f.fileno())
                if stage!="integrated":
                    print(s,stage,info,flush=True)
            try:
                if a.mode=="build":
                    build(s,log)
                else:
                    score(S,s,upstream,log)
            except Exception:
                log("FAILED",error=traceback.format_exc())
                raise
        gc.collect()


if __name__=="__main__":
    main()
