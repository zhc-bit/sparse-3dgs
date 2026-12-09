"""Build one fixed-budget native surface and its three-view inputs without opening evaluation data."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

from e1.io import read_json, sha, write_json
from . import dtu, matcha_batch, matcha_stage


ALLOWED = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
GROUP = "shared_native"
VIEWS = (22, 25, 28)
REPO = Path(__file__).resolve().parents[1]


def checked_receipt(folder, stage):
    note = read_json(folder / f"round2-{stage}.json")
    if note["fingerprint"]["official"] != matcha_stage.OFFICIAL_SHA:
        raise ValueError(f"Unexpected MAtCha revision in {folder}")
    if note["artifacts"] != matcha_stage.artifact_paths(stage, folder):
        raise ValueError(f"Incomplete or changed {stage} output in {folder}")
    return note


def link_input(path, source):
    source = source.resolve(strict=True)
    if path.is_symlink() or path.exists():
        if path.resolve(strict=True) != source:
            raise ValueError(f"Conflicting input: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(source, target_is_directory=source.is_dir())


def launch(a, site, tag, interpreter, module, args):
    cmd = [str(interpreter), "-u", "-m", "experiments."+module, *map(str, args)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(
        filter(None, [str(REPO), os.getenv("PYTHONPATH")])))
    logs = site / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    path = logs / (tag+".log")
    matcha_batch.event(site/"r3-events.jsonl", stage=tag, state="started", command=cmd, log=str(path))
    with path.open("ab", buffering=0) as f:
        ret = subprocess.run(cmd, cwd=site, stdout=f, stderr=subprocess.STDOUT, env=env)
    matcha_batch.event(site/"r3-events.jsonl", stage=tag, returncode=ret.returncode)
    if ret.returncode:
        raise RuntimeError(f"{tag} failed; see {path}")


def budget(a):
    budget_file = a.prior / "e2-surface-v2/runs/round2_matcha_camera_v2/gaussian_budget.json"
    if read_json(budget_file)["count"] != 100000:
        raise ValueError("Reference budget differs from the registered 100000")
    return sha(budget_file)


def raw_scene(a):
    for root in (a.assets,a.prior/"e2",a.prior/"e2-surface-v2"):
        scene=root/f"data/scan{a.scan}"
        if (scene/"cameras.npz").is_file():
            return scene
    raise FileNotFoundError(f"Missing three input images for scan{a.scan}")


def check_model(site, native):
    model = site/"models"/GROUP
    mesh = site/"final_meshes"/GROUP
    rr = checked_receipt(model, "refine")
    mr = checked_receipt(mesh, "mesh")
    if (rr["fingerprint"]["initial_count"] != 100000
            or rr["fingerprint"]["cameras"] != sha(native/"cameras.json")
            or rr["fingerprint"]["charts"] != sha(native/"charts_data.npz")
            or mr["fingerprint"]["cameras"] != rr["fingerprint"]["cameras"]
            or mr["fingerprint"]["cloud"] != rr["artifacts"]["point_cloud/iteration_7000/point_cloud.ply"]):
        raise ValueError("Inconsistent 100K native model, cameras, or mesh")
    return sha(mesh/"round2-mesh.json")


def shared(a):
    scan = a.scan
    site = a.work/"e2"/f"scan{scan}"
    site.mkdir(parents=True, exist_ok=True)
    raw = raw_scene(a)
    launch(a, site, "prepare", a.features_python, "matcha_input",
           ["--source",raw,"--out",site/"input"])
    inputs = read_json(site/"input/input.json")["inputs"]
    if [inputs[k] for k in ("cameras.npz", *(f"image/{v:06}.png" for v in VIEWS))] != list(dtu.HASHES[scan]):
        raise ValueError("Raw images do not match frozen scan")
    native = site/"native"
    old_sites = [a.prior/b/"e2"/f"scan{scan}" for b in ("e2-surface-v2","e2")]
    for old in old_sites:
        if not (old/"native/round2-align.json").is_file():
            continue
        if not (old/"input/input.json").is_file() or read_json(old/"input/input.json")["outputs"] != read_json(site/"input/input.json")["outputs"]:
            continue
        s = checked_receipt(old/"native","sfm")
        c = checked_receipt(old/"native","align")
        if s["fingerprint"]["manifest"] != sha(old/"input/input.json") or c["fingerprint"]["sfm"] != sha(old/"native/round2-sfm.json"):
            raise ValueError("Native scene receipts do not trace to the three selected images")
        if not native.exists():
            # Keep the earlier runs read-only even if an upstream reader lazily materializes a PLY.
            with TemporaryDirectory(dir=site, prefix="copy-native-") as temp:
                part=Path(temp)/"scene"
                shutil.copytree(old/"native",part,ignore=shutil.ignore_patterns("official-*","*.lock"))
                part.rename(native)
        if ((old/"models"/GROUP/"round2-refine.json").exists()
                and (old/"final_meshes"/GROUP/"round2-mesh.json").exists()
                and not (site/"models"/GROUP).exists()):
            check_model(old, native)
            link_input(site/"models"/GROUP, old/"models"/GROUP)
            link_input(site/"final_meshes"/GROUP, old/"final_meshes"/GROUP)
        break
    def official(stage, scene, out, *extra):
        launch(a, site, stage, a.matcha_python, "matcha_stage",
               [stage,"--root",a.allowed_root,"--repo",a.repo,"--scene",scene,"--out",out,*extra])
    if not (native/"round2-sfm.json").exists():
        official("sfm",site/"input",native)
    if not (native/"round2-align.json").exists():
        official("align",native,native)
    checked_receipt(native,"sfm")
    checked_receipt(native,"align")
    model = site/"models"/GROUP
    mesh = site/"final_meshes"/GROUP
    if not (model/"round2-refine.json").exists():
        resume=[]
        for k in range(6000,0,-1000):
            p=model/f"chkpnt{k}.pth"
            if not p.is_file() or not zipfile.is_zipfile(p):
                continue
            with zipfile.ZipFile(p) as f:
                if f.testzip() is None:
                    resume=["--resume-from",k]
                    break
        official("refine",native,model,"--initial-count",100000,*resume)
    if not (mesh/"round2-mesh.json").exists():
        official("mesh",native,mesh,"--model",model)
    return check_model(site, native)


def find_features(a, ref):
    rel=Path("runs/dtu_e1")/f"scan{a.scan}"
    locations=[a.work/"features"/f"ref{ref}",*(base/f"runs/matcha-views/independent-reference-{ref}"
        for base in (a.prior/"e2-surface-v2",a.prior/"e2"))]
    if ref==25:
        locations += [a.assets,a.prior/"e2"]
    for base in locations:
        p=base/rel
        if (p/"features.json").is_file() and read_json(p/"features.json").get("stage")=="complete":
            return p
    return None


def features(a):
    from . import real
    for ref in VIEWS:
        p=find_features(a,ref)
        scope=a.work/"features"/f"ref{ref}"
        order=[ref]+sorted(set(VIEWS)-{ref})
        if p is None:
            for name in ("external","models"):
                link_input(scope/name,a.assets/name)
            link_input(scope/"data"/f"scan{a.scan}",raw_scene(a))
            p=scope/f"runs/dtu_e1/scan{a.scan}"
            p.mkdir(parents=True,exist_ok=True)
            args=SimpleNamespace(root=scope,runs=scope/"runs",name=f"scan{a.scan}",scan=a.scan,device="cuda")
            with patch.object(real,"IDS",order):
                real.features(args,p)
        record=read_json(p/"features.json")
        if (record["ids"]!=order or record.get("crop") is not None or record["stage"]!="complete"
            or int(record["scan"])!=a.scan or tuple(record["inputs"])!=dtu.HASHES[a.scan]
            or record["camera_unit_m"]!=.001 or record["sha256"]!=sha(p/"features.npz")):
            raise ValueError(f"Invalid real feature archive at {p}")
        dst=a.work/"inputs"/f"scan{a.scan}"/"feature-sources"
        dst.mkdir(parents=True,exist_ok=True)
        write_json(dst/f"{ref}.json",dict(folder=str(p),features_sha256=record["sha256"],
                                          receipt_sha256=sha(p/"features.json"),order=order))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("work","prior","assets","repo","matcha-python","features-python"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--allowed-root",type=Path,default=ALLOWED)
    p.add_argument("--scan",type=int,choices=(24,37,40,106,55,63,65,69,83,97),required=True)
    p.add_argument("--stage",choices=("all","shared","features","export"),default="all")
    a=p.parse_args()
    for key in ("work","prior","assets","repo","allowed_root"):
        setattr(a,key,getattr(a,key).resolve())
    if (any(a.allowed_root not in path.parents for path in (a.work,a.prior,a.assets,a.repo))
        or any(a.work==root or root in a.work.parents or a.work in root.parents for root in (a.prior,a.assets,a.repo))):
        p.error("Use a distinct output tree within the server VRLab root")
    site=a.work/"e2"/f"scan{a.scan}"
    site.mkdir(parents=True,exist_ok=True)
    if a.stage=="features":
        features(a)
        return
    source=budget(a)
    if a.stage in ("all","shared"):
        with matcha_batch.shared_record(site,"r3-model"):
            mesh=shared(a)
            write_json(site/"shared-ready.json",dict(mesh_receipt=mesh,budget_sha256=source))
    if a.stage in ("all","export"):
        if a.stage=="all":
            argv=sys.argv[1:]
            if "--stage" in argv:
                i=argv.index("--stage")
                argv=argv[:i]+argv[i+2:]
            launch(a,site,"features",a.features_python,"r3_prepare_surface",[*argv,"--stage","features"])
        launch(a,site,"export",a.matcha_python,"r3_surface_inputs",["--work",a.work,"--repo",a.repo,"--scan",a.scan])


if __name__=="__main__":
    main()
