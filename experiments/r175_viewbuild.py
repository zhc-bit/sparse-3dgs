"""Build the R46 DPP off-axis evaluator in a new directory, never in the author's tree.

python -Bu r175_viewbuild.py audit
python -Bu r175_viewbuild.py build
python -Bu r175_viewbuild.py verify --build <directory> --sha256 <complete.json SHA>

Use the existing J environment and PYTHONPATH. Set VIEWBUILD175_SHA to this file's
external digest. R175_VIEW_SRC points to the directory with historical sources.
"""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

THIS = Path(__file__).absolute()
SUB = "submodules/diff-plane-rasterization"
RAW = "2b18d68e8f4f18c0290f343f57ab2db3eebba0d44b220d50548d4d01f5cc0a4a"
EDITED = "9b3c0072829413d81c8fe8a0f0419cdfe4a6200b6a843ca201c4d97dceaac76b"
OREAD = "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"
HELD = "e81d00fce0c34eb2c3da35582e931b9c39bb16c5a67b5b0326ddaacd4c08c7b3"
PIN = dict(r46_dpcenter="66eace5b0fea7c1a0d5ba3c7cfedba1ba3e21f00d04c0f3736576f29e0f9bffd",
           r46_dpcal="93d73cae90fe02340e742b0edf0912c25da7d30810accea2273ff256cfdb4ba5",
           r46_dpviews="346925ff70a60d45ea78970aa2852c6787f572644ae43cb28e5d034360bdc2b7",
           r170_read="2d49147d07481fcc1551c0a4b3af5937c4eb9df952bb54448644347dc9ce1330",
           r33_full="16ce14795fbe7c1516d2944710d759f29c65dcfe1ccdd6e95ec0112e12f5e723",
           r33_eval="5606d89ab041abea316816fc8ae9be0893bd782b2d9189db72cbefa9dd522963",
           r32_fair="16fd0d503cf68ba837bd41b298c517806e5fb3d8e725763064b1b9d6a31086d3")


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(2<<20),b""):
            h.update(block)
    return h.hexdigest()


def checked(p,pin):
    raw = p.read_bytes()
    need(sha(raw)==pin, ("digest mismatch",p))
    return raw


def canonical(data):
    return json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def sig(data):
    return sha(canonical(data))


def publish(p,raw):
    need(not p.exists() and p.resolve()==p and not p.is_symlink(),p)
    tmp = p.with_name(f".pending-{time.time_ns()}")
    with tmp.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp,p)
    tmp.unlink()
    return sha(raw)


def save(p,data):
    return publish(p,canonical(data)+b"\n")


def load(j,p,pin,name):
    code = checked(safe(j,p),pin)
    spec = importlib.util.spec_from_file_location(name,p)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code,str(p),"exec"),mod.__dict__)
    return mod


def historic(j,name):
    src = Path(os.environ.get("R175_VIEW_SRC",THIS.parent))
    return safe(j,src/(name+".py"))


def extract(j,name,functions,env):
    path = historic(j,name)
    parsed = ast.parse(checked(path,PIN[name]))
    body = [node for node in parsed.body if isinstance(node,ast.FunctionDef) and node.name in functions]
    need(len(body)==len(functions) and {x.name for x in body}==set(functions),name)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(path),"exec"),env)


def helpers(j,torch,device="cuda"):
    import numpy as np
    import cv2
    env = dict(torch=torch,fn=torch.nn.functional,np=np,cv2=cv2,hashlib=hashlib,math=math,
               patch=patch,SimpleNamespace=SimpleNamespace,
               T=lambda x,dtype=torch.float32:torch.as_tensor(x,device=device,dtype=dtype))
    for name,names in (("r46_dpcal",("tensor","photo","cpu","axis","plane")),
                       ("r46_dpviews",("units","load_model")), ("r170_read",("dpframe","check")),
                       ("r32_fair",("stats",)), ("r33_eval",("depths",)), ("r33_full",("structure","measure"))):
        extract(j,name,names,env)
    env["C"] = SimpleNamespace(**{k:env[k] for k in ("photo","tensor","axis")})
    return SimpleNamespace(**env)


def paths(root):
    names = {"LICENSE.md","scripts/dtu_eval/render_utils.py",SUB+"/LICENSE.md",
             SUB+"/setup.py",SUB+"/third_party/glm/copying.txt"}
    for group in ("scene","arguments","utils","gaussian_renderer"):
        names.update(p.relative_to(root).as_posix() for p in (root/group).glob("*.py"))
    for group in ("","cuda_rasterizer","diff_plane_rasterization"):
        names.update(p.relative_to(root).as_posix() for p in (root/SUB/group).glob("*")
                     if p.suffix in (".cu",".h",".cpp",".cuh",".py"))
    names.update(p.relative_to(root).as_posix() for p in (root/SUB/"third_party/glm/glm").rglob("*")
                 if p.suffix in (".h",".hpp",".inl"))
    return sorted(names)


def table(root):
    return {k:file_sha(safe(root,root/k)) for k in paths(root)}


def prepare(j,src,dest=None):
    for name,pin in PIN.items():
        checked(historic(j,name),pin)
    files = table(src)
    need(len(files)==465 and sig(files)==RAW,"author source/GLM inventory")
    center = load(j,historic(j,"r46_dpcenter"),PIN["r46_dpcenter"],"offaxis")
    edits = center.transform(src)
    need(set(edits)<=set(files) and len(edits)==13,"R46 DPP edits")
    out = {**files,**{k:sha(v.encode()) for k,v in edits.items()}}
    need(sig(out)==EDITED,"off-axis source")
    if dest is not None:
        dest.mkdir()
        for name,pin in files.items():
            p = safe(dest,dest/name)
            p.parent.mkdir(parents=True,exist_ok=True)
            data = edits[name].encode() if name in edits else checked(src/name,pin)
            with p.open("xb") as f:
                f.write(data)
        need(table(dest)==out,"copied source")
    return dict(raw=RAW,edited=EDITED,count=len(out),edits=sorted(edits),history=PIN,
                program=file_sha(THIS))


def roots():
    v,j = (Path(os.environ[k]) for k in ("V","J"))
    need(__debug__ and v.name=="VRLab" and v.resolve()==v and j.parent==v and
         safe(v,j).is_dir() and safe(j,THIS).is_file() and
         file_sha(THIS)==os.environ["VIEWBUILD175_SHA"],"installation or program SHA")
    if os.name=="nt":
        need(j.drive.upper()=="D:","D-drive test only")
    src = safe(j,j/"official-mast3r/DP-GS")
    need(src.is_dir() and safe(j,j/"logs").is_dir() and safe(j,j/"out").is_dir(),"layout")
    return j,src


@contextmanager
def operation(j,label,args,gpu):
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",MAX_JOBS="2",
                      PYTHONDONTWRITEBYTECODE="1",MPLBACKEND="Agg",TORCH_HOME=str(j/"cache/torch"),
                      NUMBA_CACHE_DIR=str(j/"cache/numba"),HF_HOME=str(j/"cache/hf"))
    if gpu:
        need(os.name=="posix","GPU work requires the Linux job")
        for k in ("TMPDIR","HOME","TORCH_EXTENSIONS_DIR","CUDA_CACHE_PATH","XDG_CACHE_HOME"):
            safe(j,Path(os.environ[k]))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    p = safe(j,j/f"logs/{label}-{time.time_ns()}.jsonl")
    print("LOG175",p,flush=True)
    with p.open("xb") as stream, safe(j,j/"logs/r173.lock").open("a") as lock:
        def event(stage,detail=None):
            stream.write(canonical(dict(stage=stage,detail=detail,utc_ns=time.time_ns()))+b"\n")
            stream.flush()
        event("start",dict(argv=sys.argv,params={k:str(v) for k,v in vars(args).items()},
                           build_program=file_sha(THIS),gpu=gpu))
        try:
            if gpu:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                event("acquired")
            yield event
            event("end")
        except BaseException:
            event("failure",traceback.format_exc())
            raise


def runtime(j,root,so):
    import torch
    need(torch.cuda.device_count()==1 and "diff_plane_rasterization" not in sys.modules,
         "fresh process with one visible GPU")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path[:0] = [str(root/SUB),str(root)]
    import diff_plane_rasterization as raster
    import gaussian_renderer
    import scene.cameras
    import simple_knn._C
    import utils.graphics_utils
    import scripts.dtu_eval.render_utils
    need(Path(raster._C.__file__) == so and Path(raster.__file__)==so.parent/"__init__.py","wrong DPP")
    for mod,suffix in ((gaussian_renderer,"gaussian_renderer/__init__.py"),(scene.cameras,"scene/cameras.py"),
                       (utils.graphics_utils,"utils/graphics_utils.py"),
                       (scripts.dtu_eval.render_utils,"scripts/dtu_eval/render_utils.py")):
        need(Path(mod.__file__)==root/suffix,("shadowed evaluator",suffix))
    knn = safe(j,Path(simple_knn._C.__file__))
    need(knn.parent==Path(os.environ["DP"])/"submodules/simple-knn/simple_knn","wrong simple_knn")
    A = helpers(j,torch)
    A.cv2.setNumThreads(1)
    A.cv2.ocl.setUseOpenCL(False)
    meta = dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability()),
                cudnn=torch.backends.cudnn.version(),cv2=A.cv2.__version__,numpy=A.np.__version__,
                knn=file_sha(knn),so=file_sha(so),tf32=False)
    return A,meta


def binary(root):
    paths = list((root/SUB/"diff_plane_rasterization").glob("_C*.so"))
    need(len(paths)==1,"expected exactly one DPP binary")
    return safe(root,paths[0])


def verify(j,d,pin):
    parent = safe(j,j/"out/R175/viewbuild")
    need(safe(parent,d).parent==parent and re.fullmatch(r"attempt-\d+",d.name),"build path")
    receipt = json.loads(checked(safe(d,d/"complete.json"),pin))
    root = safe(d,d/"DPP")
    so = binary(root)
    req = receipt["request"]
    need(req["program"]==file_sha(THIS) and req["raw"]==RAW and req["edited"]==EDITED
         and req["history"]==PIN and sig(table(root))==EDITED and
         receipt["path"]==str(d) and receipt["runtime"]["so"]==file_sha(so)
         and receipt["compile_log"]==file_sha(safe(d,d/"compile.log"))
         and all(receipt[k]["maxz"] < 4.e-6 for k in ("centered","offset")),"invalid build receipt")
    for name,pin0 in PIN.items():
        checked(historic(j,name),pin0)
    return receipt,root,so


def build(j,src,event):
    d = safe(j,j/f"out/R175/viewbuild/attempt-{time.time_ns()}")
    root = d/"DPP"
    d.mkdir(parents=True)
    print("BUILD175",d,flush=True)
    req = prepare(j,src,root)
    save(d/"request.json",req)
    event("mirror",req)
    command = [sys.executable,"-Bu","setup.py","build_ext","--inplace"]
    event("compile",command)
    with (d/"compile.log").open("xb") as out:
        subprocess.run(command,cwd=root/SUB,stdout=out,stderr=subprocess.STDOUT,check=True)
    need(sig(table(root))==EDITED,"source changed at build")
    so = binary(root)
    A,meta = runtime(j,root,so)
    event("runtime",meta)
    centered = A.plane("DPP",False)
    offset = A.plane("DPP",True)
    event("planes",dict(centered=centered,offset=offset))
    need(req==prepare(j,src),"source changed")
    record = dict(path=str(d),request=req,command=command,runtime=meta,centered=centered,
                  offset=offset,compile_log=file_sha(d/"compile.log"))
    pin = save(d/"complete.json",record)
    verify(j,d,pin)
    print("BUILT175",d,pin,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("operation",choices=("audit","build","verify"))
    parser.add_argument("--build",type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    j,src = roots()
    with operation(j,"viewbuild175",args,args.operation=="build") as event:
        if args.operation=="build":
            build(j,src,event)
        elif args.operation=="audit":
            evidence = prepare(j,src)
            event("audit",evidence)
            print("AUDIT175",RAW,EDITED,len(evidence["edits"]))
        else:
            need(args.build and args.sha256,"--build and --sha256 required")
            verify(j,args.build,args.sha256)
            need(prepare(j,src)["raw"]==RAW,"source check")
            print("VERIFIED175",args.build,args.sha256)


if __name__=="__main__":
    main()
