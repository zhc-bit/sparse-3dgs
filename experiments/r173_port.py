"""Rebuild the pinned centered Pile path without importing old job directories.
Place this file next to verified helper scripts, outside the immutable engine.
Run prepare first, then predict. Use the same launcher for video subcommands.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import subprocess
import time

ENGINE = "43139c6b5b744a09f54bbac561635f398912dec3"
MATCHA = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
DA3 = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
INPUT = "9a62c5c7aff8f2df74b59ef0885b34284fc1ea7a3aa30242f391ba40aafdf753"
CORE = {
    "r168_pair15.py":"1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0",
    "r170_center.py":"f8786bec3ca607b3ce1029b33597da70d9cc779cb7165d71b0e500aa186e4a3b",
    "r52_msa.py":"3413035fa11fb1e933a5f777a8c9ec02559e688f0569fbcda0be2b4d9d5e42f4",
}
TOOLS = {"r173_video.py":"a0deab003c162aaba07dcd2f18e077c0071d4dee75bf46e82a0290f113d2e7de",
         "r173_video_codec.py":"db3d7fa18e8aaf9295ba234204f31bf3e2db6a2ec31711d1a7b9fa45aafa0b1d"}
THIS = Path(__file__).absolute()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe(root, p):
    require(root in p.parents and p.resolve() == p, str(p))
    return p


def seal(p, value):
    b = (json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2)+"\n").encode()
    if p.exists():
        require(p.read_bytes() == b, f"stale {p}")
        return
    with p.open("xb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())


def adapt(name, s, v, pc):
    # Only rewrite paths and runtime checks in a separate installation.
    s = re.sub(r"/[A-Z]+FS/[^/'\"\s]+/VRLab(?=[/'\"])", v.as_posix(), s)
    def sub(a, b):
        nonlocal s
        require(s.count(a)==1, (name, a))
        s=s.replace(a,b)
    if name == "r6_dtu_nvrtc.py":
        sub("    cuda=Path(os.environ['R2'])/'cuda118'\n    nv=c.CDLL(str(next((cuda/'lib').glob('libnvrtc.so*'))))",
            "    nv=c.CDLL('libnvrtc.so.12')")
    if name == "r43_record.py":
        sub("p.parent.parent!=ROOT or p.parent.name!=f'sparse-round{r}'",
            "p!=Path(os.environ['J'])/'pile'/f'work{r}' or ROOT not in p.parents")
    if name == "r46_fifteen.py":
        sub("HERE.parents[3]==Path(os.environ[\"W46\"])",
            "HERE.parents[3]==Path(os.environ['J'])/'pile' and Path(os.environ['W46'])==HERE.parents[3]/'work46'")
    if name == "r46_sparseop.py":
        sub('rec.ROOT/"sparse-round2/job-911430/src/MAtCha-official/2d-gaussian-splatting/submodules/diff-surfel-rasterization"',
            "Path(os.environ['SURF'])")
    if name in ("r46_directcuda.py","r46_sparseop.py"):
        sub("cuda11.sm80","cuda12.sm80")
    if name == "r42_clock.py":
        sub("folder('R2')/'src/MAtCha-official'", "folder('R2')/'matcha'")
    if name == "r48_front.py":
        sub("assert __debug__ and sha(K.PLAN)==PIN and read(K.PLAN)['k5']==D.identity()",
            "K.PLAN=R.checked(Path(os.environ['PILE_PLAN']))\n"
            "PIN=os.environ['PILE_PLAN_SHA']\n"
            "assert __debug__ and sha(K.PLAN)==PIN and read(K.PLAN)['k5']==D.identity()")
        sub("torch.cuda.get_device_name().startswith('NVIDIA A100')",
            "torch.cuda.get_device_name().startswith('NVIDIA A800') and torch.cuda.get_device_capability()==(8,0)")
    return s


def install(engine, target, v, pc, local_test=False):
    target.mkdir(exist_ok=True,parents=True)
    for n,h in CORE.items():
        require(sha(engine/'experiments'/n)==h, n)
    records={}
    # Compare each installed source to the raw Git blob. This avoids confusing CRLF and
    # LF working tree conversions with uncommitted implementation changes.
    for sub in ("experiments","e1"):
        files={}
        if not local_test:
            lines=subprocess.check_output(["git","ls-tree","-r",ENGINE,"--",sub],cwd=engine,text=True)
            for line in lines.splitlines():
                info, name=line.split("\t",1)
                if name.endswith(".py") and name.count("/")==1:
                    require(info.startswith("100"),name)
                    files[name]=info.split()[-1]
        else:
            files={p.relative_to(engine).as_posix():None for p in (engine/sub).glob("*.py")}
        for name,blob in sorted(files.items()):
            source=safe(engine,engine/name)
            dest=safe(target,target/name)
            raw=source.read_bytes()
            if blob:
                require(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob, name)
            original=raw.decode("utf-8-sig").replace("\r\n","\n")
            s=adapt(source.name, original, v, pc)
            if original!=s:
                compile(s,name,'exec')
            data=s.encode() if s!=original else raw
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                with dest.open('xb') as f:
                    f.write(data)
            require(dest.read_bytes()==data,name)
            records[name]=dict(from_git=blob,original=sha(source),installed=sha(dest))
    require(set(records)=={p.relative_to(target).as_posix() for p in target.rglob("*.py")}, "foreign python files")
    seal(target.parent/"deployment.json",dict(code=ENGINE,installer=sha(THIS),sources=records))
    return sha(target.parent/"deployment.json")


def runtime(j):
    v=Path(os.environ["V"])
    require(v.name=="VRLab" and Path("/XYAIFS00/HOME") in v.parents and v==v.resolve(strict=True)
            and j.parent==v and safe(v,j)==j and safe(j,THIS)==THIS and __debug__,"allocation")
    for k in ("HOME","TMPDIR","CUDA_CACHE_PATH","TORCH_EXTENSIONS_DIR","XDG_CACHE_HOME"):
        safe(j,Path(os.environ[k]))
    pc=safe(j,j/"pile")
    surf=pc/"matcha/2d-gaussian-splatting/submodules/diff-surfel-rasterization"
    require(Path(os.environ["SURF"])==safe(pc,surf), "wrong rasterizer")
    for sub,rev in (("matcha", MATCHA),("engine",ENGINE),("da3/source-direct",DA3)):
        p=safe(pc,pc/sub)
        require(subprocess.check_output(["git","rev-parse","HEAD"],cwd=p,text=True).strip()==rev,sub)
        if rev!=ENGINE:
            subprocess.run(["git","diff","--quiet","HEAD"],cwd=p,check=True)
    port=pc/("port-"+sha(THIS)[:12])
    target=safe(pc,port/"engine")
    installed=install(pc/"engine",target,v,pc)
    for r in (42,43,44,45,46):
        w=safe(pc,pc/f"work{r}")
        w.mkdir(exist_ok=True)
        os.environ["W" if r==42 else "W"+str(r)]=str(w)
    os.environ.update(R2=str(pc),R4=str(pc),R27=str(pc/"raft"),CUBLAS_WORKSPACE_CONFIG=":4096:8",
        CUDA_VISIBLE_DEVICES="0",HF_HUB_OFFLINE="1",HF_HOME=str(pc/"home/hf"),TORCH_HOME=str(pc/"home/torch"),
        MPLBACKEND="Agg",NUMBA_CACHE_DIR=str(pc/"home/numba"))
    q=safe(j,Path(os.environ["Q"]))
    require(sha(q)==QUEUE, "queue pin")
    sys.path[:0]=list(map(str,[target,target/"experiments",q.parent]))
    from experiments import r46_directcuda as direct, r46_sparseop as rows, r46_rowengine as D
    from diff_surfel_rasterization import _C
    require(surf in Path(_C.__file__).resolve().parents,"surfel")
    direct.build()
    rows.build()
    plan=port/"config.json"
    seal(plan,dict(engine=ENGINE,deployment=installed,da3=DA3,k5=D.identity(),
                   surfel=sha(Path(_C.__file__)),cuda='12.8',gpu='sm80',matcha=MATCHA))
    os.environ.update(PILE_PLAN=str(plan),PILE_PLAN_SHA=sha(plan))
    import r168_pair15 as C
    require(C.P==CORE["r168_pair15.py"] and C.J==j,"incorrect Pile import")
    print("RUNTIME",port,sha(plan),flush=True)
    return C, sha(plan)


def predict(C,plan,work):
    import gc
    import r173_queue as Q
    A,B,k,R,np,torch=C.A,C.B,C.k,C.R,C.np,C.torch
    j=C.J
    data=j/"pile/inputs"
    sealed=data/"scan24.sealed.json"
    audit=R.read(sealed)
    require(audit["script"]==INPUT and audit["release"]==Q.verify_data(j/"data/small_overlap/scan24",24),"source")
    checks=R.read(data/"scan24.checks.json",audit["checks"])
    m=R.match(data/"scan24.json",audit["manifest"])
    require(checks["manifest"]==sha(m) and [x["camera"] for x in checks["views"]]==[22,25,28],"calibration")
    for x in checks["views"]:
        require(x["same_pixels"] and x["alpha_used"] is False and x["crop"]==[46,38,1554,1162]
                and x["ray_error"]<1e-12 and x["hash"]==sha(j/f"data/small_overlap/scan24/images/{x['camera']:04d}.png"),"pixel audit")
    require(shutil.disk_usage(j).free>6*(1<<30),"low space")
    d=work/"Pile"
    A.init()
    k.precise()
    k.reset39()
    name,trip,meta=k.read_inputs(m)
    require(name=="scan24" and meta==dict(aperture="rectified",rgb=checks["images"],manifest=sha(m)),"K inputs")
    require(all(x.shape==(1200,1600,3) for x in trip[2]),"input shape")
    if (work/"complete.json").is_file():
        record=R.read(work/"complete.json")
        proof=R.verify(d)
        require(record["configuration"]==plan and record["proof"]==sha(d/"verified.json") and
                proof["request"]["source"]==sha(sealed),"different configuration")
        print("ALREADY",record,flush=True)
        return
    work.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    model,api,_=k.setup()
    net=k.getnet()
    print("WEIGHTS_OK",k.base.MODEL_REV,k.SHA,flush=True)
    k.reset39()
    k.precise()
    torch.cuda.reset_peak_memory_stats()
    w,summary,peak=A.N.estimate(trip,api,model,net,None,work)
    assert w["z"].shape==(3,504,672) and w["keep"].size==1016064
    req=dict(scan=24,program=sha(THIS),upstream=C.P,source=sha(sealed),aperture=meta,control=A.VERSION,
             field=B.PROGRAM,seed=601,shape=[3,504,672],fraction=.70,fit=[180,48,24],widths=[7,5],
             weights=k.base.FILES,raft=k.SHA,plan=plan,
             front={key:k.rawsha(w[key]) for key in ["rgb","z","center","keep","low","high","delta","basis"]})
    R.put(work/"front.json",req)
    print("FRONT",A.N.sync()-start,peak,flush=True)
    k.reset39()
    k.precise()
    moves={}
    for key in ["C","U70"]:
        with torch.enable_grad():
            u,v=A.motion(24,w,key,work/("move-"+key),req)
        assert v["output"]==B.sig(u)
        moves[key]=v["output"]
        gc.collect()
        torch.cuda.empty_cache()
    with torch.no_grad():
        data,info=C.prep(24,w,trip,u)
    print("OBSERVATIONS",info,flush=True)
    identity=dict(req,tag="Pile",observations=info,moves=moves)
    proof=B.field(trip,w,data,d,identity,C.custom("Pile",d))
    R.verify(d)
    assert R.read(d/"optics168.json")["program"]==C.P and proof["field"]["count"]==1016064
    z=C.load(d/"median.npz")
    assert z["z"].shape==(3,504,672) and np.isfinite(z["z"]).all() and np.array_equal(z["K"],w["K"]) and np.array_equal(z["E"],w["E"])
    for f in ("field.json","geometry.npz","angles.bin","median.npz","surface.ply"):
        R.match(d/f,proof["files"][f])
    record=dict(configuration=plan,proof=sha(d/"verified.json"),seconds=A.N.sync()-start,field=str(d),
                peak_front=peak,mesh=proof["mesh"]["sha"],vertices=proof["mesh"]["vertices"])
    R.put(work/"complete.json",record)
    print("VERIFIED24",record,flush=True)


def main():
    import fcntl
    import runpy
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=["prepare","predict","inventory","preview","render","verify"])
    a.add_argument("--trial",default="p1")
    a.add_argument("--clip",default="v1")
    args,tail=a.parse_known_args()
    require(args.trial.isalnum() and args.clip.isalnum(),"run IDs")
    j=Path(os.environ["J"])
    C,plan=runtime(j)
    if args.phase=="prepare":
        import ctypes
        import depth_anything_3.api
        ctypes.CDLL("libnvrtc.so.12")
        print("READY",C.P,plan,flush=True)
        return
    with (j/"logs/r173.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        work=safe(j,j/f"out/pile24/{args.trial}")
        if args.phase=="predict":
            require(not tail,"unexpected arguments")
            predict(C,plan,work)
            return
        receipt=C.R.read(work/"complete.json")
        require(receipt["configuration"]==plan and receipt["proof"]==sha(work/"Pile/verified.json"),"model pin")
        scripts=safe(j,Path(os.environ["X"]))
        for file,pin in TOOLS.items():
            require(sha(safe(scripts,scripts/file))==pin,file)
        sys.path.insert(0,str(scripts))
        entry=scripts/"r173_video.py"
        sys.argv=[str(entry),args.phase,"--field",str(work/"Pile"),"--inputs",str(j/"pile/inputs"),"--out",
                  str(j/f"out/video/scan24-{args.trial}-{args.clip}"),*tail]
        runpy.run_path(str(entry),run_name="__main__")


if __name__=="__main__":
    main()
