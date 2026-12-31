"""Independent DTU R181 FatesGS CPU audit, native mesh score and lossless receipts.

With V, J, R, EVAL175 and the original CPU scoring environment:
  python -Bu r181_fscore.py audit --scans 24 40
  python -Bu r181_fscore.py run --scans 24 40 --wait
  python -Bu r181_fscore.py verify --scans 24 40 --wait
The 15-scene mean is expressly gated on all 15 receipts. Never score a raw
mesh in lieu of fuse_post, substitute a failed run, or interpret as paper scores.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS, FunctionType

HERE = Path(__file__).absolute()
BASE = Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab")
GUARD = "f43337df90ad9dbdda860f408fb6115f8d79fe2d784c7f8454665fea2c74eec7"
ADAPTER = "f44f2b472b28413db68955b7971c8714c71a9947562b79f13aa0a13e960cddf8"
PREDICT = "9640d492806ffeb395f587ae5644743fc0d3c8d9fa4a6eb7ba05adb57785fd91"
FATES = "a721d3181ace57f79e3e65db4a45b7501a21798e"
MARIGOLD = "f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c"
IDS = [22,25,28]
PREFIX = "train/ours_15000/"


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(base, p):
    need(base in p.parents and p.is_absolute() and p.resolve() == p and not p.is_symlink(), p)
    return p


def bind(fn, **kwargs):
    new = FunctionType(fn.__code__, dict(fn.__globals__, **kwargs), fn.__name__, fn.__defaults__, fn.__closure__)
    new.__kwdefaults__ = fn.__kwdefaults__
    return new


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def setup():
    v,j,r = (Path(os.environ[k]) for k in ("V","J","R"))
    need(__debug__ and (v==BASE if os.name!="nt" else v.drive.upper()=="D:" and v.name=="VRLab")
         and v.resolve(strict=True)==v and safe(v,j)==v/"r173-2915348"
         and safe(v,r)==v/"final-31184735" and j.is_dir() and r.is_dir()
         and (j in HERE.parents or r in HERE.parents) and safe(v,HERE)==HERE, "workspace")
    own = digest(HERE)
    need(own==os.environ.get("R181_FSCORE_SHA",own),"entry digest")
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    for name in ("TMPDIR","HOME","XDG_CACHE_HOME","MPLCONFIGDIR"):
        folder = safe(r,r/"ftmp/score181"/name)
        folder.mkdir(parents=True,exist_ok=True)
        os.environ[name] = str(folder)
    os.environ.update(TMP=os.environ["TMPDIR"],TEMP=os.environ["TMPDIR"])
    import tempfile
    tempfile.tempdir = os.environ["TMPDIR"]
    os.chdir(tempfile.tempdir)
    codes = {HERE:own}

    def dep(env,name,pin):
        opts = [Path(os.environ[env])] if os.environ.get(env) else []
        opts += [HERE.with_name(name),j/"src"/name,r/"src"/name]
        opts += sorted((j/"src").glob("*/"+name))
        for p in opts:
            if not (j in p.parents or r in p.parents) or not safe(v,p).is_file():
                continue
            b = p.read_bytes()
            if hashlib.sha256(b).hexdigest()!=pin:
                continue
            codes[p]=pin
            if env=="EVAL175":
                return p
            obj = ModuleType(p.stem)
            obj.__file__ = str(p)
            exec(compile(b,str(p),"exec"),vars(obj))
            return obj
        raise ValueError(("missing pinned dependency",env,name,pin))

    g=dep("R175_GUARD_BASE","r175_guardunified.py",GUARD)
    u=dep("UNIFIED175","r175_unified.py",g.UNIFIED)
    o=dep("OREAD","r175_official_read.py",u.OFFICIAL)
    c=NS(v=v,j=j,r=r,g=g,u=u,o=o,own=own,codes=codes,
         comp=dep("COMPARE175","r175_compare.py",g.COMPARE),
         p=dep("PACK176","r176_pack.py",g.PACK),
         order=dep("POINTORDER176","r176_pointorder.py",g.ORDER),
         eval=dep("EVAL175","eval.py",u.EVALUATOR),
         t=NS(safe=safe,bind=bind),data=safe(j,j/"data/dtu_mesh_eval"),
         dest=safe(r,r/"out/R181/FatesGS"))
    c.sw = u.versions(True)
    need(u.SEED==23 and u.WORKERS==2 and u.VIEWS==IDS and c.order.EVAL==u.EVALUATOR
         and c.comp.UNIFIED==c.p.UNIFIED==g.UNIFIED and len(o.ORDER)==15,"R175 protocol")
    modes=(*u.DP,"FatesGS")
    c.files=bind(u.files,DP=modes)
    c.verify=bind(u.verify_folder,DP=modes,files=c.files)
    def save(path, value):
        u.write_json(path,value)
        return u.sha(path)
    c.B=NS(save=save)
    # Add the metric mesh identity used by R176's replay codec. Leave the two
    # VIS streams alone. No changes to historical sources or shared modules.
    def archive(*args):
        x=g.archive_context(*args)
        x.hashes["mesh"]=x.r["files"]["output/mesh-in-dtu-mm.ply"]
        need(u.sha(x.mm)==x.hashes["mesh"],"metric mesh digest")
        return x
    def controller(s):
        scope=dict(HERE=HERE,SCHEMA="r181.fatesgs.1",AUDIT=s.req["source"]["identity"],
                   archive_context=archive)
        verify=bind(g.verify_one,**scope)
        def file_digest(f,algorithm):
            h=hashlib.new(algorithm)
            for b in iter(lambda:f.read(1<<20),b""):
                h.update(b)
            return h
        omit=bind(g.omit_fresh,hashlib=NS(file_digest=file_digest))
        fresh=bind(g.fresh,**scope,original=original,verify_one=verify,omit_fresh=omit)
        return fresh,verify
    c.controller=controller
    return c


def field(p,o):
    """FatesGS default SH3 and two surfel scales. Audit all attributes, including color."""
    import numpy as np
    names=["x","y","z","nx","ny","nz"]+[f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(45)]+["opacity","scale_0","scale_1"]
    names += [f"rot_{i}" for i in range(4)]
    with p.open("rb") as stream:
        head=[]
        while stream.tell()<32768:
            line=stream.readline(256).decode("ascii").strip()
            need(line,"incomplete Gaussian PLY")
            if line=="end_header":
                break
            if not line.startswith("comment "):
                head.append(line)
        count=int(head[2].split()[-1])
        need(count>0 and head==["ply","format binary_little_endian 1.0",f"element vertex {count}"]+
             ["property float "+n for n in names],"not the native FatesGS SH3 field")
        width=len(names)
        need(stream.tell()+count*width*4==p.stat().st_size,"field byte count")
        for i in range(0,count,65536):
            size=width*min(65536,count-i)
            data=np.fromfile(stream,dtype="<f4",count=size)
            need(data.size==size and np.isfinite(data).all(),("nonfinite field near",i))
    return dict(o.hashed(p),vertices=count,degree=3,scales=2,bad=0)


def priors(c,n,record,src):
    import numpy as np
    result=[]
    for i,v in enumerate(IDS):
        root=safe(c.r,c.r/f"fates/marigold/scan{n}/view{v}")
        request=safe(root,root/"request.json")
        pin=c.u.sha(request)
        req=c.p.read(request,pin)
        done=safe(root,root/"complete.json")
        fin=c.p.read(done)
        dep=safe(src,src/f"depth_npy/{i:04d}_pred.npy")
        seeds=[453001+n*100+i*10+j for j in range(4)]
        need(req["scene"]==n and req["camera"]==v and req["index"]==i and req["revision"]==MARIGOLD
             and req["model"]=="prs-eth/marigold-depth-v1-0" and req["adapter"]==record["script"]
             and req["photo"]==record["inputs"][f"images/{i:04d}.png"] and req["seeds"]==seeds
             and req["script"]==c.predict_sha and fin["request"]==pin and len(fin["draws"])==4
             and fin["depth"]==c.u.sha(dep),("Marigold request",n,v))
        z=np.load(dep,allow_pickle=False)
        need(z.shape==(600,800) and z.dtype==np.float32 and np.isfinite(z).all()
             and 0<=z.min()<z.max()<=1 and z.std()>.001,"invalid depth")
        draws=[]
        for seed,h in zip(seeds,fin["draws"]):
            memo=c.p.read(safe(root,root/f"{seed}.json"))
            path=safe(root,root/f"{seed}.npy")
            need(memo["request"]==pin and memo["seed"]==seed and memo["depth"]==h==c.u.sha(path),
                 ("draw",seed))
            draws.append(np.load(path,allow_pickle=False))
        need(np.array_equal(np.median(np.stack(draws),axis=0).astype(np.float32),z),"depth median")
        result.append(dict(camera=v,request=pin,complete=c.u.sha(done),depth=fin["depth"],model=req["proof"]))
    need(len({e["model"] for e in result})==1,"inconsistent model sources")
    return result


def original(c,n):
    import numpy as np
    u,o=c.u,c.o
    for f,h in c.codes.items():
        need(digest(f)==h,("changed dependency",f))
    root=safe(c.r,c.r/f"full{n}")
    src=safe(c.r,c.r/f"fates/scan{n}")
    rec=safe(c.r,c.r/f"fates/records/scan{n}.json")
    record=c.p.read(rec)
    need(record["scan"]==n and record["source_order"]==IDS and record["upstream"]==FATES
         and not record["alpha"] and not record["masks"] and record["training"]==[800,600]
         and record["script"]==c.adapter_sha,"input adapter")
    orig=safe(c.j,c.j/f"data/small_overlap/scan{n}")
    for parent,table in [(orig,record["sources"]),(src,record["inputs"])]:
        for k,h in table.items():
            need(u.sha(safe(parent,parent/k))==h,("input digest",n,k))
    need(len(record["sources"])==8 and len(record["inputs"])==8,"three images, camera and dense inputs")
    release=o.data_signature(record["sources"])
    if n in (24,40):
        need(release=={24:"341f6bf357ec9b4405342871a4970872872bc4091e2828d1d2b675650a7c8953",
                      40:"195d40fe968c73b2e4c0e4fb6d1fba266e91cd55d2e29112bc91878674b93d59"}[n],
             "approved pilot input digest")
    else:
        need(o.scene_inputs(c.j,n)[0]==o.DATA[n][0],"full input release")
    pri=priors(c,n,record,src)
    files={}
    for key in ("cfg_args","cameras.json","input.ply","chkpnt7000.pth","chkpnt12000.pth"):
        p=safe(root,root/key)
        need(p.stat().st_size>0,key)
        files[key]=u.sha(p)
    need(files["input.ply"]==record["inputs"]["dense/fused.ply"],"foreign initialization")
    call=ast.parse((root/"cfg_args").read_text().strip(),mode="eval").body
    need(isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
         and call.func.id=="Namespace" and not call.args,"cfg_args format")
    cfg={k.arg:ast.literal_eval(k.value) for k in call.keywords}
    need(Path(cfg["source_path"])==src and Path(cfg["model_path"])==root and cfg["resolution"]==2
         and cfg["sh_degree"]==3 and not cfg.get("eval",False),"training configuration")
    cams=c.p.read(root/"cameras.json")
    need(len(cams)==3 and len(record["views"])==3,"camera count")
    for i,(cam,ref) in enumerate(zip(sorted(cams,key=lambda a:a["img_name"]),record["views"])):
        K=np.array(ref["K_pixel_center"])
        E=np.linalg.inv(np.array(ref["w2c_normalized"]))
        need(cam["img_name"]==f"{i:04d}" and ref["camera"]==IDS[i] and
             (cam["width"],cam["height"])==(1600,1200) and
             np.allclose([cam["fx"],cam["fy"]],np.diag(K)[:2],rtol=0,atol=1e-4)
             and np.allclose(cam["rotation"],E[:3,:3],atol=1e-5,rtol=0)
             and np.allclose(cam["position"],E[:3,3],atol=1e-5,rtol=0),"camera mismatch")
    fld=field(safe(root,root/"point_cloud/iteration_15000/point_cloud.ply"),o)
    raw,post=[o.ply(safe(root,root/(PREFIX+k)),"mesh") for k in ("fuse.ply","fuse_post.ply")]
    need(not raw["bad"] and not post["bad"] and 0<post["faces"]<=raw["faces"]
         and 0<post["vertices"]<=raw["vertices"],"native mesh quality")
    mat=u.camera(c.j,n)
    need(np.array_equal(mat,np.array(record["scale_mat_to_dtu_mm"],dtype="f4")),"scale matrix")
    native=Path(post["path"])
    unit=u.units(native,c.data,n,mat)
    need(unit["vertices"]==post["vertices"] and unit["faces"]==post["faces"],"mesh readback")
    srcinfo=dict(training=files,field=fld,raw=raw,post=post,record=u.sha(rec),priors=pri,
                 method="FatesGS with DP-GS 3-view COLMAP dense initialization, Marigold median of four",
                 upstream=FATES,iteration=15000,branch="native bounded TSDF fuse_post")
    srcinfo["identity"]=o.data_signature(srcinfo)
    req=dict(mode="FatesGS",scan=n,views=3,source=srcinfo,mesh=str(native),mesh_sha=post["sha256"],
             release=release,truth=o.gt_signature(c.j,n),official=u.OFFICIAL,evaluator=u.EVALUATOR,
             seed=u.SEED,workers=u.WORKERS,versions=c.sw,program=c.g.UNIFIED,scale_mat=mat.tolist(),
             controller=c.own,camera_file=record["sources"]["cameras.npz"])
    return NS(n=n,req=req,src=native,mat=mat,source=dict(mesh=post,unit_check=unit,provenance=srcinfo),
              root=safe(c.dest,c.dest/f"scan{n}"))


def run(c,a,n):
    g=c.g
    with g.locked(c,a.wait):
        s=original(c,n)
        print("FATES_SCORE_READY",n,s.req["source"]["identity"],s.req["mesh_sha"],
              s.req["source"]["field"]["vertices"],s.source["mesh"]["faces"],flush=True)
        if a.operation=="audit":
            return dict(n=n,request=s.req)
        fresh,verify=c.controller(s)
        cp=safe(s.root,s.root/"complete.json")
        pending=list(s.root.glob("attempt-*/ready.json"))
        if cp.exists():
            seal=c.p.read(cp)
            wd=safe(s.root,Path(seal["attempt"]))
        else:
            need(a.operation=="run",("unscored",n))
            need(len(pending)<=1,"ambiguous interrupted receipts")
            if pending:
                staged=safe(s.root,pending[0])
                wd,seal=staged.parent,c.p.read(staged)
            else:
                wd,seal=fresh(c,a,s)
        staged=safe(wd,wd/"ready.json")
        stamp=c.p.sha(staged)
        need(c.p.read(staged,stamp)==seal,"different staged receipt")
        x,values=verify(c,s,wd,seal)
        need(seal["original_vis_bytes"]==sum(e["original_bytes"] for e in seal["archive"].values()),
             "point cloud accounting")
        c.guard()
        if not cp.exists():
            os.link(staged,cp)
            g.sync(s.root)
        need(c.p.sha(cp)==stamp,"published SHA")
        row=dict(n=n,FatesGS=values,receipt=str(cp),sha256=stamp,native=seal["native"],versions=c.sw,
                 mesh=s.req["mesh_sha"],world=x.r["result"]["world_sha"],camera=s.req["camera_file"],
                 metrics=x.r["files"]["output/metrics.json"],risk=x.r["files"]["output/risk.json"],
                 trace=x.r["files"]["output/dtueval-trace.json"],field=s.req["source"]["field"]["sha256"],
                 seconds=x.r["result"]["evaluation_seconds"],source=s.req["source"]["identity"])
        print("FATES_SCORE_VERIFIED",n,values,cp,stamp,flush=True)
        return row


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("audit","run","verify"))
    p.add_argument("--scans",nargs="+",type=int,default=[24,40])
    p.add_argument("--all",action="store_true",help="all 15 predeclared scenes, when training is finished")
    p.add_argument("--wait",action="store_true")
    p.add_argument("--limit-gib",type=float,default=8.)
    p.add_argument("--reserve-gib",type=float,default=2.)
    p.add_argument("--adapter-sha",default=ADAPTER,help="approved input producer for an expanded cohort")
    p.add_argument("--predict-sha",default=PREDICT,help="approved prior producer for an expanded cohort")
    a=p.parse_args()
    c=setup()
    need(0<a.limit_gib<=64 and 0<a.reserve_gib<=1024,"budget")
    scans=list(c.o.ORDER) if a.all else a.scans
    need(set(scans)<=set(c.o.ORDER) and len(scans)==len(set(scans)),"invalid subset")
    c.adapter_sha,c.predict_sha=map(c.p.pin,(a.adapter_sha,a.predict_sha))
    report=safe(c.dest,c.dest/f"sessions/{time.time_ns()}")
    report.mkdir(parents=True)
    print("FATES_SCORE_SESSION",report,scans,c.sw,c.own,flush=True)
    c.B.save(report/"request.json",dict(operation=a.operation,scans=scans,versions=c.sw,
             pins={str(k):h for k,h in c.codes.items()},adapter=c.adapter_sha,prior=c.predict_sha))
    rows=[]
    for n in scans:
        try:
            row=run(c,a,n)
            c.B.save(report/f"scan{n}.json",row)
            rows.append(row)
        except BaseException:
            c.B.save(report/f"failed-{n}.json",dict(error=traceback.format_exc()))
            raise
    if a.operation=="audit":
        print("FATES_AUDIT_COMPLETE",scans,flush=True)
        return
    full=set(scans)==set(c.o.ORDER)
    keys=("CD","A","C","F1","F5","cap")
    means={k:sum(row["FatesGS"][k] for row in rows)/len(rows) for k in keys}
    out=report/"summary.json"
    stamp=c.B.save(out,dict(full15=full,scans=scans,equal_scene_mean=means,rows=rows,
        mode="FatesGS adapted 3-view DTU, 15000, native bounded fuse_post",
        units="CD A C cap in mm, F1 F5 in percent. F1 uses <=1 mm before truncation.",
        publication="15-scene cohort" if full else "subset only"))
    print("FATES_MEAN15" if full else "FATES_SUBSET",scans,means,out,stamp,flush=True)


if __name__=="__main__":
    main()
