"""46P. MASt3R -> official DP-GS training on the same three images as K5.
Checks and observation-only hooks capture scene state, source cameras, normal activation and depth propagation.
"""
from pathlib import Path
import argparse,sys,hashlib,os,tempfile,time,runpy,json,shutil
from unittest.mock import patch
import numpy as np
import torch
from . import r46_dpinputs as I,r46_dpcal as C,r46_dppriors as P
from .r46_dpinputs import rec,HOME,W,SRC,SIX,IDS
PRIOR={"mast55":"c32a30dac86be3a123b191148f23068b8582a5b3bf7645fc5395b7128066b3ba","mast63":"7bdc6aa7a7669960f59ea0c08ebe7797561b5cfc71cce32aace75adeab9fa8e5","mast65":"a3c110b35fe84a8f09b08a6bb3fcafde0bc39be3e1c6ba202c578b765dd5c08f","mast69":"a48c9b2f5531da1c1b758bb7f165260ec96ba01006c6a72bcb20b025d422821e","mast83":"f9c79ec2e1a6ecdcc7fdf0d7b9ad452776bfc87af28d4c4ad7968402f28b058c","mast97":"1efe18fe66ce8f9d2fb22a01988e0ffd02cd58802efedd6c1501d80ebfefe09e","normal55":"ff7395aa744aa04e523cf13a0f7d267c7902181df6fb8ba59d8a0afbedd948b3","normal63":"a8fb6955cb6c07abd8bc3bef70694a496665e290a9bed3f43cb0c8beabb811b5","normal65":"f89664e619a9388a558111c963c9a3ffa35f92f2fdbb03800db4d1cdb4a962f7","normal69":"77257fcfba7894783caf3858d1494963fd44c8e2ef880270eaa1a5a543f5f0d2","normal83":"3d890f59a9667b594734d3e87f68b5201edb1a37c049f0cf513430abba0eff03","normal97":"23b041e73b0fa86e58da1aa3e96170a66529e91b5b0f50a8666f485cf433736b"}
CAL={"DPO":"7be6bf97c9f2e9ccfc9cb590dab86e0479da055d91cb1363e1dd7b1711520b80","DPP":"09326f29ca555b0ef08d7cfa78c3b560c93ae46a6517467e7e941c10daf13e2d"}
ITER=10000
POINT="point_cloud/iteration_10000/point_cloud.ply"
def validate(n):
    src,z,h=P.source(n)
    a,p,u=P.verify(n,"mast","b",PRIOR["mast"+str(n)])
    b,q,v=P.verify(n,"normal","b",PRIOR["normal"+str(n)])
    fs={f"images/{j:06d}.png":src/f"images/{j:06d}.png" for j in IDS}
    fs.update({"sparse/0/"+f:src/"sparse/0"/f for f in ["images.bin","cameras.bin","points3D.bin"]})
    fs["mast3r/points.ply"]=a/"result/points.ply"
    for j in IDS:
        f=f"normals_metric3d/{j:06d}.npy";fs[f]=b/f
    assert len(fs)==10 and all(f.is_file() for f in fs.values())
    req=dict(scan=n,inputs=h,mast=p,normal=q,count=u["metadata"]["count"],files={k:rec.sha(f) for k,f in fs.items()})
    return fs,z,req
def bundle(n,stage=False):
    fs,z,req=validate(n);d=rec.checked(HOME/f"inputs/b/scan{n}")
    if stage and not (d/"verified.json").exists():
        for name,f in fs.items():
            with f.open("rb") as r,rec.produce(d/name) as o:shutil.copyfileobj(r,o)
        rec.seal(d,req,[d/k for k in fs])
    assert rec.verify(d,req)["files"]==req["files"]
    assert set(str(f.relative_to(d)) for f in d.rglob("*") if f.is_file())==set(fs)|{"verified.json"}
    return d,z,req
def location(n,t,arm,probe=False):
    assert n in SIX and t.isalnum() and arm in CAL
    return rec.checked(HOME/("init" if probe else "fit")/t/f"scan{n}"/arm)
def work(d):
    assert not d.exists() and HOME in d.parents
    d.mkdir(parents=True);os.chdir(d);assert Path.cwd()==d
    tmp=rec.checked(rec.ROOT/"p46-tmp"/hashlib.sha256(str(d).encode()).hexdigest()[:14])
    assert not tmp.exists() and len(str(tmp))<69;tmp.mkdir(parents=True)
    for k in ("TMPDIR","TMP","TEMP"):os.environ[k]=str(tmp)
    tempfile.tempdir=str(tmp)
def entry(arm):
    cal=HOME/"calcheck/b"/arm
    rec.match(cal/"verified.json",CAL[arm]);r=rec.verify(cal)
    assert r["request"]["code"]==rec.sha(Path(C.__file__)) and r["request"]["dll"]==C.LIB[arm]
    return C.launch(arm,True)
def scene_check(s,a,gauss,arm,z,req,src,model):
    assert torch.initial_seed()==0 and not torch.backends.cuda.matmul.allow_tf32
    assert Path(a.model_path)==model and Path(a.source_path)==src
    assert a.sfm_type=="mast3r_sfm" and a.dataset_name=="DTU" and a.resolution==2 and not a.eval
    assert a.iterations==ITER and a.sh_degree==2 and a.depth_propagation_iters==10 and a.opacity_decay
    assert a.depth_smooth_weight==.03 and not a.white_background and a.prior_normal_weight==.1
    assert a.normal_guided_start_iter==4000 and a.multi_view_weight_from_iter==3000 and a.prior_normal_iter==3000
    rec.match(model/"input.ply",req["files"]["mast3r/points.ply"])
    assert int(gauss.get_xyz.shape[0])==req["count"]
    cams=s.getTrainCameras();assert len(s.getTestCameras())==0 and sorted(int(c.image_name) for c in cams)==list(IDS)
    rows=[]
    for c in cams:
        name=c.image_name;i=IDS.index(int(name));assert c.resolution==(800,600)
        assert Path(c.image_path)==src/"images"/(name+".png")
        E=np.asarray(z["unitE"][i]);K=np.asarray(z["K"][i])
        K[:2,2]+=.5;K[:2]/=2;K[:2,2]-=.5
        err=C.axis(c,K,E,arm=="DPP")
        normal=np.load(src/"normals_metric3d"/(name+".npy"),allow_pickle=False)
        expect=torch.nn.functional.normalize(C.tensor(normal),dim=-1)
        assert tuple(c.gt_normal.shape)==(600,800,3) and torch.equal(c.gt_normal,expect)
        assert c.nearest_names and all(int(k) in IDS and k!=name for k in c.nearest_names)
        assert c.original_image.shape==(3,600,800)
        rows.append(dict(name=name,peers=c.nearest_names,axis=list(err),principal=[float(c.Cx),float(c.Cy)],
            rgb=I.sha(C.cpu(c.original_image)),normal=I.sha(C.cpu(c.gt_normal)),
            edge=float(c.gt_normal_edge.mean().item())))
    return dict(seed=torch.initial_seed(),points=req["count"],xyz=I.sha(C.cpu(gauss.get_xyz)),cameras=rows,
                config=json.loads(json.dumps(vars(a),allow_nan=False)),extent=float(s.cameras_extent))
class InitDone(Exception):pass
def argv(src,model):
    return ["-s",str(src),"-m",str(model),"--dataset_name","DTU","--resolution","2","--iterations","10000",
        "--sfm_type","mast3r_sfm","--opacity_decay","--depth_smooth_weight","0.03","--depth_propagation_iters","10"]
def train(n,t,arm,probe):
    root=entry(arm)
    from scene import Scene
    from utils import graphics_utils
    src,z,req=bundle(n);d=location(n,t,arm,probe);model=d/"model"
    args=argv(src,model)
    q=dict(arm=arm,scan=n,init_only=probe,cal=CAL[arm],inputs=rec.sha(src/"verified.json"),prior=req,
        args=args,tag=t,source=rec.sha(Path(__file__)),commit=I.CODE,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
    work(d);rec.put(d/"request.json",q)
    init=Scene.__init__;weight=graphics_utils.get_depth_candidate_weights;save=Scene.save
    evidence=[];checks=[];calls=0
    def setup(s,a,g,*aa,**kw):
        init(s,a,g,*aa,**kw)
        ev=scene_check(s,a,g,arm,z,req,src,model)
        evidence.append(ev);rec.put(d/"effective.json",ev)
        print("DP_EFFECTIVE",arm,n,ev["seed"],ev["points"],[(x["name"],x["peers"]) for x in ev["cameras"]],flush=True)
        if probe:raise InitDone
    def weights(*a,**kw):
        nonlocal calls
        calls+=1
        if calls==1:print("DP_PROPAGATE",arm,n,flush=True)
        return weight(*a,**kw)
    def check(s,i,*a,**kw):
        assert i==ITER
        checks.append(dict(iteration=int(i),active=int(s.gaussians.active_sh_degree),count=int(s.gaussians.get_xyz.shape[0]),propagations=calls))
        return save(s,i,*a,**kw)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize();start=time.monotonic()
    stdout=sys.stdout
    try:
        with patch.object(Scene,"__init__",setup),patch.object(Scene,"save",check),patch.object(graphics_utils,"get_depth_candidate_weights",weights):
            P.invoke(root/"train.py",args)
    except InitDone:
        assert probe
    finally:sys.stdout=stdout
    torch.cuda.synchronize();seconds=time.monotonic()-start;peak=torch.cuda.max_memory_allocated()
    assert len(evidence)==1 and rec.read(d/"effective.json")==evidence[0]
    if not probe:
        from plyfile import PlyData
        assert len(checks)==1 and checks[0]["active"]==2 and checks[0]["propagations"]==calls
        a=PlyData.read(model/POINT)["vertex"]
        assert len(a)==checks[0]["count"]>0 and all(np.isfinite(a[k]).all() for k in a.data.dtype.names)
        assert (model/"app_model/iteration_10000/app.pth").is_file()
        # Zero propagation is an outcome to report. Never discard a scene because it performed poorly.
        print("DP_FINAL",arm,n,checks[0]["count"],calls,flush=True)
    else:assert calls==0 and not checks
    assert rec.verify(src,req)["files"]==req["files"]
    files=[d/"request.json",d/"effective.json"]+sorted(f for f in model.rglob("*") if f.is_file() and not f.name.startswith("events.out."))
    rec.seal(d,q,files,seconds=seconds,peak=peak,checks=checks)
    rec.verify(d,q)
    print("DP_FIT" if not probe else "DP_INIT",arm,n,rec.sha(d/"verified.json"),round(seconds,4),peak,flush=True)
def verify(n,t,arm,h):
    d=location(n,t,arm);rec.match(d/"verified.json",h)
    r=rec.verify(d);q=r["request"];src,z,req=bundle(n)
    assert q["prior"]==req and q["scan"]==n and q["arm"]==arm and not q["init_only"] and q["tag"]==t
    assert q["args"]==argv(src,d/"model") and q["cal"]==CAL[arm] and "model/"+POINT in r["files"]
    assert rec.read(d/"request.json")==q and r["checks"][0]["iteration"]==ITER
    return d,r,src,z
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("inputs","init","train"));p.add_argument("tag")
    p.add_argument("arm",nargs="?",choices=CAL);p.add_argument("scan",nargs="?",choices=SIX,type=int)
    a=p.parse_args();assert __debug__
    if a.stage=="inputs":
        for n in SIX:
            d,z,req=bundle(n,True)
            print("DP_PACK",n,req["count"],rec.sha(d/"verified.json"),flush=True)
    else:train(a.scan,a.tag,a.arm,a.stage=="init")
if __name__=="__main__":main()
