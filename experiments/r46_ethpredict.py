"""ETH3D pilot: use the exact K5 geometry and compact SH3 path. No depth maps or held photos."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,time,json,os
import numpy as np,torch,cv2
from . import r46_ethinput as I,r46_ethcam as C,r46_rowengine as D,r42_native as V,r41_triplet as k,r43_record as rec

BRANCH=("unit","meter")
SOLVER="0cf4c402bafff7cee24adfd950aee8e1aef38b0d1e3929b2ad8f170f577cc1c5"
def path(scene,key):
    assert key in (*BRANCH,"lock")
    return rec.checked(I.here(scene).parent/key)
def inputs(scene,pin):
    d=I.here(scene)
    q=rec.read(d/"verified.json",pin)["request"]
    rec.verify(d,q)
    assert q["scene"]==scene and set(q["inputs"])=={"jpg","undistorted"}
    cam=q["camera"];e=C.poses(d/"undistorted_images.txt",cam)
    assert C.ranking(cam,e)==q["choice"]
    src=q["choice"]["source"];names=src+[x[1] for x in q["choice"]["held"]]
    assert len(names)==len(e) and set(names)==set(e)
    return d,q,cam,e,names
def metadata(q,v,pin):
    u=q["choice"]["unit"] if v=="unit" else 1.
    profile=D.identity()
    assert (profile["sh_degree"],profile["traj"],profile["reg"],profile["solver"])==(3,24,.035,SOLVER)
    profile.update(sources=q["choice"]["source"],input="rectified-ETH3D",unit=u)
    code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,D.__file__,k.__file__,I.__file__,C.__file__,V.__file__,V.cal.__file__,V.front.__file__)}
    assert all(code[k]==h for k,h in q["code"].items() if k in code)
    return json.loads(json.dumps(dict(input=pin,scene=q["scene"],variant=v,profile=profile,
        da3=k.base.UPSTREAM_SHA,raft=k.SHA,model=k.base.FILES,steps=[180,49,48,24],video=0,code=code)))
def archive(f,**a):
    for s,x in a.items():
        assert np.isfinite(x).all(),s
    with rec.produce(f) as h:np.savez(h,**a)
def infer(scene,v,pin):
    assert v in BRANCH and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    torch.set_num_threads(2);cv2.setNumThreads(1)
    d,q,cam,pose,names=inputs(scene,pin)
    req=metadata(q,v,pin);profile=req["profile"]
    out=path(scene,v);rec.put(out/"request.json",req)
    if (out/"verified.json").exists():
        rec.verify(out,req);print("ETH_PRED",v,I.src(out),flush=True);return
    tic=time.monotonic();times={}
    def mark(label):
        torch.cuda.synchronize()
        assert label not in times
        times[label]=time.monotonic()-tic
        print("ETH_MARK",v,label,round(times[label],3),flush=True)
    model,api,_=k.setup();net=k.getnet()
    k.reset39();torch.cuda.reset_peak_memory_stats();mark("weights")
    name,trip,signs=k.read_inputs(d/(v+".json"))
    assert name==scene.replace("_","")+v
    u=profile["unit"];sel=dict(q["choice"],unit=u)
    K=C.matrix(cam,672,504);E=np.stack([C.norm(pose[t],sel) for t in names])
    np.testing.assert_allclose(E[:3],trip[1],rtol=0,atol=1.e-7)
    mark("inputs")
    with TemporaryDirectory(dir=out,prefix="work-") as tmp:
        work=rec.checked(Path(tmp))
        w,summary,peak=V.estimate(trip,api,model,net,None,work);mark("depth_flow")
        np.testing.assert_allclose(w["K"],np.stack([K]*3),rtol=0,atol=.0005)
        np.testing.assert_allclose(w["E"],E[:3],rtol=0,atol=1.e-7)
        a=k.movement(w,"K",work,req);mark("position")
        ref=k.refine39;extra={}
        def capture(*args):
            result=ref(*args)
            assert not extra
            extra["refined"]=k.arr(result[0]).copy()
            return result
        with torch.no_grad(),patch.object(k,"refine39",capture),patch.object(D,"identity",lambda:profile),D.trajectory(mark),D.points():
            field,counts,tests=k.surface(trip,w,a,work);mark("field")
            mesh=k.export(work,w);mesh["path"]=str(out/"surface.ply");mark("mesh")
        assert rec.read(work/"profile.json")==profile and field["count"]==1016064 and field["degree"]==3 and mesh["vertices"]>0
        assert field["sha"]==rec.sha(work/"field.json") and mesh["sha"]==rec.sha(work/"surface.ply")
        with np.load(work/"median.npz",allow_pickle=False) as f:median=f["z"]
        keys=dict(da3=w["z"],center=w["center"],move=a["z"],**extra)
        assert all(v0.shape==median.shape==(3,504,672) and (v0>0).all() for v0 in keys.values())
        archive(work/"stages.npz",**keys,keep=w["keep"],conf=w["conf"])
        views=[]
        with torch.no_grad():
            obj=D.fetched(work,field["sha"])
            for j,t in enumerate(names):
                # Match actual source intrinsics, including the original float32 rounding.
                A,B=(w["K"][j],w["E"][j]) if j<3 else (K,E[j])
                r=D.rays(obj,A,B,504,672)
                rays={x:D.sh.numpy(y) for x,y in r.items()}
                assert set(rays)=={"z","rgb","alpha"} and rays["rgb"].shape==(504,672,3)
                if j<3:assert np.array_equal(rays["z"],median[j])
                file=f"view{j:03d}.npz"
                archive(work/file,K=A,E=B,**rays)
                views.append(dict(name=t,index=j,file=file,kind="input" if j<3 else "held",
                    alpha=float(rays["alpha"].mean()),positive=float((rays["z"]>0).mean())))
        mark("rendered")
        rec.table(work/"views.csv",views)
        keep=[*D.PRODUCT,"surface.ply","median.npz","stages.npz","profile.json","intrinsics.json",
            "solver_diagnostic.csv","sensors.csv","matches.csv","solver.csv","checks.csv","color.csv","trace.csv","source.csv","rates.csv","views.csv",
            *[x["file"] for x in views]]
        files=[out/"request.json"]
        for f in keep:
            src=rec.checked(work/f);target=rec.checked(out/f);h=rec.sha(src)
            if not target.exists():os.link(src,target)
            rec.match(target,h);files.append(target)
        peak=max(peak,torch.cuda.max_memory_allocated())
        mark("saved")
        rec.seal(out,req,files,field=field,mesh=mesh,summary=summary,views=views,peak=int(peak),times=times,
            inputs=signs,measurement=counts,tests=tests,bytes=sum(f.stat().st_size for f in files))
    rec.verify(out,req)
    print("ETH_PRED",v,I.src(out),field["count"],mesh["vertices"],peak,flush=True)

def lock(scene,pin,sigs):
    d,q,cam,pose,names=inputs(scene,pin)
    req=dict(scene=scene,input=pin,pins=dict(zip(BRANCH,sigs)),views=names)
    assert len(sigs)==2 and len(set(sigs))==2
    for v in BRANCH:
        data=path(scene,v)
        rec.match(data/"verified.json",req["pins"][v])
        r=rec.verify(data,metadata(q,v,pin))
        assert [x["name"] for x in r["views"]]==names and len(r["views"])==len(pose)
        assert all(y["file"] in r["files"] for y in r["views"])
    out=path(scene,"lock")
    rec.put(out/"request.json",req);rec.seal(out,req,[out/"request.json"]);rec.verify(out,req)
    print("ETH_LOCK",I.src(out),flush=True)
if __name__=="__main__":
    assert __debug__
    act,scene,pin,*extra=sys.argv[1:]
    if act=="lock":lock(scene,pin,extra)
    else:
        assert not extra
        infer(scene,act,pin)
