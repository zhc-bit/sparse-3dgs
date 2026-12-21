"""46P. Invoke the pinned author's MASt3R and normal inference code separately on 3-source bundles.
Keep calibration, sensor domain, scene identity and artifact receipts independent of every scoring process.
"""
import argparse,os,sys,runpy,random,shutil,time,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from . import r46_dpinputs as I
from .r46_dpinputs import rec,HOME,W,SRC,WEIGHTS,MAST,RET,BOOK,MET,SIX,IDS
SOURCES="34a1cd24a4b59d4b8553a5e176e2e7e57e61c7324328a475e9f30590f34bbf2b"
def source(n):
    rec.match(HOME/"source-lock/verified.json",SOURCES)
    return I.sealed(n)
def prior(n,kind,run):
    assert n in SIX and kind in ("mast","normal") and run.isalnum()
    return rec.checked(HOME/"priors"/(kind+run)/f"scan{n}")
def link(f,p):
    assert f.resolve(strict=True)==f and rec.ROOT in f.parents and p.parent.resolve(strict=True)==p.parent and HOME in p.parents
    if not p.exists():p.symlink_to(f,target_is_directory=f.is_dir())
    assert p.resolve(strict=True)==f
def invoke(path,args):
    print("DP_CALL",path.name,*args,flush=True)
    sys.path.insert(0,str(path.parent))
    sys.argv=[str(path),*map(str,args)]
    runpy.run_path(str(path),run_name="__main__")
def normals(src,d):
    link(SRC/"Metric3D/mono",d/"mono")
    (d/"weight").mkdir(exist_ok=False);link(MET,d/"weight"/MET.name)
    read=torch.load
    original=torch.nn.Module.load_state_dict
    loaded=[];calls=[]
    def loader(path,*a,**kw):
        assert Path(path).resolve(strict=True)==MET
        return read(path,*a,**dict(kw,weights_only=True))
    def verify(net,sd,*a,**kw):
        out=original(net,sd,*a,**kw)
        if len(sd)>100:
            train=set(dict(net.named_parameters()))
            bad=sorted(train.intersection(out.missing_keys))
            print("DP_MET_KEYS",len(sd),len(out.missing_keys),len(out.unexpected_keys),len(bad),bad[:3],flush=True)
            assert set(out.missing_keys)==set(bad)=={"depth_model.encoder.mask_token"} and not out.unexpected_keys
            m=net.depth_model.encoder
            assert not m.mask_token.detach().count_nonzero()
            prepare=m.prepare_tokens_with_masks
            def guard(x,masks=None):
                assert masks is None
                calls.append(tuple(x.shape))
                return prepare(x,masks)
            m.prepare_tokens_with_masks=guard
            loaded.append(dict(count=len(sd),missing=out.missing_keys,extra=out.unexpected_keys,absent=bad))
        return out
    with patch.object(torch,"load",loader),patch.object(torch.nn.Module,"load_state_dict",verify):
        invoke(SRC/"Metric3D/test.py",["--data_dir",d,"--image_folder",src/"images","--resolution","2","--get_normal"])
    assert len(loaded)==1 and len(calls)==3 and all(q[0]==1 for q in calls),calls
    print("DP_UNMASKED",calls,flush=True)
    root=d/"normals_metric3d"
    assert sorted(p.stem for p in root.glob("*.npy"))==[f"{j:06d}" for j in IDS]
    stats={}
    for j in IDS:
        p=root/f"{j:06d}.npy";a=np.load(p,allow_pickle=False)
        assert a.shape==(600,800,3) and a.dtype==np.float32 and np.isfinite(a).all() and a.std()>.005
        norm=np.linalg.norm(a,axis=2)
        assert np.mean(norm>.5)>.95
        stats[str(j)]=dict(length=np.quantile(norm,[.01,.5,.99]).tolist(),mean=a.mean((0,1)).tolist())
    return dict(stats=stats,load=loaded,calls=[list(x) for x in calls]),sorted(root.iterdir())
def mast(src,d):
    # The official script deletes ./tmp. Run inside a new empty workspace private to this single source triplet.
    assert Path.cwd()==d and not (d/"tmp").exists()
    real=shutil.rmtree
    def scoped(p,*a,**kw):
        t=Path(p).resolve(strict=True)
        assert (d in t.parents or Path(os.environ["TMPDIR"]) in t.parents) and not Path(p).is_symlink()
        return real(p,*a,**kw)
    with patch.object(shutil,"rmtree",scoped):
        invoke(SRC/"mast3r/run_mast3r.py",["--scene_path",src,"--output_dir",d/"result","--use_all_images",
            "--gpu","0","--weights_path",MAST,"--retrieval_model",RET])
    return mast_stats(src,d)
def mast_stats(src,d):
    import open3d as o3d
    m=rec.read(src/"mapping.json");root=d/"result"
    pc=o3d.io.read_point_cloud(str(rec.checked(root/"points.ply")))
    x=np.asarray(pc.points);c=np.asarray(pc.colors)
    assert len(x)>0 and c.shape==x.shape and np.isfinite(c).all() and np.isfinite(x).all() and np.std(c)>.0001
    hits=np.zeros((len(x),),dtype="i4")
    for K,E in zip(np.array(m["K"]),np.array(m["unitE"])):
        a=(x@E[:3,:3].T+E[:3,3])@K.T
        keep=a[:,2]>0.;uv=a[:,:2]/np.where(keep[:,None],a[:,2:],1.)
        hits+=(keep&(uv[:,0]>=-.5)&(uv[:,0]<1599.5)&(uv[:,1]>=-.5)&(uv[:,1]<1199.5))
    q=dict(count=len(c),hits=np.bincount(hits,minlength=4).tolist(),ranges=np.quantile(x,[.02,.5,.98],axis=0).tolist())
    print("DP_COORD",q["count"],q["hits"],q["ranges"][1],flush=True)
    files=sorted(p for p in root.rglob("*") if p.is_file())
    return q,files
def verify(n,kind,run,h=None):
    d=prior(n,kind,run);f=d/"verified.json"
    if h:rec.match(f,h)
    s=rec.verify(d);req=s["request"];src,z,pin=source(n)
    assert req["stage"]==kind and req["inputs"]==pin and req["scan"]==n and req["external"]==I.external()
    assert req["count"]==len(list((src/"images").iterdir()))==3
    assert rec.read(d/"request.json")==req and rec.read(d/"audit.json")==s["metadata"]
    return d,rec.sha(f),s
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("mast","normal"));p.add_argument("scan",type=int,choices=SIX);p.add_argument("tag")
    a=p.parse_args();assert __debug__ and torch.cuda.device_count()==1
    src,z,h=source(a.scan)
    d=prior(a.scan,a.stage,a.tag)
    if not (d/"verified.json").exists():
        assert not d.exists()
        for f in ((MAST,RET,BOOK) if a.stage=="mast" else (MET,)):rec.match(f,WEIGHTS[f])
        q=dict(scan=a.scan,stage=a.stage,inputs=h,count=3,external=I.external(),seed=22,
             version=str(torch.__version__),source=rec.sha(Path(__file__)),caller=rec.sha(Path(I.__file__)))
        rec.put(d/"request.json",q);os.chdir(d)
        assert d==Path.cwd() and HOME in d.parents
        temp=rec.checked(rec.ROOT/"p46-tmp"/(a.stage+a.tag+str(a.scan)))
        assert len(str(temp))<=69;temp.mkdir(parents=True)
        import tempfile
        for key in ("TMPDIR","TMP","TEMP"):os.environ[key]=str(temp)
        tempfile.tempdir=str(temp)
        torch.manual_seed(22);np.random.seed(22);random.seed(22);torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        out,files=(mast if a.stage=="mast" else normals)(src,d)
        torch.cuda.synchronize();dt=time.monotonic()-start
        maximum=torch.cuda.max_memory_allocated()
        rec.put(d/"audit.json",out)
        rec.seal(d,q,[d/"request.json",d/"audit.json",*files],seconds=dt,peak=maximum,metadata=out)
    root,h,s=verify(a.scan,a.stage,a.tag)
    print("DP_PRIOR",a.stage,a.scan,h,round(s["seconds"],4),s["peak"],flush=True)
if __name__=="__main__":main()
