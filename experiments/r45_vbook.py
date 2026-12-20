"""Locked R45B pilot. Validate inputs, reserve trials atomically and preserve failed slots."""
from pathlib import Path
import os,sys,json,time,argparse,hashlib,numpy as np,traceback
HOME=Path("/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round45/job-18193332")
ROOT=HOME/"results/45B-pilot/trial1"
GUIDE=ROOT/"guides/guided1"
LOCK="53797337df33ffa06410371ae10f43c49a1385496982b2eb3502915333a74ff0"
ARMS=["Left","Right","Static","Turn"]
SEEDS=[440031,440047]
SCANS=[37,40]
def sha(p):
    assert p.resolve()==p and HOME in p.parents
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def write(p,x):
    assert p.resolve()==p and ROOT in p.parents
    with p.open("x",encoding="utf8") as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False)
def read(p,h):
    assert sha(p)==h
    return json.loads(p.read_bytes())
def guide(n,arm):
    assert n in SCANS and arm in ARMS
    q=read(GUIDE/"sealed/verified.json",LOCK)["request"];assert q["types"]==ARMS
    p=GUIDE/f"scan{n}"
    z=read(p/"verified.json",q["pins"][str(n)])
    assert z["request"]["routes"]==q["routes"] and z["request"]["scan"]==n
    files=z["files"];f=p/(arm+".npz")
    for k in [f.name,"camera.npz"]:assert sha(p/k)==files[k]
    with np.load(f,allow_pickle=False) as x:rgb=x["rgb"]
    assert rgb.shape==(16,576,1024,3) and rgb.dtype==np.uint8 and not (rgb[:,:,:128].any() or rgb[:,:,896:].any())
    p0=dict(lock=LOCK,guide=files[f.name],poses=files["camera.npz"],input_sha=hashlib.sha256(rgb.tobytes()).hexdigest())
    return rgb,p/"camera.npz",p0
def dest(model,n,arm,seed):
    assert n in SCANS and arm in ARMS and seed in SEEDS and model in ["viewcrafter","cami2v"]
    d=ROOT/model/f"scan{n}"/f"{arm}-{seed}"
    assert d.resolve()==d and ROOT.resolve()==ROOT
    return d
def output(d,a,meta,torch):
    assert a.ndim==4 and a.shape[0]==16 and a.shape[-1]==3 and torch.isfinite(a).all()
    mi,ma=float(a.min()),float(a.max());sat=float((a.abs()>1).float().mean())
    a=a.float().clamp(-1,1)
    files={"request.json":sha(d/"request.json")}
    for k,b in [("frames.npy",((a+1.)*127.5).round().byte()),("clipped.npy",a.half())]:
        r=b.cpu().contiguous().numpy()
        with (d/k).open("xb") as f:np.save(f,r,allow_pickle=False)
        assert np.array_equal(np.load(d/k,allow_pickle=False),r)
        files[k]=sha(d/k)
    info=dict(shape=list(a.shape),raw_min=mi,raw_max=ma,outside=sat,files=files,**meta)
    write(d/"verified.json",info)
    return sha(d/"verified.json")
def slots(p):
    p.add_argument("--scan",type=int,choices=SCANS,required=True)
    p.add_argument("--begin",type=int,default=0);p.add_argument("--end",type=int,default=8)
    x=p.parse_args();assert 0<=x.begin<x.end<=8
    return x.scan,[(a,s) for s in SEEDS for a in ARMS][x.begin:x.end]
