"""45F1. Pair physical guide frames with normalized two-scale source contributions from K5.
No truth photographs or scoring records are available in this module.
"""
from . import r46_hull as P,r41_triplet as k
from .r46_hull import B,M,R,Q,V,D,rec,sh,io,torch,np,Path,mean,table,argparse,os,gc
import cv2,hashlib,math
from scipy.spatial.transform import Rotation
ROOT=rec.checked(rec.base(46)/"results/45F1-guide")
SCANS=(37,40)
PAIRS=("near","wide")
def dst(t,n):
    assert n in SCANS and t.isalnum()
    return rec.checked(ROOT/t/f"scan{n}")
def sources(n,g):
    assert n in D.W.PART[g]
    field,a=B.get(n,g,"time1",P.SRC,"K")
    path=D.artifact(n,"K",a,"triplet.json")
    name,(K,E,photos,hashes),meta=k.read_inputs(path)
    assert meta["aperture"]=="rectified" and all(p.shape==(1200,1600,3) for p in photos)
    assert hashes==meta["rgb"] and len(set(hashes))==3
    poses={v:(k,e) for v,k,e in P.cameras(n)}
    for i,v in enumerate(P.INDEX):
        assert np.allclose(poses[v][0],K[i],rtol=1.e-6,atol=1.e-6)
        assert np.allclose(poses[v][1],E[i],rtol=1.e-6,atol=1.e-6)
        poses[v]=(K[i],E[i])
    with np.load(D.artifact(n,"K",a,"median.npz"),allow_pickle=False) as f:
        cams=f["K"];stdE=f["E"]
        assert np.array_equal(stdE,E)
    code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,P.__file__,k.__file__,M.Rows.__file__,M.K.__file__,M.A.__file__)}
    req=dict(scan=n,gpu=g,source=P.SRC,inputs=meta,photo=list(P.INDEX),model=a["files"]["field.json"]["sha"],
        geometry=a["geometry"],cameras=list(P.Cal.ALL),near=list(P.Cal.SIDE),code=dict(P.code(),**code))
    return field,poses,photos,req,cams
def support(field,poses,photos,cams):
    # Cache needs an RGB input to audit the adjoint. The measured optical masses do not use target RGB.
    y=M.A.T(np.stack(photos))/255.
    K=np.stack([poses[v][0] for v in P.INDEX]);E=np.stack([poses[v][1] for v in P.INDEX])
    full=[(k.calibration(a,e,1200,1600),im) for a,e,im in zip(K.astype("f4"),E,y)]
    std=[(k.calibration(a,e,504,672),y.new_zeros(504,672,3)) for a,e in zip(cams,E)]
    v=field.geo;c=field.params[0].clamp(0.,1.).contiguous()
    G=(v["xyz"],v["quat"],v["scale"],c,v["axis"][:,1:].contiguous())
    obj=M.A.mix.make(G,v["reference"],v["axis"].T.contiguous(),c)
    S,cost=M.cache(dict(full=full,std=std),obj,M.Rows.load())
    p=M.centres(S,v["xyz"]);assert torch.equal(p,field.params[3])
    _,z=M.K.opt.source_mapping(S);assert z.shape==(1016064,3) and torch.isfinite(z).all()
    active=M.K.support(z)
    old=((field.params[2].long()&0xffffffff)>>24).byte()
    mismatch=int((active!=old).sum())
    print("F1_SUPPORT",mismatch,int((active>0).sum()),int((z.sum(1)==0).sum()),cost,flush=True)
    assert mismatch==0
    info=dict(support=R.digest(z),code=R.digest(old),different=mismatch,active=int((active>0).sum()),
          absent=int((z.sum(1)==0).sum()),bytes=int(cost),adj=float(S[3]))
    norm=z/z.sum(1,keepdim=True).clamp_min(1.e-12)
    assert float((norm.sum(1)-(z.sum(1)>0).float()).abs().max())<3.e-7
    return norm.contiguous(),info
def render(f,p,y=None):
    kk,e=p
    view=R.P.View("video",kk,e,1200,1600,"forward",-1)
    if y is None:y=f.run(Q.center(view))
    with M.strict():a=R.render(Q.uniform(f.geo,y),view)
    assert torch.isfinite(a["rgb"]).all() and torch.isfinite(a["alpha"]).all()
    return a
def clean(a):
    z=a["alpha"]==0
    c=(a["rgb"]/a["alpha"].clamp_min(1.e-12)[...,None]).clamp(0.,1.)
    assert not (a["rgb"][z]!=0).any() and (a["alpha"]>=0).all()
    return sh.numpy(c),sh.numpy(z)
def select(field,poses):
    ordered=[];selected=[]
    for label in PAIRS:
        part=[v for v in P.Cal.ALL if (v in P.Cal.SIDE)==(label=="near")]
        keys=[]
        for v in part:
            a=render(field,poses[v]);n=int((a["alpha"]==0).sum())
            keys.append(dict(part=label,camera=v,zero=n,alpha=R.digest(a["alpha"]),rgb=R.digest(a["rgb"])))
            del a
        keys.sort(key=lambda x:(x["zero"],x["camera"]))
        ordered.extend(keys);r=dict(keys[(len(keys)-1)//2]);selected.append(r)
        print("F1_SELECT",label,r["camera"],r["zero"],keys[0]["zero"],keys[-1]["zero"],flush=True)
    return ordered,selected
def center(e):return -e[:3,3]@e[:3,:3]
def interpolate(a,b,t):
    if t==0:return a
    if t==1:return b
    ka,ea=a;kb,eb=b;ca=center(ea);cb=center(eb)
    ra=Rotation.from_matrix(ea[:3,:3]);rb=Rotation.from_matrix(eb[:3,:3])
    r=(Rotation.from_rotvec(t*(rb*ra.inv()).as_rotvec())*ra).as_matrix()
    c=(1.-t)*ca+t*cb
    e=np.eye(4);e[:3,:3]=r;e[:3,3]=-r@c
    assert np.linalg.norm(center(e)-c)<1.e-9
    return (1.-t)*ka+t*kb,e
def pad(y):
    a=cv2.resize(y,(768,576),interpolation=cv2.INTER_AREA)
    return np.pad(a,((0,0),(128,128),(0,0)))
def latent(x,k):
    v=pad(x).reshape(72,8,128,8,3).mean(axis=(1,3),dtype="f8")
    u=cv2.blur(v,(9,9),borderType=cv2.BORDER_CONSTANT)
    assert u.shape==(72,128,3) and u.min()>-1.e-10 and u.sum(2).max()<1.00001
    a,c,b=u.transpose((2,0,1));p=1.-k/15.
    delta=(min(p,1.-p)*(a-b)/(a+c+b+.05)).astype("f4")
    assert np.isfinite(delta).all() and np.max(abs(delta))<=min(p,1.-p)+1.e-7
    return delta,v.astype("f4")
def guide(f,poses,photos,sup,r):
    cam=r["camera"];motion=[];deltas=[];frames=[];coverage=[];stats=[]
    for i in range(16):
        p=interpolate(poses[22],poses[cam],i/7.) if i<=7 else interpolate(poses[cam],poses[28],(i-7)/8.)
        a=render(f,p);b=render(f,p,sup)
        assert all(torch.equal(a[m],b[m]) for m in ["alpha","z","id"])
        x,z=clean(a)
        if i==7:
            assert R.digest(a["alpha"])==r["alpha"] and R.digest(a["rgb"])==r["rgb"] and z.sum()==r["zero"]
        fraction=b["rgb"].sum(2)
        assert (fraction-a["alpha"]).max()<2.e-5 and not (b["rgb"][a["alpha"]==0]!=0).any()
        d,num=latent(sh.numpy(b["rgb"]),i)
        values=np.abs(d[:,16:112])
        stats.append(dict(part=r["part"],frame=i+1,zero=int(z.sum()),mean=float(values.mean()),gt02=float((values>.02).mean()),
            q95=float(np.quantile(values,.95)),peak=float(values.max()),mass=float(fraction.mean()),alpha=float(a["alpha"].mean())))
        if i==0 or i==15:y=pad(photos[0 if i==0 else -1])
        else:y=np.rint(pad(x)*255.).clip(0,255).astype("u1")
        frames.append(y);motion.append(p);coverage.append(num);deltas.append(d)
        del a,b,fraction
    kk,e=map(np.stack,zip(*motion))
    for j,v in zip((0,7,15),(22,cam,28)):
        assert np.array_equal(kk[j],poses[v][0]) and np.array_equal(e[j],poses[v][1])
    data=dict(rgb=np.stack(frames),delta=np.stack(deltas),K=kk,E=e,mass=np.stack(coverage))
    assert data["rgb"].shape==(16,576,1024,3) and not data["delta"][[0,15]].any()
    assert data["rgb"].dtype==np.uint8 and not data["rgb"][:,:,:128].any() and not data["rgb"][:,:,896:].any()
    r.update(delta=stats[7]["mean"],ratio=stats[7]["gt02"],allow=int(stats[7]["gt02"]>=.01 and r["zero"]>=1920),
             guide=R.digest(data["rgb"]),evidence=R.digest(data["delta"]))
    return data,stats
@torch.no_grad()
def run(t,g):
    n,=[n for n in D.W.PART[g] if n in SCANS];folder=dst(t,n)
    field,poses,photos,req,cams=sources(n,g);req["tag"]=t
    if not (folder/"verified.json").exists():
        rec.put(folder/"request.json",req);sup,detail=support(field,poses,photos,cams)
        torch.cuda.empty_cache()
        ordered,selected=select(field,poses);curves=[]
        for row in selected:
            data,l=guide(field,poses,photos,sup,row);curves+=l
            with rec.produce(folder/(row["part"]+".npz")) as file:np.savez(file,**data)
            print("F1_TARGET",n,row["part"],row["camera"],row["zero"],row["ratio"],row["allow"],flush=True)
        rec.table(folder/"coverage.csv",ordered);rec.table(folder/"paths.csv",curves);rec.table(folder/"selection.csv",selected)
        files=[folder/z for z in ("request.json","coverage.csv","paths.csv","selection.csv","near.npz","wide.npz")]
        rec.seal(folder,req,files,stats=detail,selected=selected,allow=all(r["allow"] for r in selected))
    v=rec.verify(folder,req)
    print("F1_GUIDE",n,rec.sha(folder/"verified.json"),int(v["allow"]),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("gpu",choices=["0","1"])
    args=p.parse_args();assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==args.gpu
    R.setup();cv2.setNumThreads(1);run(args.tag,args.gpu)
