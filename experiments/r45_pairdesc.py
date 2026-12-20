"""45B5. Measure independent pair matches in the pre-existing videos. No command-conditioned search."""
from . import r45_trim as T
from .r45_trim import B,V,np,cv2,Path,time,torch,gc,csv,sha,json,argparse
import os,sys,hashlib
from torch.nn import functional as F
ROOT=Path("/UNICOMFS/sysu_xdliang_5/VRLab")
E=ROOT/"sparse-e1-20261208"
LIB=E/"external/mast3r"
WEIGHT=E/"models/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
DIGEST="e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2"
def external(p):
    path=p.resolve();assert ROOT in path.parents
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(4194304),b""):h.update(buf)
    return h.hexdigest()
def model():
    assert ROOT in LIB.resolve().parents and external(WEIGHT)==DIGEST
    sys.path.insert(0,str(LIB))
    from mast3r.model import AsymmetricMASt3R
    import mast3r.model,dust3r.model
    for item in (mast3r.model,dust3r.model):
        assert ROOT in Path(item.__file__).resolve().parents
    net=AsymmetricMASt3R.from_pretrained(str(WEIGHT)).eval().requires_grad_(False).cuda()
    proof={s.__name__:external(Path(s.__file__)) for s in (mast3r.model,dust3r.model)}
    return net,proof
def rgbhash(a):return hashlib.sha256(a.tobytes()).hexdigest()
def closest(a,b):return torch.cat([(v@b.T).argmax(1) for v in a.split(48)])
def gray(a):return V.mono(a)
def refine(ref,img,x,y,valid):
    ids=np.flatnonzero(valid)
    yes=np.zeros(len(x),bool);q=y.copy();score=np.full(len(x),-1.,"f4")
    if not len(ids):return q,yes,score
    def step(a,b,p,initial):
        v,s,_=cv2.calcOpticalFlowPyrLK(a,b,p.astype("f4").reshape(-1,1,2),initial.astype("f4").reshape(-1,1,2),
            winSize=(21,21),maxLevel=1,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01),minEigThreshold=.0001)
        return v.reshape(-1,2),s.ravel().astype(bool)
    a,b=gray(ref),gray(img)
    uv=x[ids];p,m=step(a,b,uv,y[ids]);back,k=step(b,a,p,uv)
    keep=m&k&np.isfinite(p).all(1)&(np.linalg.norm(back-uv,axis=1)<=1.5)
    keep&=(p[:,0]>=5)&(p[:,0]<763)&(p[:,1]>=5)&(p[:,1]<571)
    chosen=ids[keep]
    if len(chosen):
        q[chosen]=p[keep]
        sim=(V.normpatch(a,uv[keep])*V.normpatch(b,p[keep])).sum(1)
        score[chosen]=sim;yes[chosen]=sim>=.55
    return q,yes,score
@torch.no_grad()
def pair(net,raw,second,anchors):
    assert raw.shape==second.shape==(576,1024,3)
    ref=np.ascontiguousarray(raw[:,128:896]);img=np.ascontiguousarray(second[:,128:896])
    x=anchors.astype("f8")-[128.,0.]
    pics=torch.as_tensor(np.stack((ref,img)),device="cuda",dtype=torch.float32).permute(0,3,1,2)
    batch=F.interpolate(pics,size=(384,512),mode="bicubic",align_corners=False,antialias=True).clamp(0.,255.)/127.5-1.
    views=[dict(img=batch[i:i+1].contiguous(),true_shape=torch.tensor([[384,512]],dtype=torch.int32),idx=[i],instance=[str(i)]) for i in (0,1)]
    pred=net(*views)
    a,b=[v["desc"][0].float().contiguous().flatten(0,1) for v in pred]
    assert a.shape==b.shape and len(a)==384*512 and torch.isfinite(a).all() and torch.isfinite(b).all()
    uv=(x+.5)/1.5-.5
    px=torch.as_tensor(np.rint(uv).astype("i8"),device="cuda");assert (px>=0).all() and px[:,0].max()<512 and px[:,1].max()<384
    m=closest(a[px[:,1]*512+px[:,0]],b);k=closest(b[m],a)
    coord=lambda z:np.column_stack([z%512,z//512]).astype("f8")
    gap=np.linalg.norm(coord(k.cpu().numpy())-uv,axis=1)
    goal=m.cpu().numpy();z=(coord(goal)+.5)*1.5-.5
    _,index,count=np.unique(goal,return_inverse=True,return_counts=True)
    good=(gap<=1.5)&(count[index.reshape(-1)]==1)&(z[:,0]>=5)&(z[:,0]<763)&(z[:,1]>=5)&(z[:,1]<571)
    p,keep,score=refine(ref,img,x,z,good)
    assert (keep<=good).all()
    return dict(uv=z+[128.,0.],keep=good,gap=gap,refined=p+[128.,0.],mask=keep,ncc=score)
def cases(n,arm,a,chart):
    for name in ("Geometry","Reference","Replayed"):
        frames,h,_,_=V.raw(n,arm,a,name,0,chart)
        yield name,0,frames,h
    for seed in B.SEEDS:
        v,pin,_,_=V.generated("viewcrafter",n,arm,seed,a)
        yield "Native",seed,v,pin
        if arm in B.ARMS[:2]:
            orig,x,h,_=T.pair(n,arm,seed,a,None,"extend1")
            assert np.array_equal(orig,v)
            yield "Extend",seed,x[:16],h
def run(n,tag):
    assert tag.isalnum() and n in B.SCANS
    st=time.monotonic();cv2.setNumThreads(1);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats();net,proof=model();T.base(n)
    d=B.ROOT/"motion"/tag/f"scan{n}";assert d==d.resolve()
    d.mkdir(exist_ok=False,parents=True);q=dict(tag=tag,scan=n,sha=DIGEST,lib=proof,anchors=B.LOCK,
        generator=T.SAMPLER,flow=T.LOCK[str(n)],code={Path(k).name:sha(Path(k).resolve()) for k in (__file__,B.__file__,T.__file__,V.__file__)})
    B.write(d/"request.json",q);files=[d/"request.json"];rows=[];bank=V.chart(n)
    for arm in B.ARMS:
        a=V.get(n,arm);cache={};g=a["src"][0];uv=a["anchorUV"]
        for name,seed,frames,h in cases(n,arm,a,bank):
            start=time.monotonic();items=[];computations=0
            for image in frames:
                sign=rgbhash(image)
                if sign not in cache:
                    cache[sign]=pair(net,g,image,uv);computations+=1
                items.append(cache[sign])
            assert len(items)==16
            data={k:np.stack([z[k] for z in items]) for k in items[0]}
            assert all(np.isfinite(x).all() for x in data.values())
            p=d/f"{name}-{arm}-{seed}.npz"
            with p.open("xb") as z:np.savez_compressed(z,**data)
            files.append(p);rows.append(dict(arm=arm,name=name,seed=seed,sign=h,video=rgbhash(frames),
                  source=rgbhash(g),anchors=rgbhash(uv),n=len(uv),keep=int(data["keep"].sum()),refined=int(data["mask"].sum()),
                  calculations=computations,seconds=time.monotonic()-start))
            print("PAIR_DESCRIPTORS",n,arm,name,seed,rows[-1]["keep"],rows[-1]["refined"],flush=True)
        gc.collect();torch.cuda.empty_cache()
    assert len(rows)==24
    V.table(d/"index.csv",rows);files.append(d/"index.csv")
    B.write(d/"verified.json",dict(request=q,files={f.name:sha(f) for f in files},
                 elapsed=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print("MATCH_SET",n,sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--scan",type=int,choices=B.SCANS,required=True)
    p.add_argument("--tag",default="mast1");a=p.parse_args();assert __debug__;run(a.scan,a.tag)
