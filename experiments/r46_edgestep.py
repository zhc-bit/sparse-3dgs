"""46S2 unsigned shrinkage from two neighboring remeasurements. No evaluation labels."""
from . import r46_edgeprobe as A,r43_record as rec
from .r32_motion import precise
import numpy as np,torch,sys,os,time,hashlib,cv2
from pathlib import Path
BASE=rec.checked(rec.base(46)/"results/46S2-step/v1")
PIN="9648c9eb0b7c672db57ac2967c7b56ea086d47bf0668f2e58d389ec4a4fcd81e"
METHODS=("Full","Quarter","Half","Three","Adaptive","Shuffle","Mass","Geometry","Back")
RATES=(5,20,100)
SEED=46220
def folder(n=None,kind="pred"):
    assert (n is None)==(kind=="lock") and kind in ("pred","lock","score")
    if n is None:return BASE/kind
    assert n in A.DEV
    return rec.checked(BASE/kind/f"scan{n}")
def static():
    return dict(read=PIN,version=rec.sha(Path(__file__)),names=list(METHODS),rates=list(RATES),seed=SEED,
            slope=[.25,4.],coverage=.5,central_mm=.5)
def inputs(n,g):
    a=A.root(None,"lock");rec.match(a/"verified.json",PIN)
    y=rec.verify(a)["request"]
    assert y==dict(pins=y["pins"],**A.alg())
    f=A.root(n);rec.match(f/"verified.json",y["pins"][str(n)])
    r,z,k,e,_,_=A.source(n);r.update(device=g);assert n in A.GP[g]
    rec.verify(f,r)
    data=[]
    for i in range(3):
        with np.load(f/f"Plane-{i}.npz",allow_pickle=False) as q:
            ids=q["ids"];u=q["uv"];v=q["values"];b=q["Dual"]
            assert np.array_equal(A.ranking(v,A.SEED+100*n+i)["Dual"],b)
            assert np.all(v[:,0]==1) and np.all(np.abs(v[:,1])>=.249) and len(v)==len(ids)
            data.append((ids,u,v[:,1],b))
    return dict(scene=n,device=g,parent=y["pins"][str(n)],**static()),z,k,e,data
def ratios(d,a,b,m):
    t=torch.median(torch.stack((d,a,b),1),dim=1).values
    w=.25+.5*(t/d).clamp(0.,1.)
    return torch.where(m,w,torch.full_like(d,.5))
def near(z,k,e,field,valid,i,j,ids):
    q=z[i];h,w=q.shape
    ray=torch.stack((ids%w,ids//w,torch.ones_like(ids)),1).float()@torch.linalg.inv(k[i]).T
    R=e[j,:3,:3]@e[i,:3,:3].T
    v=ray@R.T;u=e[j,:3,3]-e[i,:3,3]@R.T
    p=(q.ravel()[ids,None]+q.new_tensor([-.0005,0.,.0005])[None])[...,None]*v[:,None]+u
    t=p@k[j].T
    uv=t[:,:,:2]/t[:,:,2:].clamp_min(.01)
    zm=A.sample(z[j],uv)
    err=(p[:,:,2]-zm)*1000.
    J=err[:,2]-err[:,0];gap=err[:,1]
    ok=((p[:,:,2]>.01)&(zm>.01)&(uv>=1.).all(-1)&(uv<q.new_tensor([w-2,h-2])).all(-1)).all(1)
    support=A.sample(valid[j],uv[:,1:2])[:,0]
    disp=A.sample(field[j],uv[:,1:2])[:,0]/support.clamp_min(1.e-6)
    ok&=(support>.5)&(J>=.25)&(J<=4.)
    return (disp-gap)/J.clamp_min(.25),-gap/J.clamp_min(.25),ok
def propose(z,k,e,data):
    f=torch.zeros_like(z);m=torch.zeros_like(z)
    ix=[]
    for i,(ids,_,d,_) in enumerate(data):
        index=torch.as_tensor(ids,device=z.device,dtype=torch.long)
        f[i].view(-1)[index]=A.T(d);m[i].view(-1)[index]=1.
        ix.append(index)
    for i,index in enumerate(ix):
        (a,c,m1),(b,g,m2)=[near(z,k,e,f,m,i,j,index) for j in range(3) if j!=i]
        d=f[i].ravel()[index];good=m1&m2
        step=ratios(d,a,b,good);geo=ratios(d,c,g,good)
        assert torch.isfinite(step).all() and torch.isfinite(geo).all()
        yield i,A.cpu(step),A.cpu(geo),A.cpu(good)
def design(n,i,rate,data,step,geo):
    ids,uv,d,order=data;j=order[:len(order)*rate//100]
    delta=d[j].astype(float);a=step[j].astype(float)
    rng=np.random.default_rng(SEED+10000*n+1000*i+rate)
    shuffle=rng.permutation(a);scale=np.dot(abs(delta),a)/np.sum(abs(delta))
    r=dict(Full=delta,Quarter=.25*delta,Half=.5*delta,Three=.75*delta,Adaptive=a*delta,Shuffle=shuffle*delta,
           Mass=scale*delta,Geometry=geo[j].astype(float)*delta,Back=-a*delta)
    assert tuple(r)==METHODS and abs(np.sum(abs(r["Mass"]))-np.sum(abs(r["Adaptive"])))<1e-6
    assert np.array_equal(np.sort(a),np.sort(shuffle))
    return j,r
def proof(n,i,raw,step,geo):
    h=hashlib.sha256()
    for rate in RATES:
        j,arms=design(n,i,rate,raw,step,geo)
        h.update(j.astype("<i4").tobytes())
        for v in arms.values():h.update(np.round(v,8).astype("<f8").tobytes())
    return h.hexdigest()
@torch.no_grad()
def predict(n,g):
    req,z,k,e,data=inputs(n,g);p=folder(n);tic=time.monotonic()
    if not (p/"verified.json").exists():
        files=[p/"request.json"];rec.put(files[0],req);rows=[];hashes=[]
        for i,a,b,v in propose(A.T(z),A.T(k),A.T(e),data):
            f=p/f"step-{i}.npz";assert not f.exists()
            np.savez_compressed(f,step=a,geom=b,valid=v)
            sig=proof(n,i,data[i],a,b)
            with np.load(f,allow_pickle=False) as r:
                assert np.array_equal(r["valid"],v) and sig==proof(n,i,data[i],r["step"],r["geom"])
            hashes.append(sig);files.append(f)
            for rate in RATES:
                j,variants=design(n,i,rate,data[i],a,b)
                rows.append(dict(scan=n,camera=i,rate=rate,count=len(j),valid=int(v[j].sum()),
                      average=float(a[j].mean()),short=int((a[j]<.5).sum()),long=int((a[j]>.5).sum()),
                      mass=float(abs(variants["Adaptive"]).sum())))
        f=p/"pool.csv";rec.table(f,rows);files.append(f)
        rec.seal(p,req,files,hashes=hashes,seconds=time.monotonic()-tic)
    rec.verify(p,req)
    print("S2_READY",n,rec.sha(p/"verified.json"),flush=True)
def lock():
    pins={}
    for g,ns in A.GP.items():
        for n in ns:
            req=inputs(n,g)[0];p=folder(n);rec.verify(p,req)
            pins[str(n)]=rec.sha(p/"verified.json")
    d=folder(None,"lock");q=dict(pins=pins,**static());rec.put(d/"request.json",q)
    rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("S2_LOCK",rec.sha(d/"verified.json"),flush=True)
def test():
    u=torch.tensor([1.,1.,-1.,-1.,2.,1.])
    a=torch.tensor([.4,1.,-.2,1.,3.,1.])
    b=torch.tensor([.6,.5,-.3,2.,2.,1.])
    m=torch.tensor([True]*5+[False]);r=ratios(u,a,b,m)
    assert torch.allclose(r,torch.tensor([.55,.75,.40,.25,.75,.5]))
    # Keep the external surface 0.5 mm behind the baseline. It moves back a further 0.3 mm.
    z=torch.ones((3,20,20));z[1]+=0.0005
    k=torch.eye(3)[None].repeat(3,1,1);e=torch.eye(4)[None].repeat(3,1,1)
    s,g,m=near(z,k,e,torch.full_like(z,.3),torch.ones_like(z),0,1,torch.tensor([125,133,277]))
    assert m.all() and torch.max(torch.abs(s-.8))<.001 and torch.max(torch.abs(g-.5))<.001
    print("S2_TEST_OK",flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    task=sys.argv[1];g=os.environ["CUDA_VISIBLE_DEVICES"]
    if task=="test":test()
    elif task=="lock":lock()
    else:
        assert task=="pred" and g in A.GP;precise()
        for n in A.GP[g]:predict(n,g)
