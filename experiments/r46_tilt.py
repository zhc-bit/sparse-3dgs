"""46S4. Screened and slope-constrained correction on existing three-view surfaces. No test labels."""
from pathlib import Path
import time,csv,os,sys,hashlib,tempfile
import numpy as np,torch,cv2
from . import r46_edgefix as S,r43_record as rec
from .r32_motion import precise
A=S.A
ROOT=rec.checked(rec.base(46)/"results/46S4-tilt/v1")
PIN="4c32379cfce7eaac0a02107e3d9286a76aebab46288103d626bee085191f3134"
ARMS=("Spread","Guard","Equal","Shuffle")
SEED=460481
def folder(n=None,stage="pred"):
    assert (n is None)==(stage=="lock") and stage in ("pred","lock","score")
    return rec.checked(ROOT/stage if n is None else ROOT/stage/f"scan{n}")
def config():
    return dict(pin=PIN,code=rec.sha(Path(__file__)),seeds=SEED,names=list(ARMS),budget=20,step=.75,steps=96,lam=.5,prior=.02,gamma=.22)
def data(n,g):
    t=S.folder(None,"lock");rec.match(t/"verified.json",PIN)
    a=rec.verify(t)["request"];assert a==dict(pins=a["pins"],**S.config())
    d=S.folder(n);rec.match(d/"verified.json",a["pins"][str(n)])
    source,z,k,e,records,f,v,path=S.source(n)
    parent=rec.verify(d,source)
    assert n in A.GP[g]
    req=dict(scan=n,old=source["original"],parent=a["pins"][str(n)],sparse=parent["meshes"]["Three"]["sha"],device=g,**config())
    target=np.zeros_like(z,dtype=float);shuffled=target.copy()
    for i in range(3):
        with np.load(f/f"step-{i}.npz",allow_pickle=False) as q:
            assert S.S.proof(n,i,records[i],q["step"],q["geom"])==v["hashes"][i]
            j,arms=S.S.design(n,i,20,records[i],q["step"],q["geom"])
        ix=records[i][0][j];raw=arms["Three"]
        target[i].ravel()[ix]=raw
        shuffled[i].ravel()[ix]=np.random.default_rng(SEED+100*n+i).permutation(raw)
        assert np.array_equal(np.sort(target[i].ravel()),np.sort(shuffled[i].ravel()))
    return req,z,k,e,target,shuffled
def region(n,z,k,e):
    Z,K,E=map(A.T,(z,k,e));m=torch.zeros_like(Z,dtype=torch.bool)
    with (A.root(n)/"pool.csv").open() as f:pool=list(csv.DictReader(f))
    for i in range(3):
        index=A.center(Z,K,E,K,i)[0]
        p,=[x for x in pool if x["mode"]=="Plane" and int(x["view"])==i]
        assert int(p["possible"])==len(index)
        m[i].ravel()[torch.as_tensor(index,dtype=torch.long,device="cuda")]=True
    return m
def nbr(x):
    return [torch.roll(x,1,-1),torch.roll(x,-1,-1),torch.roll(x,1,-2),torch.roll(x,-1,-2)]
def spread(rho,dx,m):
    active=dx!=0.
    assert not (active&~m).any()
    signal=-rho*rho*dx*.001/(1+rho*dx*.001)
    inv=m.double()/(active.double()+.02+2.)
    x=torch.zeros_like(signal)
    for _ in range(96):x=(signal+.5*sum(nbr(x)))*inv
    return x
def edges(rho,k):
    c=.22/torch.maximum(k[:,0,0],k[:,1,1])[:,None,None]
    return [c*torch.minimum(rho,y) for y in nbr(rho)]
def violation(x,m,cost):
    return max(float(((abs(x-y)-b)*((m|z).double())).max()) for y,z,b in zip(nbr(x),nbr(m),cost))
def envelope(x,m,cost):
    p=torch.where(m,torch.full_like(x,1.e4),torch.zeros_like(x))
    q=torch.cat([x,-x,p],0)
    w=[b.repeat(3,1,1) for b in cost]
    for j in range(384):
        old=q
        for y,c in zip(nbr(old),w):q=torch.minimum(q,y+c)
        if j%8==7 and torch.equal(old,q):break
    else:raise ValueError("Did not converge")
    lo,neg,dist=q.chunk(3)
    u=torch.maximum(-dist,torch.minimum(dist,(lo-neg)*.5))
    u=torch.where(m,u,torch.zeros_like(u))
    assert violation(u,m,cost)<1.e-10 and torch.isfinite(u).all()
    return u,j+1
def mm(rho,u):return -1000*u/(rho*(rho+u))
def change(rho,d):return -rho*rho*d*.001/(1+rho*d*.001)
def check(n,z,k,e,arrays):
    b,x,c=S.build_indices(z,k,e)
    same=S.M.merge(b);h=S.digest(same[1])
    out={}
    with tempfile.TemporaryDirectory(dir=folder(n)) as tmp:
        f=Path(tmp)/"test.ply"
        assert S.M.write_mesh(f,b)["sha"]==A.L.inspect(n)["mesh"]
        for key,u in arrays.items():
            blocks=[(S.M.points(c[i],z[i].astype(float)+u[i]*.001)[x[i]],b[i][1]) for i in range(3)]
            assert S.digest(S.M.merge(blocks)[1])==h
            header=S.M.write_mesh(f,blocks);out[key]=header["sha"]
        assert out["Sparse"]==rec.read(S.folder(n)/"verified.json")["meshes"]["Three"]["sha"]
    return out
@torch.no_grad()
def predict(n,g):
    tic=time.monotonic();d=folder(n);req,z,k,e,t,s=data(n,g)
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);files=[d/"request.json"]
    R=torch.as_tensor(z,device="cuda",dtype=torch.float64).clamp_min(.01).reciprocal()
    K=torch.as_tensor(k,device="cuda",dtype=torch.float64)
    m=region(n,z,k,e);b=edges(R,K)
    T=lambda x:torch.as_tensor(x,device="cuda",dtype=torch.float64)
    u=spread(R,T(t),m);a,iterA=envelope(u,m,b)
    w,iterB=envelope(spread(R,T(s),m),m,b)
    x=mm(R,u);y=mm(R,a)
    scalar=y.abs().sum((1,2),keepdim=True)/x.abs().sum((1,2),keepdim=True)
    equal=scalar*x
    assert torch.allclose(equal.abs().sum((1,2)),y.abs().sum((1,2)),rtol=1.e-11,atol=1.e-8)
    bank=dict(Spread=x,Guard=y,Equal=equal,Shuffle=mm(R,w));assert tuple(bank)==ARMS
    rows=[];arrays={}
    for arm,val in bank.items():
        assert torch.isfinite(val).all() and val[~m].abs().sum()==0 and float(val.abs().max())<5.
        v=A.cpu(val);arrays[arm]=v
        rows.append(dict(scan=n,arm=arm,region=int(m.sum()),initial=int((t!=0).sum()),moved=int((abs(v)>.001).sum()),
              l1=float(abs(v).sum()),max=float(abs(v).max()),slope_excess=violation(change(R,val),m,b)))
    path=d/"steps.npz";assert not path.exists()
    np.savez_compressed(path,**arrays,region=A.cpu(m))
    with np.load(path,allow_pickle=False) as q:
        for a in arrays:assert np.array_equal(q[a],arrays[a])
        assert np.array_equal(q["region"],A.cpu(m))
    files.append(path);f=d/"pool.csv";rec.table(f,rows);files.append(f)
    meshes=check(n,z,k,e,dict(Sparse=t,**arrays))
    rec.seal(d,req,files,meshes=meshes,iterations=[iterA,iterB],seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("S4_FROZEN",n,int(m.sum()),iterA,iterB,round(float(scalar.mean()),5),flush=True)
def lock():
    pins={}
    for g,ns in A.GP.items():
        for n in ns:
            v=rec.verify(folder(n),data(n,g)[0])
            assert set(v["meshes"])==set(ARMS)|{"Sparse"}
            pins[str(n)]=rec.sha(folder(n)/"verified.json")
    d=folder(None,"lock");q=dict(pins=pins,**config())
    rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("S4_LOCK",rec.sha(d/"verified.json"),flush=True)
def test():
    a=torch.ones((3,19,19),dtype=torch.float64)
    k=torch.eye(3,dtype=a.dtype).repeat(3,1,1)*1000;m=torch.zeros_like(a,dtype=torch.bool);m[:,4:15,4:15]=True
    d=torch.zeros_like(a);d[:,9,9]=2.;r=spread(a,d,m);edges0=edges(a,k);s,n=envelope(r,m,edges0)
    assert (r<=0).all() and (s<=0).all() and r[:,9,9].abs().min()>0 and not torch.count_nonzero(s[~m])
    assert torch.allclose(mm(a,change(a,d)),d,atol=1.e-9) and violation(s,m,edges0)<1.e-10
    assert torch.allclose(envelope(-r,m,edges0)[0],-s) and torch.count_nonzero(envelope(0*r,m,edges0)[0])==0
    print("S4_TEST",n,flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1);task=sys.argv[1]
    g=os.environ["CUDA_VISIBLE_DEVICES"]
    if task=="test":test()
    elif task=="lock":lock()
    else:
        assert task=="pred" and g in A.GP;precise()
        for n in A.GP[g]:predict(n,g)
