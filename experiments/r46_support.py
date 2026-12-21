"""46S5B. Align correction diffusion with precomputed multi-view support. No held-out data."""
from pathlib import Path
import time,csv,os,sys,hashlib,tempfile
import numpy as np,torch,cv2
from . import r46_edgefix as S,r43_record as rec
from .r32_motion import precise
A=S.A
ROOT=rec.checked(rec.base(46)/"results/46S5B-support/v1")
PIN="4c32379cfce7eaac0a02107e3d9286a76aebab46288103d626bee085191f3134"
ARMS=("Joint","Photo","Near","Shuffle","Mass","Mean")
SELECT="123f040be873804baf8895ba9ec47a5f5ae31cadc68ba1369ecf211f468b4aa6"
PREV="0cd82e7fc0f8943155e75f40c3bd3659fc509d83924c336380c066800cdc772b"
SEED=460582
def folder(n=None,stage="pred"):
    assert (n is None)==(stage=="lock") and stage in ("pred","lock","score")
    return rec.checked(ROOT/stage if n is None else ROOT/stage/f"scan{n}")
def config():
    return dict(pin=PIN,code=rec.sha(Path(__file__)),seeds=SEED,names=list(ARMS),budget=20,step=.75,steps=96,lam=.5,prior=.02,gamma=.22,select=SELECT,prior_lock=PREV,extra=[0.,.1,.5])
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
def spread(rho,dx,m,penalty=0.):
    active=dx!=0.
    assert not (active&~m).any()
    signal=-rho*rho*dx*.001/(1+rho*dx*.001)
    inv=m.double()/(active.double()+.02+2.+penalty)
    x=torch.zeros_like(signal)
    for _ in range(96):x=(signal+.5*sum(nbr(x)))*inv
    return x
def edges(rho,k):
    c=.22/torch.maximum(k[:,0,0],k[:,1,1])[:,None,None]
    return [c*torch.minimum(rho,y) for y in nbr(rho)]
def violation(x,m,cost):
    return max(float(((abs(x-y)-b)*((m|z).double())).max()) for y,z,b in zip(nbr(x),nbr(m),cost))
def penalties(loc,near,t,n):
    seed=loc==0;active=(loc<4)&~seed
    assert loc.shape==near.shape==t.shape and np.array_equal(seed,t!=0)
    weak=active&(loc>1);far=active&~near
    joint=np.where(weak&far,.5,np.where(weak|far,.1,0.))
    swap=joint.copy();mean=t.copy()
    for i in range(3):
        a=active[i];b=seed[i]
        swap[i][a]=np.random.default_rng(SEED+n*100+i).permutation(joint[i][a])
        assert np.array_equal(np.sort(swap[i][a]),np.sort(joint[i][a]))
        assert b.any()
        mean[i][b]=t[i][b].mean()
        assert abs(t[i].sum()-mean[i].sum())<1.e-7
    vals=dict(Joint=joint,Photo=.5*weak,Near=.5*far,Shuffle=swap)
    for x in vals.values():assert np.all(x[~active]==0.)
    return vals,mean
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
    sel=rec.base(46)/"results/46S4D-where/v1"
    decl=rec.read(sel/"selection.json",SELECT);assert decl["source"]==PREV
    with np.load(rec.match(sel/f"mask{n}.npz",decl["masks"][str(n)]),allow_pickle=False) as f:
        source=f["location"];near=f["near"].astype(bool)
    assert np.array_equal(source!=4,A.cpu(m))
    masks,means=penalties(source,near,t,n)
    base=mm(R,spread(R,T(t),m))
    prev=rec.base(46)/"results/46S4-tilt/v1"
    lock=rec.read(prev/"lock/verified.json",PREV)["request"]
    old=prev/f"pred/scan{n}"
    rec.match(old/"verified.json",lock["pins"][str(n)]);rec.verify(old)
    with np.load(old/"steps.npz",allow_pickle=False) as f:
        assert np.array_equal(f["region"],A.cpu(m)) and np.array_equal(f["Spread"],A.cpu(base))
    bank={key:mm(R,spread(R,T(t),m,T(value))) for key,value in masks.items()}
    target=bank["Joint"].abs().sum((1,2),keepdim=True)
    scalar=target/base.abs().sum((1,2),keepdim=True)
    bank["Mass"]=base*scalar
    assert torch.allclose(bank["Mass"].abs().sum((1,2),keepdim=True),target,rtol=1.e-11,atol=1.e-8)
    bank["Mean"]=mm(R,spread(R,T(means),m,T(masks["Joint"])))
    assert tuple(bank)==ARMS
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
    rec.seal(d,req,files,meshes=meshes,iterations=96,mass_ratio=A.cpu(scalar).ravel().tolist(),seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("S5B_FROZEN",n,int(m.sum()),round(float(scalar.mean()),5),flush=True)
def lock():
    pins={}
    for g,ns in A.GP.items():
        for n in ns:
            v=rec.verify(folder(n),data(n,g)[0])
            assert set(v["meshes"])==set(ARMS)|{"Sparse"}
            pins[str(n)]=rec.sha(folder(n)/"verified.json")
    d=folder(None,"lock");q=dict(pins=pins,**config())
    rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("S5B_LOCK",rec.sha(d/"verified.json"),flush=True)
def test():
    a=torch.ones((3,19,19),dtype=torch.float64)
    k=torch.eye(3,dtype=a.dtype).repeat(3,1,1)*1000;m=torch.zeros_like(a,dtype=torch.bool);m[:,4:15,4:15]=True
    d=torch.zeros_like(a);d[:,9,9]=2.;d[:,9,10]=1.
    source=np.where(m,3,4);source[d!=0]=0;source[:,7,8]=1;source[:,7,7]=1
    near=np.zeros_like(source,dtype=bool);near[:,7,8:10]=True
    masks,mean=penalties(source,near,d.numpy(),1);h=masks["Joint"]
    assert h[0,7,7]==.1 and h[0,7,8]==0. and h[0,7,9]==.1 and h[0,7,10]==.5 and h[0,9,10]==0.
    assert np.all(mean[:,9,9:11]==1.5)
    r=spread(a,d,m);s=spread(a,d,m,torch.from_numpy(h))
    assert (r<=0).all() and (s<=0).all() and r[:,9,9].abs().min()>0 and not torch.count_nonzero(s[~m])
    assert torch.allclose(mm(a,change(a,d)),d,atol=1.e-9) and torch.all(s>=r) and s.abs().sum()<r.abs().sum()
    assert torch.equal(spread(a,d,m,0.*a),r) and torch.count_nonzero(spread(a,d*0.,m,torch.from_numpy(h)))==0
    print("S5B_TEST",flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1);task=sys.argv[1]
    g=os.environ["CUDA_VISIBLE_DEVICES"]
    if task=="test":test()
    elif task=="lock":lock()
    else:
        assert task=="pred" and g in A.GP;precise()
        for n in A.GP[g]:predict(n,g)
