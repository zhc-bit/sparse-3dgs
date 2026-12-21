"""46S6B. Calibrate with a synthetic source replay of the exact input field. No reference labels."""
from pathlib import Path
import time,csv,os,sys,hashlib,tempfile
import numpy as np,torch,cv2
from . import r46_edgefix as S,r43_record as rec
from .r32_motion import precise
A=S.A
ROOT=rec.checked(rec.base(46)/"results/46S6B-replay/v1")
PIN="4c32379cfce7eaac0a02107e3d9286a76aebab46288103d626bee085191f3134"
ARMS=("Cal","Static","Shuffle","Mean","Mass","Self","Expect")
SELECT="123f040be873804baf8895ba9ec47a5f5ae31cadc68ba1369ecf211f468b4aa6"
PREV="0cd82e7fc0f8943155e75f40c3bd3659fc509d83924c336380c066800cdc772b"
SEED=460693
def folder(n=None,stage="pred"):
    assert (n is None)==(stage=="lock") and stage in ("pred","lock","score")
    return rec.checked(ROOT/stage if n is None else ROOT/stage/f"scan{n}")
def config():
    return dict(pin=PIN,code=rec.sha(Path(__file__)),seeds=SEED,names=list(ARMS),budget=20,step=.75,parent6=PIN6,clip=2.25,script5=rec.sha(Path(K5.__file__)))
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
from . import r46_readorigin as R6,r46_bundle as K5,r46_edgeprobe as MP
from types import SimpleNamespace
PIN6="03adae90ef5eb9780d612f9a87f6c3e79f0597ad2846c5921897b5b86edc5ac3"
def self_sweep(Y,K,E,i,uv,z,slope,mode):
    a=torch.arange(-4,5,2,device=z.device,dtype=z.dtype);off=torch.cartesian_prod(a,a)
    p=uv[:,None]+off
    src=torch.cat((p,torch.ones_like(p[...,:1])),-1)@torch.linalg.inv(K[i]).T
    ratio=(1.+z[:,None]*(slope@off.T)).clamp(.8,1.2).reciprocal()
    if mode=="Front":ratio=torch.ones_like(ratio)
    ray=src*ratio[...,None]
    left,s0=A.unit(A.sample(Y[i],p))
    ok=s0>=.012;costs=[];bc=[]
    for j in range(3):
        if i==j:continue
        rot=E[j,:3,:3]@E[i,:3,:3].T
        trans=E[j,:3,3]-rot@E[i,:3,3]
        r=ray@(K[j]@rot).T
        q=(z[:,None]+A.T(A.STEP)[None]*.001)[:,:,None,None]*r[:,None]+K[j]@trans
        pix=q[...,:2]/q[...,2:].clamp_min(.001)
        ok&=((q[...,2]>.01)&(pix>=1).all(-1)&(pix<pix.new_tensor([1598,1198])).all(-1)).flatten(1).all(1)
        tgt,std=A.unit(A.sample(Y[j],pix))
        ok&=std[:,6]>=.012
        bc.append(tgt);costs.append(A.cost(left[:,None],tgt))
    costs.append(A.cost(*bc))
    c=torch.stack(costs,2)
    d,idx,inner=A.fits(c[:,:,:2].mean(-1),z)
    hit=c[torch.arange(len(d),device=z.device),idx]
    gain=c[:,6]-hit
    # Apply one frozen proposal, including the parabolic sub-bin correction, in all selections.
    ok&=inner&(hit[:,:2].amax(1)<.5)&(d.abs()<=3.)
    assert torch.isfinite(c).all() and torch.isfinite(d).all()
    return torch.stack([ok.float(),d,gain[:,0],gain[:,1],gain[:,2],hit[:,0],hit[:,1],hit[:,2]],1)

def calibrate(t,a):
    return np.clip(t-np.clip(a,-abs(t),abs(t)),-2.25,2.25)
def replay(n,g,z,k,e,t):
    root=R6.folder(None,"lock")
    book=rec.read(root/"verified.json",PIN6)["request"]
    assert book==dict(pins=book["pins"],**R6.config())
    p=R6.folder(n);rec.match(p/"verified.json",book["pins"][str(n)]);rec.verify(p)
    with np.load(p/"read.npz",allow_pickle=False) as f:expect=(f["Expect"].astype(float)-z.astype(float))*1000.
    req,oldz,kk,ee,K,X=A.source(n)
    assert np.array_equal(z,oldz) and np.array_equal(k,kk) and np.array_equal(e,ee)
    loc=A.L.OUT/f"fixed-{n}-c1/cold/products";model=K5.fetched(loc,req["field"])
    dc=SimpleNamespace(geo=model.geo,run=lambda c:model.params[0])
    grey=A.T([.299,.587,.114]);original=(A.T(np.stack(X))/255.)@grey
    photo=[];flat=[]
    for i in range(3):
        u=K5.rays(model,K[i],e[i],1200,1600);q=K5.rays(dc,K[i],e[i],1200,1600)
        assert all(torch.equal(u[name],q[name]) for name in ("z","alpha"))
        photo.append(u["rgb"]@grey);flat.append(q["rgb"]@grey)
    frames=[original,torch.stack(photo),torch.stack(flat)]
    Z,k,e,K=map(A.T,(z,k,e,K))
    bank={name:np.zeros_like(t) for name in ARMS};rows=[]
    for i in range(3):
        ix,uv,dz,slope=A.center(Z,k,e,K,i);chosen=np.flatnonzero(t[i].ravel()!=0)
        pos=np.searchsorted(ix,chosen);assert np.array_equal(ix[pos],chosen)
        out=[]
        for j,Y in enumerate(frames):
            op=A.sweep if j==0 else self_sweep
            records=[]
            for start in range(0,len(pos),8192):
                m=torch.as_tensor(pos[start:start+8192],device="cuda",dtype=torch.long)
                records.append(A.cpu(op(Y,K,e,i,uv[m],dz[m],slope[m],"Plane")))
            y=np.concatenate(records);assert np.isfinite(y).all()
            out.append((y[:,0]==1,.75*y[:,1].astype(float)))
        v=t[i].ravel()[chosen]
        peak=np.max(abs(out[0][1]-v))
        print("S6B_REPEAT",n,i,peak,int(out[0][0].sum()),len(chosen),flush=True)
        assert out[0][0].all() and peak<1.e-6
        a,b=[np.where(ok,d,0.) for ok,d in out[1:]]
        swap=np.random.default_rng(SEED+100*n+i).permutation(a)
        shift=calibrate(v,a);scale=np.abs(shift).sum()/abs(v).sum()
        prop=dict(Cal=shift,Static=calibrate(v,b),Shuffle=calibrate(v,swap),Mean=calibrate(v,a.mean()),
           Mass=v*scale,Self=a,Expect=expect[i].ravel()[chosen])
        assert np.all(shift*v>=0.) and np.all(abs(shift)<=2.*abs(v)+1.e-9)
        assert abs(abs(prop["Mass"]).sum()-abs(shift).sum())<1.e-6
        assert tuple(prop)==ARMS and np.array_equal(np.sort(swap),np.sort(a))
        for name,q in prop.items():bank[name][i].ravel()[chosen]=q
        for kind,(ok,d) in zip(("Real","Self","Static"),out):
            rows.append(dict(scan=n,view=i,kind=kind,count=len(v),eligible=int(ok.sum()),same=int((d[ok]*v[ok]>0).sum()),
                signed=float(d[ok].sum()),l1=float(abs(d[ok]).sum()),inner=float(d[ok]@v[ok]),n1=float(d[ok]@d[ok]),n2=float(v[ok]@v[ok]),
                peak=float(peak),scale=float(scale)))
    return bank,rows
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
    raw,trace=replay(n,g,z,k,e,t);bank={name:T(v) for name,v in raw.items()}
    meta=d/"self.csv";rec.table(meta,trace);files.append(meta)
    rows=[];arrays={}
    for arm,val in bank.items():
        assert torch.isfinite(val).all() and val[~m].abs().sum()==0 and float(val.abs().max())<2000.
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
    rec.seal(d,req,files,meshes=meshes,seconds=time.monotonic()-tic)
    rec.verify(d,req)
    print("S6B_FROZEN",n,int(m.sum()),len(trace),flush=True)
def lock():
    pins={}
    for g,ns in A.GP.items():
        for n in ns:
            v=rec.verify(folder(n),data(n,g)[0])
            assert set(v["meshes"])==set(ARMS)|{"Sparse"}
            pins[str(n)]=rec.sha(folder(n)/"verified.json")
    d=folder(None,"lock");q=dict(pins=pins,**config())
    rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("S6B_LOCK",rec.sha(d/"verified.json"),flush=True)
def test():
    x=np.array([-2.25,-1.,.5,2.25,0.])
    assert np.array_equal(calibrate(x,x),x*0.)
    assert np.array_equal(calibrate(x,-x),np.clip(2*x,-2.25,2.25))
    assert np.array_equal(calibrate(x,0.),x)
    print("S6B_TEST",flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1);task=sys.argv[1]
    g=os.environ["CUDA_VISIBLE_DEVICES"]
    if task=="test":test()
    elif task=="lock":lock()
    else:
        assert task=="pred" and g in A.GP;precise()
        for n in A.GP[g]:predict(n,g)
