"""46S7B. Cost evaluation on held-aside pixels not selected as depth proposals."""
from . import r46_readorigin as R,r43_record as rec
from pathlib import Path
from scipy.spatial import cKDTree
from itertools import product
import numpy as np,sys,cv2,torch,time,os,tempfile,gc
A=R.A;S=R.T.S
PIN="03adae90ef5eb9780d612f9a87f6c3e79f0597ad2846c5921897b5b86edc5ac3"
ROOT=rec.checked(rec.base(46)/"results/46S7B-witness/v2")
SEED=460731
STEP=3.
LIMIT=.6
RADIUS=STEP*LIMIT/(2.*np.sqrt(3.))
PARENT="bf722f1818789561e7b7eee495c6dd6ce79790ded3ff9bdbecf55deb21221e85"
from . import r46_jointspace as J
from .r32_motion import precise
ARMS=("Shared","Witness","Shuffle","Seed","All")
ALL=ARMS+tuple(k+"Eq" for k in ARMS[:3])
norm=lambda x:np.linalg.norm(x,axis=-1)
def folder(n=None,stage="pred"):
    assert stage in ("pred","lock","score") and ((n is None)==(stage=="lock"))
    return rec.checked(ROOT/stage if n is None else ROOT/stage/f"scan{n}")
def config():return dict(script=rec.sha(Path(__file__)),pin=PIN,spacing=STEP,bound=LIMIT,seed=SEED,names=list(ALL),prior=.5,previous_field=PARENT,odd=[-3,-1,1,3],clip=.1)
def source(n,g):
    d=R.folder(None,"lock");rec.match(d/"verified.json",PIN);h=rec.verify(d)["request"]
    assert h==dict(pins=h["pins"],**R.config())
    p=R.folder(n);rec.match(p/"verified.json",h["pins"][str(n)])
    req,z,k,e,m,t,_=R.sources(n,g);rec.verify(p,req)
    blocks,ids,cams=S.build_indices(z,k,e);x,f=S.M.merge(blocks)
    camera=np.repeat(np.arange(3),[len(idx) for idx in ids])
    ray=np.concatenate([S.M.points(c,np.ones_like(b))[j]+c["w2c"][:3,3].astype(float)@c["w2c"][:3,:3].astype(float) for c,b,j in zip(cams,z,ids)])
    cat=lambda a:np.concatenate([b.ravel()[j] for j,b in zip(ids,a)])
    region=cat(m);proposal=cat(t)
    assert np.array_equal(proposal[~region],np.zeros((~region).sum()))
    assert np.count_nonzero(proposal)==np.count_nonzero(t)
    origin=np.stack([-v[:3,3].astype(float)@v[:3,:3].astype(float) for v in e])
    assert np.max(abs(x-(origin[camera]+cat(z)[:,None]*ray)))<1.e-10
    info=dict(scan=n,gpu=g,parent=h["pins"][str(n)],mesh=req["mesh"],**config())
    return info,blocks,x*1000.,f,camera,region,proposal,ray
def lattice(x,active,seed):
    corners=np.array(list(product((0,1),repeat=3)),dtype=np.int64)
    keys=np.array([1,1<<20,1<<40],dtype=np.int64)
    z=x/STEP;g=np.floor(z).astype(np.int64);uv=z-g
    assert np.abs(g).max()<500000
    code=g@keys;delta=corners@keys
    nodes=np.unique(code[seed,None]+delta)
    nodes=np.append(nodes,np.iinfo(np.int64).max);size=len(nodes)
    idx=np.empty((len(x),8),dtype=np.int32);coef=np.empty((len(x),8))
    locked=np.zeros(size,bool);locked[-1]=True
    for j,corner in enumerate(corners):
        q=code+delta[j];p=np.searchsorted(nodes,q)
        p[nodes[p]!=q]=size-1;idx[:,j]=p
        w=np.prod(np.where(corner,uv,1.-uv),axis=1);coef[:,j]=w
        locked[p[(~active)&(w>0.)]]=True
    assert abs(coef.sum(1)-1.).max()<1.e-12 and (idx[seed]<size-1).all()
    return idx,coef,locked
def fit(idx,c,locked,seed,test,obs,views):
    size=len(locked);j=idx[seed].ravel();w=c[seed].ravel()
    den=.5*views+np.bincount(j,weights=w,minlength=size)
    v=np.column_stack([np.bincount(j,weights=(c[seed]*a[:,None]).ravel(),minlength=size) for a in obs[seed].T])/den[:,None]
    v[locked]=0.;v*=np.minimum(1.,RADIUS/np.maximum(norm(v),1.e-16))[:,None]
    assert norm(v).max()<=RADIUS+1.e-12
    select=idx[test];weights=c[test]
    a=np.zeros((len(select),3))
    for j in range(8):a+=v[select[:,j]]*weights[:,j,None]
    return a
def coefficients(idx,c,locked,seed,test,obs,views):
    size=len(locked);j=idx[seed].ravel();w=c[seed].ravel()
    den=.5*views+np.bincount(j,weights=w,minlength=size)
    v=np.column_stack([np.bincount(j,weights=(c[seed]*a[:,None]).ravel(),minlength=size) for a in obs[seed].T])/den[:,None]
    v[locked]=0.;v*=np.minimum(1.,RADIUS/np.maximum(norm(v),1.e-16))[:,None]
    assert norm(v).max()<=RADIUS+1.e-12
    return v
def interpolate(v,idx,c,test):
    select=idx[test];weights=c[test]
    a=np.zeros((len(select),3))
    for j in range(8):a+=v[select[:,j]]*weights[:,j,None]
    return a
def assess(Y,K,E,i,uv,z,slope,step):
    b=uv.new_tensor([-3.,-1.,1.,3.]);off=torch.cartesian_prod(b,b)
    p=uv[:,None]+off
    v=torch.cat([p,torch.ones_like(p[...,:1])],-1)@torch.linalg.inv(K[i]).T
    ratio=(1.+z[:,None]*(slope@off.T)).clamp(.8,1.2).reciprocal()
    plane=torch.cat([slope,(1./z-(slope*uv).sum(1))[:,None]],1)@K[i]
    ray=torch.cat([uv,torch.ones_like(uv[:,:1])],1)@torch.linalg.inv(K[i]).T
    denom=(plane*ray).sum(1)
    assert torch.allclose(denom,1./z,atol=1.e-4,rtol=1.e-4)
    delta=(plane*(step@E[i,:3,:3].T)).sum(1)/denom
    h=torch.stack([z,z+delta*.001],1)
    left,std=A.unit(A.sample(Y[i],p))
    ok=(std>=.012)&(abs(delta)<=3.)&(h.min(1).values>.01)
    scores=[]
    for j in range(3):
        if j==i:continue
        rot=E[j,:3,:3]@E[i,:3,:3].T
        trans=E[j,:3,3]-rot@E[i,:3,3]
        q=h[:,:,None,None]*((v*ratio[...,None])@(K[j]@rot).T)[:,None]+K[j]@trans
        pix=q[...,:2]/q[...,2:].clamp_min(.001)
        ok&=((q[...,2]>.01)&(pix>=1).all(-1)&(pix<pix.new_tensor([1598,1198])).all(-1)).flatten(1).all(1)
        tgt,sd=A.unit(A.sample(Y[j],pix))
        ok&=(sd>=.012).all(1)
        scores.append(A.cost(left[:,None],tgt))
    score=torch.stack(scores,2)
    ok&=(score[:,0].amax(1)<.5)
    gain=(score[:,0]-score[:,1]).mean(1).clamp(-.1,.1)
    assert torch.isfinite(gain).all()
    return A.cpu(torch.stack([ok.float(),gain,delta],1))
@torch.no_grad()
def infer(n,x,camera,m,t,ray):
    seed=t!=0;idx,c,locked=lattice(x,m,seed)
    v=coefficients(idx,c,locked,seed,m,ray*t[:,None],3)
    out={a:np.zeros_like(x) for a in ARMS}
    out["Shared"][m]=interpolate(v,idx,c,m)
    meta=rec.read(J.folder(None,"lock")/"verified.json",PARENT)["request"]
    path=J.folder(n);rec.match(path/"verified.json",meta["pins"][str(n)]);rec.verify(path)
    with np.load(path/"steps.npz",allow_pickle=False) as f:assert np.array_equal(f["Shared"],out["Shared"][m])
    q,z,k,e,K,X=A.source(n);blocks,ids,cams=S.build_indices(z,k,e)
    assert np.array_equal(S.M.merge(blocks)[0]*1000.,x)
    Y=(A.T(np.stack(X))/255.)@A.T([.299,.587,.114])
    Z,k,e,K=map(A.T,(z,k,e,K));voted=np.zeros((len(x),3));diagnostic=[]
    for i in range(3):
        loc=np.where((camera==i)&m)[0]
        ix,uv,zz,slope=A.center(Z,k,e,K,i)
        sub=ids[i][m[camera==i]];pos=np.searchsorted(ix,sub);assert np.array_equal(ix[pos],sub)
        for j in range(0,len(loc),8192):
            w=loc[j:j+8192];u=torch.as_tensor(pos[j:j+8192],device="cuda")
            voted[w]=assess(Y,K,e,i,uv[u],zz[u],slope[u],A.T(out["Shared"][w]))
        diagnostic.append(int(voted[loc,0].sum()))
    positive=norm(v)>0
    def decide(a):
        ix=np.where(a&(voted[:,0]>0.)&(norm(out["Shared"])>0))[0]
        score=np.bincount(idx[ix].reshape(-1),weights=(c[ix]*voted[ix,1,None]).reshape(-1),minlength=len(v))
        return positive&(score>0)
    choice=dict(Witness=decide(m&~seed),Seed=decide(seed),All=decide(m))
    a=choice["Witness"].copy();a[positive]=np.random.default_rng(SEED+n).permutation(a[positive])
    assert a.sum()==choice["Witness"].sum()
    choice["Shuffle"]=a
    for key,gate in choice.items():
        assert gate.any() and not gate[locked].any()
        out[key][m]=interpolate(v*gate[:,None],idx,c,m)
    diag=dict(nodes=len(v)-1,fixed=int(locked.sum()-1),eligible=int(m.sum()),seeds=int(seed.sum()),
        used=diagnostic,supported=int(positive.sum()),counts={k:int(a.sum()) for k,a in choice.items()})
    p=folder(n)/"voting.npz";assert not p.exists()
    np.savez_compressed(p,votes=voted[m].astype("f4"),**choice)
    return out,diag
def expand(d):
    mass=min(float(norm(d[k]).sum()) for k in ARMS[:3])
    assert mass>0 and tuple(d)==ARMS
    out=dict(d)
    for k in ARMS[:3]:
        v=d[k]
        w=mass/float(norm(v).sum());assert w<=1.
        out[k+"Eq"]=v*w;assert abs(norm(out[k+"Eq"]).sum()-mass)<1.e-6
    return out
def alter(blocks,u):
    start=0;result=[]
    for x,f in blocks:
        result.append((x+u[start:start+len(x)]*.001,f));start+=len(x)
    assert start==len(u)
    return result
def neighbors(x,camera):
    sel=[np.where(camera==i)[0] for i in range(3)];blocks=[]
    for j in (1,2):
        tree=cKDTree(x[sel[j]])
        for i in range(j):
            d,u=tree.query(x[sel[i]],distance_upper_bound=.500000000001,workers=2)
            ok=d<=.5;assert ok.sum()>0
            blocks.append((i,j,sel[i][ok],sel[j][u[ok]],d[ok]))
    return blocks
def predict(n,g):
    tic=time.monotonic();d=folder(n)
    q,blocks,x,f,camera,m,t,ray=source(n,g)
    if (d/"verified.json").exists():rec.verify(d,q);return
    rec.put(d/"request.json",q)
    raw,diag=infer(n,x,camera,m,t,ray);bank=expand(raw)
    path=d/"steps.npz";assert not path.exists()
    np.savez_compressed(path,**{k:v[m] for k,v in raw.items()})
    with np.load(path,allow_pickle=False) as z:
        for k in raw:assert np.array_equal(raw[k][m],z[k])
    pairs=neighbors(x,camera)
    files=[d/"request.json",path,d/"voting.npz"];meshes={};rows=[];stats=[]
    with tempfile.TemporaryDirectory(dir=d) as td:
        dest=Path(td)/"s.ply"
        assert S.M.write_mesh(dest,blocks)["sha"]==q["mesh"]
        for key,u in bank.items():
            assert np.isfinite(u).all() and not u[~m].any() and norm(u).max()<=RADIUS+1.e-12
            alt=alter(blocks,u);y,h=S.M.merge(alt);y*=1000.
            assert np.array_equal(h,f) and np.array_equal(y[~m],x[~m])
            peaks=0.
            for i,j,a,b,dd in pairs:
                move=norm(u[a]-u[b]);gap=norm(y[a]-y[b]);peaks=max(peaks,float((move-LIMIT*dd).max()))
                if not key.startswith("Local"):
                    assert np.all(move<=LIMIT*dd+1.e-8) and np.all(abs(gap-dd)<=LIMIT*dd+1.e-8)
                rows.append(dict(scan=n,arm=key,i=i,j=j,pairs=len(dd),base=dd.sum(),new=gap.sum(),motion=move.sum(),
                        gap_l1=abs(gap-dd).sum(),closer=int((gap<.2).sum()-(dd<.2).sum()),excess=float((move-LIMIT*dd).max())))
            shape=S.assess(x*.001,y*.001,f,norm(u)>0)
            meshes[key]=S.M.write_mesh(dest,alt)["sha"]
            stats.append(dict(scan=n,arm=key,mass=norm(u).sum(),peak=norm(u).max(),excess=peaks,**shape))
        print("S7B_FROZEN",n,diag["nodes"],diag["fixed"],round(stats[0]["mass"],5),flush=True)
    for k,a in [("pairs",rows),("shapes",stats)]:
        p=d/(k+".csv");rec.table(p,a);files.append(p)
    rec.seal(d,q,files,meshes=meshes,diag=diag,seconds=time.monotonic()-tic);rec.verify(d,q)
def lock():
    pins={}
    for g,ns in A.GP.items():
        for n in ns:
            v=rec.verify(folder(n),source(n,g)[0]);assert set(v["meshes"])==set(ALL)
            pins[str(n)]=rec.sha(folder(n)/"verified.json")
    q=dict(pins=pins,**config());d=folder(None,"lock")
    rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("S7B_LOCK",rec.sha(d/"verified.json"),flush=True)
def test():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(3000,3))*3.;a=np.ones(len(x),bool);a[:15]=False;s=a.copy();s[1000:]=False
    ix,c,fixed=lattice(x,a,s);u=fit(ix,c,fixed,s,np.ones_like(s),rng.normal(size=x.shape),3)
    assert not u[~a].any() and u.any()
    for i in range(1,100):assert (norm(u-np.roll(u,i,0))<=LIMIT*norm(x-np.roll(x,i,0))+1.e-12).all()
    print("S7B_TEST",flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1);g=os.environ["CUDA_VISIBLE_DEVICES"]
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="test":test()
    else:
        assert g in A.GP and sys.argv[1]=="pred"
        precise()
        for n in A.GP[g]:predict(n,g);gc.collect()
