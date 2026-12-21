"""46S1. Plane/photo inference on three original RGBs and sealed K geometry. No reference depths or targets."""
import os,sys,time,argparse,gc
from pathlib import Path
import numpy as np,torch,cv2
import torch.nn.functional as F
from . import r46_fifteen as L,r43_record as rec
from .r32_motion import precise
from .r42_camera import resize
from .r41_triplet import read_inputs
from .r46_hull import table
BASE=rec.checked(rec.base(46)/"results/46S1-edges")
DEV=L.DEV
GP={"0":(24,40),"1":(37,106)}
MODES=("Plane","Front")
NAMES=("Dual","Tri","Off","Random")
PIN="46de0c862010c48b75a5e7023f17ac98e6025688d814fe0d71365bb0ec4c9e49"
SEED=460510
STEP=np.linspace(-3.,3.,13)
def root(n=None,group="pred"):
    assert group in ("pred","lock","score") and ((n is None)==(group=="lock"))
    if n is not None:assert n in DEV
    d=BASE/"first"/group
    return rec.checked(d if n is None else d/f"scan{n}")
def T(x):return torch.as_tensor(x,dtype=torch.float32,device="cuda")
def cpu(x):return x.detach().cpu().numpy()
def alg():
    return dict(K=PIN,seed=SEED,modes=list(MODES),names=list(NAMES),steps=STEP.tolist(),budget=[1,5,20,100],
        window=[-4,-2,0,2,4],support_mm=5,texture=.012,version=rec.sha(Path(__file__)))
def source(n):
    assert n in DEV and rec.sha(L.OUT/"sealed.json")==PIN
    f=L.OUT/f"fixed-{n}-c1";v=L.inspect(n)
    assert rec.read(L.OUT/"sealed.json")["trials"][str(n)]==v
    paths=f/"cold/products";meta=rec.read(f/"monitor.json")["receipts"]
    def get(name):return rec.match(paths/name,meta["cold/products/"+name])
    u=get("triplet.json");j=get("median.npz")
    name,(K,E,X,hs),q=read_inputs(u);assert name==f"scan{n}" and q["aperture"]=="rectified"
    assert len(X)==3 and all(x.shape==(1200,1600,3) for x in X)
    with np.load(j,allow_pickle=False) as a:
        z=a["z"];k=a["K"];e=a["E"]
    assert z.shape==(3,504,672) and np.isfinite(z).all()
    assert abs(resize(K,(1200,1600),(504,672))-k).max()<.0006
    np.testing.assert_allclose(e,E,atol=1e-6,rtol=0)
    req=dict(scan=n,monitor=v["monitor"],field=v["model"],triplet=rec.sha(u),z=rec.sha(j),photos=hs,**alg())
    return req,z,k,e,K,X
def sample(image,p):
    h,w=image.shape
    g=(p+.5)*p.new_tensor([2./w,2./h])-1.
    return F.grid_sample(image[None,None],g.reshape(1,-1,g.shape[-2],2),align_corners=False,padding_mode="zeros")[0,0].reshape(*p.shape[:-1])
def unit(x):
    d=x-x.mean(-1,keepdim=True)
    std=d.square().mean(-1,keepdim=True).sqrt()
    return d/std.clamp_min(1.e-6),std.squeeze(-1)
def cost(u,v):return (1.-(u*v).mean(-1)).clamp(0.,2.)
def fits(c,z):
    p=c.argmin(1)
    def get(x):return c.gather(1,x[:,None]).squeeze(1)
    mid=get(p);left=get((p-1).clamp_min(0));right=get((p+1).clamp_max(12))
    den=left+right-2.*mid
    good=(p>0)&(p<12)&(den>1.e-5)
    f=((left-right)*.5/den.clamp_min(1.e-6)).clamp(-.5,.5)
    return ((p.float()-6+f)*.5),p,good
def center(z,k,e,K,i):
    h,w=z.shape[-2:];q=z[i]
    y,x=torch.meshgrid(torch.arange(h,device=q.device),torch.arange(w,device=q.device),indexing="ij")
    xyz=torch.stack([x.float(),y.float(),torch.ones_like(q)],-1)
    mi=-F.max_pool2d(-q[None,None],3,1,1)[0,0];mx=F.max_pool2d(q[None,None],3,1,1)[0,0]
    ok=(x>=4)&(x<w-4)&(y>=4)&(y<h-4)&(mi>.01)&(mx-mi<=.006)
    inv=q.clamp_min(.01).reciprocal()
    dx=(torch.roll(inv,-1,1)-torch.roll(inv,1,1))*.5
    dy=(torch.roll(inv,-1,0)-torch.roll(inv,1,0))*.5
    rays=xyz@torch.linalg.inv(k[i]).T
    raw=(rays@K[i].T)[...,:2]
    world=(rays*q[...,None]-e[i,:3,3])@e[i,:3,:3]
    for j in range(3):
        if j==i:continue
        r=(world@e[j,:3,:3].T+e[j,:3,3])@k[j].T
        uv=r[...,:2]/r[...,2:].clamp_min(.001)
        gap=sample(z[j],uv)-r[...,2]
        ok&=(r[...,2]>.01)&(uv>=4).all(-1)&(uv<q.new_tensor([w-4,h-4])).all(-1)&(gap.abs()<=.005)
    ix=torch.where(ok.ravel())[0]
    pick=lambda v:v.reshape(-1,*v.shape[2:])[ix]
    factor=torch.stack([k[i,0,0]/K[i,0,0],k[i,1,1]/K[i,1,1]])
    slope=pick(torch.stack([dx,dy],-1))*factor
    return cpu(ix).astype("<i4"),pick(raw),pick(q),slope
def sweep(Y,K,E,i,uv,z,slope,mode):
    a=torch.arange(-4,5,2,device=z.device,dtype=z.dtype);off=torch.cartesian_prod(a,a)
    p=uv[:,None]+off
    src=torch.cat((p,torch.ones_like(p[...,:1])),-1)@torch.linalg.inv(K[i]).T
    ratio=(1.+z[:,None]*(slope@off.T)).clamp(.8,1.2).reciprocal()
    if mode=="Front":ratio=torch.ones_like(ratio)
    ray=src*ratio[...,None]
    left,s0=unit(sample(Y[i],p))
    ok=s0>=.012;costs=[];bc=[]
    for j in range(3):
        if i==j:continue
        rot=E[j,:3,:3]@E[i,:3,:3].T
        trans=E[j,:3,3]-rot@E[i,:3,3]
        r=ray@(K[j]@rot).T
        q=(z[:,None]+T(STEP)[None]*.001)[:,:,None,None]*r[:,None]+K[j]@trans
        pix=q[...,:2]/q[...,2:].clamp_min(.001)
        ok&=((q[...,2]>.01)&(pix>=1).all(-1)&(pix<pix.new_tensor([1598,1198])).all(-1)).flatten(1).all(1)
        tgt,std=unit(sample(Y[j],pix))
        ok&=std[:,6]>=.012
        bc.append(tgt);costs.append(cost(left[:,None],tgt))
    costs.append(cost(*bc))
    c=torch.stack(costs,2)
    d,idx,inner=fits(c[:,:,:2].mean(-1),z)
    hit=c[torch.arange(len(d),device=z.device),idx]
    gain=c[:,6]-hit
    # Apply one frozen proposal, including the parabolic sub-bin correction, in all selections.
    ok&=inner&(hit[:,:2].amax(1)<.5)&(idx!=6)&(d.abs()<=3.)
    assert torch.isfinite(c).all() and torch.isfinite(d).all()
    return torch.stack([ok.float(),d,gain[:,0],gain[:,1],gain[:,2],hit[:,0],hit[:,1],hit[:,2]],1)
def ranking(a,seed):
    dual=np.minimum(a[:,2],a[:,3]);off=a[:,4]
    rng=np.random.default_rng(seed);order=rng.permutation(len(a))
    def rank(v):
        if v is None:return order.astype("<i4")
        return order[np.argsort(-v[order],kind="stable")].astype("<i4")
    return dict(Dual=rank(dual),Tri=rank(np.minimum(dual,off)),Off=rank(off),Random=rank(None))
@torch.no_grad()
def pred(n,g):
    req,z,k,e,K,X=source(n);d=root(n);req.update(device=g)
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);files=[d/"request.json"];tic=time.monotonic();rows=[]
        Z,k,e,K=map(T,(z,k,e,K));Y=(T(np.stack(X))/255.)@T([.299,.587,.114])
        for i in range(3):
            ix,raw,q,slope=center(Z,k,e,K,i)
            assert len(ix)>100
            for mode in MODES:
                arr=[]
                for j in range(0,len(ix),8192):
                    s=slice(j,j+8192)
                    arr.append(cpu(sweep(Y,K,e,i,raw[s],q[s],slope[s],mode)))
                a=np.concatenate(arr);valid=a[:,0]>0
                ids=ix[valid];v=a[valid];assert len(ids)>100
                rank=ranking(v,SEED+100*n+i)
                name=f"{mode}-{i}.npz";f=rec.checked(d/name);assert not f.exists()
                np.savez_compressed(f,ids=ids,uv=cpu(raw)[valid],values=v,**rank)
                with np.load(f,allow_pickle=False) as b:
                    assert np.array_equal(b["ids"],ids) and np.array_equal(b["values"],v)
                    for key in NAMES:assert np.array_equal(np.sort(b[key]),np.arange(len(ids)))
                files.append(f)
                row=dict(scan=n,view=i,mode=mode,possible=len(ix),eligible=len(ids),shift_mm=float(abs(v[:,1]).mean()),
                     three=int((v[:,2:5].min(1)>0).sum()),both=int((v[:,2:4].min(1)>0).sum()))
                rows.append(row);print("S1_POOL",n,i,mode,len(ix),len(ids),row["three"],flush=True)
        rec.table(d/"pool.csv",rows);files.append(d/"pool.csv")
        rec.seal(d,req,files,elapsed=time.monotonic()-tic)
    rec.verify(d,req)
def lock():
    pins={}
    for g,ns in GP.items():
        for n in ns:
            req=source(n)[0];req.update(device=g);d=root(n)
            rec.verify(d,req);pins[str(n)]=rec.sha(d/"verified.json")
    p=root(None,"lock");a=dict(pins=pins,**alg())
    rec.put(p/"request.json",a);rec.seal(p,a,[p/"request.json"]);rec.verify(p,a)
    print("S1_LOCK",rec.sha(p/"verified.json"),flush=True)
def test():
    a=np.random.default_rng(0).normal(size=(205,8));r=ranking(a,87)
    assert tuple(r)==NAMES
    for k in NAMES:assert np.array_equal(np.sort(r[k]),np.arange(len(a)))
    u=torch.tensor(STEP);delta=torch.tensor([-1.2,.24,2.61])
    d,idx,v=fits((u[None]-delta[:,None])**2,delta)
    assert torch.allclose(d,delta.double(),atol=1.e-6) and v.all()
    im=torch.arange(49,dtype=torch.float32).reshape(7,7)
    assert abs(float(sample(im,torch.tensor([[[3.,2.]]])))-17)<1e-4
    for n in DEV:source(n)
    print("S1_UNIT",len(DEV),len(r),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("task",choices=("test","pred","lock"));a=p.parse_args()
    g=os.environ["CUDA_VISIBLE_DEVICES"];assert __debug__;cv2.setNumThreads(1);torch.set_num_threads(2)
    if a.task=="test":test()
    elif a.task=="lock":lock()
    else:
        assert g in GP;precise()
        for n in GP[g]:pred(n,g);gc.collect();torch.cuda.empty_cache()
