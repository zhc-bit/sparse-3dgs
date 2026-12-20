"""44F18 & 45D12. Restore parent only where opposing foreground brackets block a gained ray.
All previous geometry, colour, camera-dependent opaque layer and proposed actions stay fixed."""
from . import r44_spaceadd as A,r44_capread as Y
from .r44_spaceadd import X,D,rec,L,R,sh,B,DEV,np,rk,torch,gc,argparse,Path,ExitStack,patch
import hashlib
PARENT="3286d4edab4e189365b7c3b12d2ba56641dd7a5e04c56464446839845a011405"
TAG="f17aLocalLow"
KEYS=("Long",)
MODES=("Bracket","Shuffle")
STEPS=(2,4,8,16,32)
PATH=X.path
def agreement(v,p,y,mask,mode,n):
    h,w=v.height,v.width;assert mask.shape==(h,w)
    pix=torch.nonzero(mask.flatten(),as_tuple=False).flatten()
    if len(pix)==0:return pix
    held=y["z"].view(-1)[pix];assert (held>.01).all()
    sy=pix//w;sx=pix%w
    votes=pix.new_zeros(len(pix))
    previous=p["z"].contiguous()
    scale=sx.new_tensor(sorted(set(max(1,int(round(w*k/1600.))) for k in STEPS)))
    for dx,dy in ((0,1),(1,0),(1,1),(1,-1)):
        u=sx[:,None]+scale*dx;r=sy[:,None]+scale*dy
        x=sx[:,None]-scale*dx;b=sy[:,None]-scale*dy
        def ref(i,j):
            ok=(i>=0)&(j>=0)&(i<w)&(j<h)
            return previous[j.clamp(0,h-1),i.clamp(0,w-1)]*ok
        z1=ref(u,r);z2=ref(x,b)
        good=(torch.minimum(z1,z2)>.01)&(abs(z1-z2)<=.010)&(held[:,None]-torch.maximum(z1,z2)>.020)
        votes+=good.any(1).long()
    flag=votes>=2;count=int(flag.sum())
    if mode=="Shuffle" and count:
        seed=int(hashlib.sha256((str(n)+"."+str(v.key)+".4512").encode()).hexdigest()[:16],16)
        ix=np.sort(np.random.default_rng(seed).choice(len(pix),size=count,replace=False))
        removed=pix[torch.as_tensor(ix,dtype=torch.long,device=pix.device)]
    else:removed=pix[flag]
    assert len(removed)==count
    return removed
def forward(mode):
    def gate(v,ctx,a,cost=False):
        p,y,w,nz,credits=PATH(v,ctx,a,cost=cost)
        mask=(p["id"]<0)&(y["id"]>=0)
        assert int(mask.sum())==w["gained"]
        hidden=agreement(v,p,y,mask,mode,ctx.n)
        extra=len(ctx.X.obj["xyz"])+len(ctx.base["row"]);count=len(a["row"])
        if len(hidden):
            fixed={}
            for key in y:
                q=y[key].clone().contiguous()
                assert q.shape[:2]==mask.shape
                q.reshape(mask.numel(),-1)[hidden]=p[key].reshape(mask.numel(),-1)[hidden]
                fixed[key]=q
            y=fixed
            assert torch.equal(y["id"].flatten()[hidden],p["id"].flatten()[hidden])
        show=y["id"]>=extra
        assert not ((p["id"]>=0)&show).any()
        acts=torch.bincount(y["id"][show].long()-extra,minlength=count)
        assert acts.shape==(count,) and (sh.numpy(acts)<=nz).all()
        gained=int(((p["id"]<0)&(y["id"]>=0)).sum())
        assert gained==w["gained"]-len(hidden)
        c=X.H.test(p,y,v.role=="source");assert c["passed"]
        # Credit is recorded for the unchanged physical model before conditional compositing.
        w.update(c);w.update(gained=gained,new_median=int(acts.sum()),rejected=len(hidden),mode=mode)
        return p,y,w,sh.numpy(acts),credits
    return gate
def write(t,mode,ctx):
    n=ctx.n;k="Long";d=X.folder(t,n,k);start=R.now();torch.cuda.reset_peak_memory_stats()
    a,tx,cloud,record,v,src=Y.book(n,TAG,k,PARENT)
    base=X.folder(TAG,n,k);orig=rec.verify(base)
    assert ctx.X.req==src
    req=dict(cap=X.PIN,policy="Low",limit=v["allowed"],scan=n,tag=t,arm=k,root=X.NATIVE,source=src,
             proposal=orig["request"]["proposal"],old=PARENT,mode=mode,dist=list(STEPS),**X.signature())
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    replay,med,credit,points=X.inspect(ctx,a,tx,True)
    assert med.sum()==len(points["x"]) and all(z["passed"] for z in replay)
    assert sum(z["rejected"] for z in replay[:12])==0
    for i,(z,old) in enumerate(zip(replay,record)):
        assert z["deletion"]==old["deletion"] and z["gained"]+z["rejected"]==int(old["gained"])
        if not z["rejected"]:assert z["result"]==old["result"]
    def index(o):return o["view"].astype("i8")*2000000+o["pixel"]
    a0=index(cloud);a1=index(points);ids=np.argsort(a0);keep=ids[np.searchsorted(a0[ids],a1)]
    assert len(np.unique(a0))==len(a0) and len(np.unique(a1))==len(a1)
    for name in points:assert np.array_equal(points[name],cloud[name][keep])
    live=med.max(0)>0
    info=dict(v,active=int(live.sum()),tasks=len(np.unique(tx[live])),virtual=len(a1),
              max_alpha=max(x["alpha"] for x in replay),max_rgb=max(x["rgb"] for x in replay),
              rejected=sum(x["rejected"] for x in replay),pre_credit=int((credit.max(0)>0).sum()))
    rec.table(d/"reload.csv",replay);rec.table(d/"summary.csv",[info])
    rec.table(d/"rollback.csv",[dict(camera=x["idx"],original=record[x["idx"]]["result"],new=x["result"],
                       deletion=x["deletion"],rejected=x["rejected"]) for x in replay])
    rk.pack(d/"virtual.npz",**points);rk.pack(d/"credits.npz",medians=med,before=credit)
    rk.pack(d/"selection.npz",**rk.arr(base/"selection.npz"))
    rk.pack(d/"layer.npz",**B.payload(a))
    assert L.digest(rk.arr(d/"layer.npz"))==L.digest(rk.arr(base/"layer.npz"))
    assert L.digest(rk.arr(d/"virtual.npz"))==L.digest(points)
    files=[d/p for p in ("request.json","reload.csv","summary.csv","rollback.csv","selection.npz","layer.npz","virtual.npz","credits.npz")]
    rec.seal(d,req,files,summary=info,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print("D12_VIEW",mode,n,len(a0),len(a1),info["tasks"],info["rejected"],flush=True)
def run(t,mode):
    with ExitStack() as stack:
        stack.enter_context(patch.object(X,"KEYS",KEYS))
        A.mark(X,stack,(__file__,Y.__file__))
        for n in DEV:
            ctx=D.context(n,t);ctx.label="Low";ctx.base=D.load(n,"Low",D.book("fullcap1",X.PIN),ctx)
            write(t,mode,ctx);del ctx;gc.collect();torch.cuda.empty_cache()
        X.lock(t,"Long","Low")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["lock","judge"])
    p.add_argument("--method",choices=MODES,required=True);p.add_argument("--tag",default="f18a")
    p.add_argument("--out",default="f18read1");p.add_argument("--pin")
    a=p.parse_args();assert __debug__ and a.tag.isalnum();R.setup();R.renderer.check_id()
    t=a.tag+a.method+"Low"
    with patch.object(X,"path",forward(a.method)):
        if a.phase=="lock":run(t,a.method)
        else:A.judge(t,KEYS,[a.pin],a.out,a.method,{"Long":"Long"},(__file__,))
