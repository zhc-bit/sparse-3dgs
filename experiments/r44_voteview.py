"""45D14 / 44F20. Same installed layer as D11. Gate its opacity before rasterization, blind to validation photos."""
from . import r44_taskvote as P
from . import r44_spaceadd as A,r44_capread as Y
from .r44_spaceadd import X,D,rec,L,R,sh,B,DEV,np,rk,torch,gc,argparse,Path,ExitStack,patch
import hashlib
PARENT="3286d4edab4e189365b7c3b12d2ba56641dd7a5e04c56464446839845a011405"
TAG="f17aLocalLow"
KEYS=("Long",)
MODES=P.MODES
PATH=X.path
DECIDE=X.H.decision
def authority(ctx,a):
    if hasattr(ctx,"voting") and ctx.voting[0] is a:return ctx.voting[1:]
    info,pin=P.get(ctx.n)
    x=sh.numpy(a["layer"][0])
    assert np.array_equal(info["id"],sh.numpy(a["row"])) and np.array_equal(info["x"],x)
    assert np.array_equal(info["ix"],sh.numpy(a["ix"]))
    ctx.voting=(a,info,pin);return info,pin
def restrict(ctx,a,v,u,mode):
    info,pin=authority(ctx,a);active=sh.numpy(u>0)
    j=info["donor"];chosen=active&info[mode]
    meta=dict(cap_active=int(active.sum()),cap_keep=int(chosen.sum()),cam46=int((chosen&(j==0)).sum()),
              cam42=int((chosen&(j==1)).sum()),law=L.digest(dict(selected=info[mode])),selected=L.digest(dict(selected=chosen)))
    return u*torch.as_tensor(chosen,device=u.device),meta
def forward(mode):
    def gate(v,ctx,a,cost=False):
        def bounded(cam,ref,G,layer,u,dev,view,source):
            assert view is v and layer is a["layer"] and not source
            upper=DECIDE(cam,ref,G,layer,u,dev,view,source)
            new,info=restrict(ctx,a,v,upper,mode)
            assert (new<=upper).all() and info["cap_keep"]==int((new>0).sum())
            counter.append(info)
            return new
        counter=[]
        with patch.object(X.H,"decision",bounded):
            p,y,w,nz,credits=PATH(v,ctx,a,cost=cost)
        assert len(counter)<=1 and w["passed"]
        info=counter[0] if counter else dict(cap_active=0,cap_keep=0,cam46=0,cam42=0,law="zero",selected="zero")
        w.update(**info,mode=mode)
        assert w["active"]<=info["cap_keep"]
        if not cost and v.role!="source":
            print("RAY_VOTE",ctx.n,v.key,mode,info["cap_active"],info["cap_keep"],info["cam46"],info["law"],flush=True)
        return p,y,w,nz,credits
    return gate
def write(t,mode,ctx):
    n=ctx.n;k="Long";d=X.folder(t,n,k);start=R.now();torch.cuda.reset_peak_memory_stats()
    a,tx,cloud,record,v,src=Y.book(n,TAG,k,PARENT)
    base=X.folder(TAG,n,k);orig=rec.verify(base)
    vote,pin=authority(ctx,a);x=vote["x"];assert np.array_equal(tx,vote["task"])
    assert ctx.X.req==src and len(tx)==len(x)
    req=dict(cap=X.PIN,policy="Low",limit=v["allowed"],scan=n,tag=t,arm=k,root=X.NATIVE,source=src,
             proposal=orig["request"]["proposal"],old=PARENT,mode=mode,grid=17,seed=4514,
             votes=pin,mask=L.digest(dict(selected=vote[mode])),**X.signature())
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    replay,med,credit,points=X.inspect(ctx,a,tx,True)
    assert med.sum()==len(points["x"]) and all(z["passed"] for z in replay)
    assert sum(z["cap_active"]+z["gained"] for z in replay[:12])==0
    for i,(z,old) in enumerate(zip(replay,record)):
        assert z["deletion"]==old["deletion"]
        if z["cap_active"]==z["cap_keep"]:assert z["result"]==old["result"]
    assert not ((med.max(0)>0)&~(credit.max(0)>0)).any()
    live=med.max(0)>0
    info=dict(v,active=int(live.sum()),tasks=len(np.unique(tx[live])),virtual=len(points["x"]),
              max_alpha=max(x["alpha"] for x in replay),max_rgb=max(x["rgb"] for x in replay),
              retry=sum(z["retries"] for z in replay),source_bad=sum(z["id_or_z"] for z in replay[:12]),
              id_or_z=sum(z["id_or_z"] for z in replay),support=int((credit.max(0)>0).sum()),
              before=sum(z["cap_active"] for z in replay[12:84]),kept=sum(z["cap_keep"] for z in replay[12:84]),
              kept_static=int(vote[mode].sum()))
    rec.table(d/"reload.csv",replay);rec.table(d/"summary.csv",[info])
    rec.table(d/"rollback.csv",[dict(camera=z["idx"],original=record[z["idx"]]["result"],new=z["result"],
                       deletion=z["deletion"],kept=z["cap_keep"]) for z in replay])
    rk.pack(d/"virtual.npz",**points);rk.pack(d/"credits.npz",medians=med,positive=credit)
    rk.pack(d/"selection.npz",**rk.arr(base/"selection.npz"))
    rk.pack(d/"layer.npz",**B.payload(a))
    assert L.digest(rk.arr(d/"layer.npz"))==L.digest(rk.arr(base/"layer.npz"))
    assert L.digest(rk.arr(d/"virtual.npz"))==L.digest(points)
    files=[d/p for p in ("request.json","reload.csv","summary.csv","rollback.csv","selection.npz","layer.npz","virtual.npz","credits.npz")]
    rec.seal(d,req,files,summary=info,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print("D14_VIEW",mode,n,len(cloud["x"]),len(points["x"]),info["tasks"],info["kept"],flush=True)
def run(t,mode):
    with ExitStack() as stack:
        stack.enter_context(patch.object(X,"KEYS",KEYS))
        A.mark(X,stack,(__file__,Y.__file__,P.__file__))
        for n in DEV:
            ctx=D.context(n,t);ctx.label="Low";ctx.base=D.load(n,"Low",D.book("fullcap1",X.PIN),ctx)
            write(t,mode,ctx);del ctx;gc.collect();torch.cuda.empty_cache()
        X.lock(t,"Long","Low")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=["lock","judge"])
    p.add_argument("--method",choices=MODES,required=True);p.add_argument("--tag",default="f20a")
    p.add_argument("--out",default="f20read1");p.add_argument("--pin")
    a=p.parse_args();assert __debug__ and a.tag.isalnum();R.setup();R.renderer.check_id()
    t=a.tag+a.method+"Low"
    with patch.object(X,"path",forward(a.method)):
        if a.phase=="lock":run(t,a.method)
        else:A.judge(t,KEYS,[a.pin],a.out,a.method,{"Long":"Long"},(__file__,P.__file__))
