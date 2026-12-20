"""46K with the G16 matched geometry probes. No fitted color parameters or held-out photos."""
from . import r44_sparseop as J,r44_colorop as U
from .r44_colorop import P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp
from unittest.mock import patch
def paired(sc,k):
    # Replace the legacy backward weights completely. Keep only the native forward operator.
    def suppress(cam,g,rhs=None):
        assert rhs is None
        return None,torch.zeros_like(g[3]),None
    with patch.object(S0,"verify_w",lambda *args:0.),patch.object(S0,"adjoint",suppress):
        return U.load(sc,k)
def digest(v):return B.sha(sh.numpy(v))
def vet(lib,m,idx,audit=True):
    r=timestamp();n=len(m["op"][0])
    u=torch.arange(n*3,device="cuda").reshape(n,3)
    color=torch.sin((u%307)*.03);del u
    z=J.Rows(lib,m,color)
    prep=timestamp()-r
    trial=z.apply(0,color)
    error=float((trial-z.original).abs().max())
    a=z.apply(0,torch.ones_like(color))[:,:,0]
    native=S0.render(m["cam"],*S0.set_rgb(m["op"],torch.ones_like(color)))["rgb"][:,:,0]
    white=float((a-native).abs().max())
    origerr=float((native-z.alpha).abs().max());rawerr=float((a-z.alpha).abs().max())
    diff=float((z.sum64()-z.alpha.double()).abs().max())
    if max(origerr,rawerr)>1.e-6:print("ROW_WHITE",idx,origerr,rawerr,white,diff,flush=True)
    error=max(error,white)
    assert white<1.e-6
    del native
    w=z.apply(3)
    alpha=z.alpha.double().sum()
    mass=float(abs(w[:,0].sum()-alpha)/alpha)
    checks=[]
    for q in range(2 if audit else 1):
        x=color if not q else m["op"][3].contiguous()
        y=z.original if not q else S0.render(m["cam"],*S0.set_rgb(m["op"],x))["rgb"].contiguous()
        if q:error=max(error,float((z.apply(0,x)-y).abs().max()))
        if not q:
            rhs=torch.cos((torch.arange(y.numel(),device="cuda").reshape_as(y)%179)*.042)
        else:rhs=(y-m["y"]).contiguous()
        grad=z.apply(2,None,rhs)
        left=(y.double()*rhs).sum()
        dot=float(abs(left-(grad*x).sum())/(y.double().norm()*rhs.double().norm()).clamp_min(1.))
        if q:
            fused=z.apply(1,x,m["y"].contiguous())
            mix=float((fused-grad).abs().max()/(grad.abs().max()+1.e-12))
            assert mix<1.e-6,("fused",mix)
        checks.append(dot)
    case=dict(idx=idx,n=n,nnz=z.nnz,bytes=z.bytes,alpha=digest(z.alpha),drift=z.drift,channel=error,
       alphaerr=diff,white=white,original=origerr,cached=rawerr,mass=mass,adjoint=max(checks),prep=prep,validate=timestamp()-r-prep)
    print("OP_ROW",idx,z.nnz,int(z.bytes/1.e6),round(prep,3),error,diff,mass,max(checks),flush=True)
    assert max([z.drift,error,diff,mass]+checks)<1.e-6 and torch.isfinite(w).all() and w.min()>=0.
    assert torch.allclose(w,w[:,:1],atol=1.e-12,rtol=1.e-10)
    del z.original,z.alpha
    return z,w[:,0].float(),case
def prep(sc,k,lib):
    views,cams,c0,trace,meta=paired(sc,k)
    fresh=[];log=[];h=torch.zeros_like(views[1]);bar=torch.zeros_like(c0)
    for idx,m in enumerate(views[0]):
        z,v,c=vet(lib,m,idx)
        assert c["alpha"]==trace[idx]["alpha"]
        m["v"]=v*m["weight"];h+=m["v"];bar+=m["v"][:,None]*m["d"]
        m["y"]=m["y"].contiguous()
        m["cache"]=z;fresh.append(m);log.append(c)
    adj=max(x["adjoint"] for x in log)
    meta.update(seen=int((h>0).sum()),zero=int((h==0).sum()),adjoint=adj)
    return (fresh,h,bar/h[:,None].clamp_min(1.e-12),adj),cams,c0,trace,meta,log
def op(m,x,grad):
    z=m["cache"]
    return z.apply(1,x.contiguous(),m["y"]).float() if grad else z.apply(0,x.contiguous())
def test(sc,t,lib):
    d=U.dest(sc,t,"all");req=dict(scene=sc,inputs=N,tag=t,stage="rows",
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,S0.__file__,U.__file__,J.__file__)},
        kernel=rec.sha(J.place()[0]/"verified.json"))
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req);st=timestamp()
    report=[];files=[d/"request.json"];orig=[];info=[]
    for k in ("M0","K"):
        torch.cuda.reset_peak_memory_stats()
        S,cams,c0,trace,meta,log=prep(sc,k,lib);info.append(meta);orig.append(trace)
        for title,rows in [(k,trace),(k+"Check",log)]:
            f=d/(title+".csv");rec.table(f,rows);files.append(f)
        tmp=dict(model=k,count=len(c0),nnz=sum(z["nnz"] for z in log),bytes=sum(z["bytes"] for z in log),
            init=sum(z["prep"] for z in log),check=sum(z["validate"] for z in log),peak=torch.cuda.max_memory_allocated(),
            **{key:max(z[key] for z in log) for key in ("drift","channel","alphaerr","mass","adjoint","white","original","cached")})
        report.append(tmp);print("OP_TOTAL",sc,N,k,tmp["bytes"],round(tmp["init"],3),tmp["peak"],flush=True)
        del S,cams,c0;gc.collect();torch.cuda.empty_cache()
    for key in ("meta","mu","train","pin"):assert info[0][key]==info[1][key]
    for a,b in zip(*orig):
        for key in ("source","standard","height","width","image","intrinsics","weight"):assert a[key]==b[key]
    f=d/"models.json";rec.put(f,info);files.append(f)
    f=d/"report.csv";rec.table(f,report);files.append(f)
    rec.seal(d,req,files,seconds=timestamp()-st)
    rec.verify(d,req)
    print("ROW_LOCK",sc,N,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;T.setup()
    p=argparse.ArgumentParser();p.add_argument("--tag",default="row1");x=p.parse_args()
    lib=J.load()
    with torch.no_grad():
        for sc in ["garden","bonsai"]:test(sc,x.tag,lib)
