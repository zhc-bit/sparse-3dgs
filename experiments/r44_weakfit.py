"""44G17. Three fixed-geometry K fits, differing only in weak-ray photometric residuals."""
from . import r44_rowtime as R
from .r44_rowtime import F,V,U,J,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp,C
PINS={"garden3":"666e81c572a8fd7e262a8254b459990d33aab131cf68b2923364c3ed11fd32e5","bonsai3":"de4a3e098ce8ae10095955d13a8cc7fedc893d7d47928ca624dfda56ff654662","garden5":"0abc2a35fa0f8a0ffefa474c9c622d2303186ed2ba8de91426e326b3a7cd3cc5","bonsai5":"17a4121da3180206739f6744815eb3172c0e619b42346e01916128fd8a49b021"}
ARMS=("Base","Linear","Squared")
def cache(bank,m,lib):
    X=m["base"][0];h=X.new_zeros(len(X));bar=torch.zeros_like(X);views=[];ad=0.;cost=0
    for label in ("full","std"):
        for cam,y in bank[label]:
            op=S0.query(cam,m)
            w=S0.PIXELS/(y.shape[0]*y.shape[1]*2.)
            v=dict(cam=cam,y=y.contiguous(),op=op,d=S0.direction(cam,X),weight=w)
            x=op[3].contiguous()
            z=J.Rows(lib,v,x)
            a=z.apply(3)
            mass=z.alpha.double().sum()
            gap=float((a[:,0].sum()-mass).abs()/mass)
            assert gap<1.e-6 and torch.isfinite(a).all() and a.min()>=0.
            rhs=(z.original-v["y"]).contiguous()
            g=z.apply(2,None,rhs)
            dot=float(((z.original.double()*rhs).sum()-(g*x).sum()).abs()/(z.original.double().norm()*rhs.double().norm()).clamp_min(1.))
            ad=max(ad,dot)
            assert dot<1.e-6 and float((z.apply(0,x)-z.original).abs().max())<1.e-6
            alpha=z.alpha;row=z.sum64()
            assert alpha.isfinite().all() and alpha.min()>=0 and alpha.max()<=1.00001
            assert ((row==0)==(alpha==0)).all()
            weak=(alpha>0.)&(alpha<.5)
            scale=torch.where(weak,alpha,torch.ones_like(alpha))
            ratio=float((row/scale.double()).max())
            assert 0.<ratio<1.0005,(ratio,float(scale.min()))
            v.update(scale=scale[:,:,None].contiguous(),alpha=alpha,image=v["y"],upper=ratio,
                     discrepancy=float(abs(row-alpha.double()).max()),mass_gap=gap)
            del z.original,z.alpha,x,rhs,g,row,weak,alpha
            v.update(cache=z,v=a[:,0].float()*w);del a
            h+=v["v"];bar+=v["v"][:,None]*v["d"];cost+=z.bytes
            views.append(v)
    return (views,h,bar/h[:,None].clamp_min(1.e-12),ad),cost

def op(m,x,grad):
    z=m["cache"]
    y=z.apply(0,x.contiguous())
    if not grad:return y/m["root"]
    # m["image"] is physical RGB, m["y"] is the transformed least-squares target.
    r=y/m["scale"]-m["image"]
    return z.apply(2,None,r.contiguous()).float()
def change(state,arm):
    views,h,bar,ad=state;out=[]
    for m in views:
        if arm=="Linear":
            root=m["scale"].sqrt()
            out.append(dict(m,root=root,y=(m["image"]*root).contiguous()))
        elif arm=="Squared":out.append(dict(m,y=(m["image"]*m["scale"]).contiguous()))
        else:assert arm=="Base";out.append(m)
    return (out,h,bar,ad),op if arm=="Linear" else V.op
def verify(s,fn,c0,arm):
    rows=[]
    for i,m in enumerate(s[0]):
        z=m["cache"];a=m["alpha"];r=m["scale"];img=m["image"]
        raw=z.apply(0,c0);v=fn(m,c0,False)-m["y"]
        # Explicit left operator (weak 1/sqrt(a)) versus the half gradient.
        u=v/m["root"] if arm=="Linear" else v
        g=z.apply(2,None,u.contiguous());test=fn(m,c0,True)
        grad=float((g-test).norm()/g.norm().clamp_min(1.))
        rhs=(raw/r-img)*r.sqrt() if arm=="Linear" else (raw-img*(r if arm=="Squared" else 1.))
        expected=float((v-rhs).abs().max())
        assert grad<1.e-5 and expected<2.e-6
        rows.append(dict(arm=arm,camera=i%N,size="full" if i<N else "std",pixels=a.numel(),
            weak=int(((a>0)&(a<.5)).sum()),zero=int((a==0).sum()),upper=m["upper"],mass=m["mass_gap"],
            row_error=m["discrepancy"],alpha_min=float(r.min()),gradient=grad,residual=expected))
    return rows
def diagnose(s,arm,xyz,coef):
    f=C.runner(C.load(),xyz,coef);rows=[]
    for i,m in enumerate(s[0]):
        cam=m["cam"].raster_settings.campos.contiguous();a=m["alpha"]
        c=f(cam);raw=m["cache"].apply(0,c.clamp(0.,1.))
        cond=raw/m["scale"];img=m["image"]
        assert torch.isfinite(cond).all() and cond.max()<1.001
        for k,mask in [("weak",(a>0)&(a<.5)),("strong",a>=.5),("all",a>0)]:
            n=int(mask.sum())
            def avg(v):return float(v[mask].double().mean()) if n else 0.
            rows.append(dict(arm=arm,camera=i%N,size="full" if i<N else "std",part=k,n=n,
                 raw=avg((raw-img)**2),cond=avg((cond.clamp(0.,1.)-img)**2),bias=avg(cond.clamp(0.,1.)-img),
                 saturated=avg((cond.amax(-1)>=254./255.).float())))
    return rows
def request(sc,t,h,q):
    return dict(scene=sc,inputs=N,tag=t,ramps=list(ARMS),pin=h,source=q["source"],step=T.STEP,angle=3,
        lambda0=T.LAMBDA,**{"codes":{Path(f).name:rec.sha(Path(f).resolve()) for f in
        (__file__,R.__file__,F.__file__,V.__file__,U.__file__,J.__file__,T.__file__,C.__file__,S0.__file__)}})
def run(sc,t,lib):
    stamp=timestamp();h=PINS[sc+str(N)];q,p=F.ticket(sc,"K",t,h);pin=q["source"]["pin"]
    d=U.dest(sc,t,"K");req=request(sc,t,h,q)
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req)
        torch.cuda.reset_peak_memory_stats()
        m,w,bank,geom,c0,geo,meta=S0.load(sc,pin,U.front(sc),"geo1")
        assert c0.is_contiguous()
        g=sh.geo_digest(geom);assert g==q["source"]["geometry"] and q["source"]["meta"]==meta
        ref=R.check_calib(m,bank,w,meta,H.U.table(p/"K.csv"))
        state,cost=cache(bank,m,lib);R.audit(state,ref,"Rows")
        cams=torch.stack([v["cam"].raster_settings.campos for v in state[0][:N]]).contiguous()
        checks=[];traces=[];measures=[];summary=[];files=[d/"request.json"]
        for arm in ARMS:
            s,fn=change(state,arm);checks+=verify(s,fn,c0,arm)
            start=timestamp();out,steps,_,detail=T.solve(s,c0,fn);took=timestamp()-start
            assert steps[-1]["step"]==T.STEP==24 and steps[-1]["obj"]<steps[0]["obj"] and detail["angle"]==3
            traces+=[dict(arm=arm,**z) for z in steps]
            fp=d/(arm+".bin")
            with rec.produce(fp) as f:stat=T.store(f,out,cams,g)
            assert stat["literal"]==0 and stat["size"]==fp.stat().st_size
            params=C.stream(fp,len(c0),g);assert torch.equal(params[-1],cams)
            measures+=diagnose(s,arm,geom["xyz"],params);files.append(fp)
            summary.append(dict(arm=arm,seconds=took,obj=steps[-1]["obj"],start_obj=steps[0]["obj"],
                              frac_clip=steps[-1]["frac_clip"],bytes=stat["size"]))
            del params,s,out;gc.collect()
        for name,rows in [("checks",checks),("fit",summary),("steps",traces),("measures",measures),("calib",ref)]:
            f=d/(name+".csv");rec.table(f,rows);files.append(f)
        rec.seal(d,req,files,geometry=g,cache_bytes=cost,adjoint=state[-1],
                 peak=torch.cuda.max_memory_allocated(),elapsed=timestamp()-stamp)
    data=rec.verify(d,req);print("WEAK_FIT",sc,N,rec.sha(d/"verified.json"),data["peak"],flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--tag",default="weak1")
    p=a.parse_args();assert __debug__ and p.tag.isalnum();T.setup();lib=J.load()
    with torch.no_grad():
        for sc in SCENES:run(sc,p.tag,lib);gc.collect();torch.cuda.empty_cache()
