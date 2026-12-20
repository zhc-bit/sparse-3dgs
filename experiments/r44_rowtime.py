"""46K2 source-only comparison of native and cached color steps. Fit scope excludes geometry I/O."""
from . import r44_sharedfit as F
from .r44_sharedfit import V,U,J,P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,S0,Z,timestamp,C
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
            del z.original,z.alpha,x,rhs,g
            v.update(cache=z,v=a[:,0].float()*w);del a
            h+=v["v"];bar+=v["v"][:,None]*v["d"];cost+=z.bytes
            views.append(v)
    return (views,h,bar/h[:,None].clamp_min(1.e-12),ad),cost
def check_calib(m,bank,w,meta,ref):
    assert len(ref)==2*N
    rows=[];K=np.asarray(meta["K"],dtype="f8")
    for i,(cam,target) in enumerate(bank["full"]+bank["std"]):
        j=i%N;k=K[j] if i<N else np.asarray(w["K"][j],dtype="f8");e=w["E"][j]
        assert B.sha(k)==ref[i]["intrinsics"] and B.sha(np.rint(sh.numpy(target)*255.).astype("u1"))==ref[i]["image"]
        def alpha(c):return S0.render(c,*S0.query(c,m))["alpha"]
        def make(x):return S0.calibration(x,e,*target.shape[:2])
        a=alpha(cam);q=make(k);b=alpha(q)
        assert V.digest(b)==ref[i]["alpha"]
        assert torch.equal(a,alpha(make(k.astype("f4") if i<N else k)))
        if i>=N:assert torch.equal(a,b)
        for key in ("viewmatrix","campos"):assert torch.equal(getattr(cam.raster_settings,key),getattr(q.raster_settings,key))
        d=(a-b).abs();p=float((cam.raster_settings.projmatrix-q.raster_settings.projmatrix).abs().max())
        rows.append(dict(index=i,alpha=V.digest(a),g16=V.digest(b),camera=p,changed=int((d>0.).sum()),max=float(d.max()),avg=float(d.mean())))
        assert p<1.e-5
    return rows
def audit(S,ref,k):
    assert len(S[0])==len(ref)==2*N
    for i,v in enumerate(S[0]):
        row=ref[i]
        assert V.digest(S0.render(v["cam"],*v["op"])["alpha"])==row["alpha"]
        if k=="Rows":assert v["cache"].nnz>0
def once(bank,m,c0,lib,kind,r,d,g,ref,hs):
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated();st=timestamp()
    op=V.op if kind=="Rows" else T.op
    if kind=="Rows":S,cost=cache(bank,m,lib)
    else:S,cost=S0.prepare_light(bank,m,"both"),0
    ready=timestamp()
    a,tr,src,detail=T.solve(S,c0,op)
    end=timestamp()
    peak=torch.cuda.max_memory_allocated()
    assert tr[-1]["obj"]<tr[0]["obj"] and detail["step"]==24 and detail["angle"]==3
    final=tr[-1]
    row=dict(repeat=r,kind=kind,before=before,peak=peak,cost=cost,build=ready-st,
        solve=end-ready,wall=end-st,main=end-st-detail["probe"],iterate=detail["iterate"],
        prepare=detail["prep"],probe=detail["probe"],pack=detail["pack"],obj=final["obj"],
        full=final["full"],std=final["std"],adjoint=S[-1],mass=float(S[1].double().sum()))
    if r==0:audit(S,ref,kind)
    if not hs:hs.append(sh.numpy(S[1]).copy())
    dh=sh.numpy(S[1])-hs[0]
    row["h_l1"]=float(abs(dh).sum()/hs[0].sum());row["h_max"]=float(abs(dh).max())
    assert np.isfinite(dh).all() and row["h_l1"]<1.e-4
    files=[]
    if r==1:
        cams=torch.stack([v["cam"].raster_settings.campos for v in S[0][:N]]).contiguous()
        fp=d/(kind+".bin")
        with rec.produce(fp) as f:stats=T.store(f,a,cams,g)
        assert stats["literal"]==0 and stats["size"]==fp.stat().st_size
        params=C.stream(fp,len(c0),g)
        assert torch.equal(params[-1],cams)
        files.append(fp)
    row["other"]=timestamp()-end
    print("TIME_PAIR",N,kind,r,round(row["build"],4),round(row["wall"],4),round(row["main"],4),round(row["full"],6),peak,flush=True)
    return row,[dict(repeat=r,kind=kind,**x) for x in tr],[dict(repeat=r,kind=kind,**x) for x in src],files
def run(sc,h,tag,lib):
    start=timestamp();q,p=F.ticket(sc,"K",tag,h);pin=q["source"]["pin"]
    d=U.dest(sc,tag,"K")
    req=dict(scene=sc,inputs=N,pin=h,compact=q["source"]["model"],tag=tag,source=pin,
        codes={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,V.__file__,J.__file__,T.__file__,S0.__file__,F.__file__)})
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req)
        m,w,bank,geom,c0,geo,meta=S0.load(sc,pin,U.front(sc),"geo1")
        g=sh.geo_digest(geom);assert g==q["source"]["geometry"] and q["source"]["meta"]==meta
        f=Q.folder(sc,"compact2");rec.match(f/"verified.json",req["compact"])
        assert rec.verify(f)["request"]["geometry"]==g
        load=timestamp()-start
        ref=check_calib(m,bank,w,meta,H.U.table(p/"K.csv"))
        print("CAL_CHECK",sc,N,max(z["camera"] for z in ref),max(z["avg"] for z in ref),flush=True)
        files=[d/"request.json"];summary=[];steps=[];source=[];hs=[]
        for r in range(5):
            for k in (["Native","Rows"] if r%2==0 else ["Rows","Native"]):
                z,a,b,x=once(bank,m,c0,lib,k,r,d,g,ref,hs)
                summary.append(z);steps+=a;source+=b;files+=x
        for name,items in [("calibration",ref),("time",summary),("steps",steps),("source",source)]:
            f=d/(name+".csv");rec.table(f,items);files.append(f)
        md=max(abs(t["obj"]/summary[0]["obj"]-1) for t in summary)
        vals=np.array([t["psnr"] for t in source if t["step"]==24]).reshape(10,2*N)
        dp=float(np.abs(vals-vals[0]).max())
        rec.seal(d,req,files,geometry=g,load=load,obj_drift=md,psnr_drift=dp,passed=bool(md<1.e-4 and dp<.002),total=timestamp()-start)
    info=rec.verify(d,req)
    print("TIME_LOCK",sc,N,rec.sha(d/"verified.json"),info["passed"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="rowtime1")
    p.add_argument("--garden",required=True);p.add_argument("--bonsai",required=True)
    a=p.parse_args();assert __debug__;T.setup()
    lib=J.load()
    with torch.no_grad():
        for sc,h in zip(SCENES,[a.bonsai,a.garden]):
            run(sc,h,a.tag,lib);gc.collect();torch.cuda.empty_cache()
