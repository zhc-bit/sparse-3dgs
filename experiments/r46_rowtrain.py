"""46K4. Two matched alternating timing arms with identical K geometry and appearance initialization.
No images outside the three input cameras and no target metadata during fitting."""
from . import r46_sparseop as J,r46_packpairfix as F
from .r46_packpairfix import P,C,R,A,K,sh,k,rec,np,torch,cv2,Path,gc,argparse,patch
from .r46_packpairfix import J as Pack
from . import r22_surfel as RS
import time,math
S0=C.light
PINS={"0":"64a104bfdb734851142cd76fa7dc8058d093cf4c0e1dda8e171426016c84f5cb","1":"bd0ee88050cb523824f79cbde97d14f84e7d23722dc8c16aeaae26f2d0fb3333"}
def timestamp():torch.cuda.synchronize();return time.monotonic()
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/"results/46K-cache"/t)
def op(m,x,grad):
    z=m["cache"]
    return z.apply(1,x.contiguous(),m["y"]).float() if grad else z.apply(0,x.contiguous())
def cache(bank,m,lib):
    X=m["base"][0];h=X.new_zeros(len(X));bar=torch.zeros_like(X);views=[];ad=0.;cost=0
    for label in ("full","std"):
        for cam,y in bank[label]:
            op=S0.query(cam,m)
            w=(672*504)/(y.shape[0]*y.shape[1]*2.)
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

def audit(S):
    st=timestamp();report=[]
    for i,v in enumerate(S[0]):
        x=v["op"][3];z=v["cache"]
        k=torch.arange(x.numel(),device=x.device).reshape_as(x)
        b=torch.sin((k%307)*.03);del k
        native=RS.render(v["cam"],*C.optical.set_rgb(v["op"],b))
        alpha=native["alpha"];img=native["rgb"]
        calc=op(v,b,False);err=float((calc-img).abs().max())
        a=z.sum64();gap=float((a-alpha.double()).abs().max())
        white=torch.ones_like(x)
        ref=RS.render(v["cam"],*C.optical.set_rgb(v["op"],white))["rgb"]
        delta=float((ref-op(v,white,False)).abs().max())
        rhs=torch.cos((torch.arange(img.numel(),device=x.device).reshape_as(img)%179)*.042)
        g=z.apply(2,None,rhs)
        dot=float(((g*b).sum()-(rhs.double()*img).sum()).abs()/(img.double().norm()*rhs.double().norm()).clamp_min(1.))
        ct=v["v"].double().sum()/v["weight"]
        mass=float((ct-alpha.double().sum()).abs()/alpha.double().sum())
        assert max(err,gap,delta,dot,mass)<1.e-6,(err,gap,delta,dot,mass)
        assert z.drift==0.
        report.append(dict(camera=i,alpha=C.hash_tensor(alpha),nnz=z.nnz,bytes=z.bytes,channel=err,white=delta,
               row=gap,dot=dot,mass=mass,raw=float((ref[:,:,0]-alpha).abs().max())))
    return report,timestamp()-st
def setup(n,card):
    a,tag,D=F.models(n,"pack1",PINS[card],card,"J")
    call=C.light.prepare_light;seen=[]
    def capture(v,m,rule):
        assert rule=="both"
        seen.append((v,m))
        return call(v,m,rule)
    with patch.object(C.light,"prepare_light",capture):
        _,obj,c0,verify,w,pin,full=F.training(n,tag,a,D)
    (banks,m),=seen
    assert len(verify[0])==6
    del verify
    assert len(c0)==1016064 and c0.is_contiguous() and a["geometry"]==sh.geo_digest(obj)
    return a,banks,m,c0,pin,{name:obj[name] for name in sh.GEOMETRY}
def once(lib,kind,i,geo,c0,m,views,d,n):
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    start=timestamp()
    with Pack.strict():
        if kind=="Native":S,cost=C.light.prepare_light(views,m,"both"),0
        else:S,cost=cache(views,m,lib)
        c=Pack.centres(S,geo["xyz"])
        ready=timestamp()
        payload,h,y,diag=K.solve(S,c0,C.op if kind=="Native" else op)
    end=timestamp()
    assert len(h)==6 and len(y)==36 and h[-1]["obj"]<h[0]["obj"] and diag["step"]==24
    row=dict(scan=n,arm=kind,rep=i,build=ready-start,solve=end-ready,main=end-start-diag["probe"],wall=end-start,
           prepare=diag["prep"],iterate=diag["iterate"],probe=diag["probe"],pack=diag["pack"],cost=cost,
           peak=torch.cuda.max_memory_allocated(),obj=h[-1]["obj"],full=h[-1]["full"],std=h[-1]["std"],adj=S[-1])
    report=[];files=[];state={}
    if not i:
        if kind=="Rows":report,r=audit(S)
        else:report=[C.hash_tensor(RS.render(v["cam"],*v["op"])["alpha"]) for v in S[0]]
    if i==1:
        f=d/(kind+".bin")
        with rec.produce(f) as stream:b=K.store(stream,payload,c,sh.geo_digest(geo))
        assert b["literal"]==0 and b["size"]==f.stat().st_size
        params=Pack.U.stream(f,len(c0),sh.geo_digest(geo));state=dict(size=b["size"],camera=C.hash_tensor(c))
        assert Pack.replay(Pack.NS(params=params),payload,c)
        files.append(f)
    row["other"]=timestamp()-end
    print("K4_TIME",n,i,kind,round(row["wall"],4),row["peak"],flush=True)
    return row,[dict(scan=n,arm=kind,rep=i,**u) for u in y],report,files,state
def spec(n,t,card):
    return dict(tag=t,scan=n,card=card,prior=PINS[card],kernel=rec.sha(J.place()[0]/"verified.json"),
        **A.spec(__file__,J.__file__,K.__file__,F.__file__,P.__file__,Pack.__file__))
@torch.no_grad()
def run(n,t,card,lib):
    d=root(t)/f"scan{n}";q=spec(n,t,card)
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q);st=timestamp()
        a,bank,m,c0,pin,geo=setup(n,card);load=timestamp()-st
        times=[];source=[];models={};files=[d/"request.json"]
        for i in range(5):
            for arm in (["Native","Rows"] if i%2==0 else ["Rows","Native"]):
                row,src,out,f,s=once(lib,arm,i,geo,c0,m,bank,d,n)
                times.append(row);source+=src
                if i==0:
                    if arm=="Native":native=out
                    else:
                        audit0=out
                        assert native==[x["alpha"] for x in audit0]
                if i==1:
                    models[arm]=s;files+=f
        assert models["Native"]["camera"]==models["Rows"]["camera"]
        for name,x in [("time",times),("source",source),("validation",audit0)]:
            f=d/(name+".csv");rec.table(f,x);files.append(f)
        md=max(abs(x["obj"]/times[0]["obj"]-1) for x in times)
        p=np.array([x["psnr"] for x in source if x["step"]==24]).reshape(10,6)
        drift=float(np.abs(p-p[0]).max())
        rec.seal(d,q,files,prior=a,signal=pin,fields=models,psnr=drift,objective=md,passed=bool(md<1.e-4 and drift<.002),
                 load=load,total=timestamp()-st)
    z=rec.verify(d,q)
    print("K4_SCENE",n,z["passed"],z["psnr"],flush=True)
    assert z["passed"]
def seal(t,card):
    pins={}
    for n in P.W.PART[card]:
        d=root(t)/f"scan{n}";assert rec.verify(d,spec(n,t,card))["passed"]
        pins[str(n)]=rec.sha(d/"verified.json")
    p=root(t)/("card"+card);q=dict(pins=pins,tag=t,prior=PINS[card])
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"])
    rec.verify(p,q)
    print("K4_READY",card,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="same1");p.add_argument("--card",choices=P.W.PART,required=True)
    a=p.parse_args();assert __debug__;R.setup();cv2.setNumThreads(1)
    lib=J.load()
    for n in P.W.PART[a.card]:run(n,a.tag,a.card,lib);gc.collect();torch.cuda.empty_cache()
    seal(a.tag,a.card)
