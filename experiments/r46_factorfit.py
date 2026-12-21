"""46M3. Separate initialization, regularization center and visibility normalization.
Freeze training state first. Under each fit, return to the original pixel at unobserved directions by the M2 intervention.
"""
from . import r46_priorfit as L,r46_factorcore as D3
from .r46_priorfit import J,E,B,P,Q,D,M,R,V,T,C,fn,io,Path,rec,torch,np,gc,argparse,os,DEV,table
from .r46_factorcore import CASES
PREV="cea35e56aa53afa227d410c3d4254846bbc850dfe53863fc989cbbd8e04d740f"
ROOT=rec.checked(rec.base(46)/"results/46M3-factor")
NAMES=["KFree","KPoint",*CASES]
FROZEN={"GPointPoint":"Anchor24","GZeroZero":"Global24","NZeroZero":"Spectrum24"}
REPRO={"KFree":"KFree","KPoint":"KPoint","GPointPoint":"APoint","GZeroZero":"GPoint"}
def home(t):
    assert t.isalnum() and __debug__
    return rec.checked(ROOT/t)
def folder(t,n,phase):
    assert n in DEV and phase in ("pred","read")
    return home(t)/phase/f"scan{n}"
def proof():
    return dict(methods=NAMES,previous=PREV,initial=list(CASES),fixed=FROZEN,code={**L.proof()["code"],
         **{Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,D3.__file__,L.__file__)}})
def algebra(t):
    p=home(t)/"algebra";v=D3.check();q=proof()
    assert len(v)==12;rec.table(p/"checks.csv",v)
    rec.seal(p,q,[p/"checks.csv"]);rec.verify(p,q)
    print("FACTOR_TEST",rec.sha(p/"verified.json"),max(max(x["source"],x["readout"]) for x in v),flush=True)
def algebra_check(t,h):
    p=home(t)/"algebra";rec.match(p/"verified.json",h);rec.verify(p,proof())
def historical(n,g):
    root=L.home("trial1")/"lock";rec.match(root/"verified.json",PREV)
    q=rec.verify(root)["request"]
    assert q==dict(tag="trial1",pins=q["pins"],algebra=q["algebra"],**L.proof())
    p=L.folder("trial1",n,"pred");rec.match(p/"verified.json",q["pins"][str(n)])
    rec.verify(p,L.request("trial1",n,g,q["algebra"]))
    previous={(r["method"],int(r["camera"])):r for r in table(p/"predictions.csv")}
    return L.previous(n,g),previous,rec.read(p/"inputs.json")["design"]
def fit(S,d,v,model,anchor,init):
    w,scale,H,e=D3.operator(d,v.double(),model)
    y=(init.double()-anchor.double())[:,None].expand_as(d).contiguous()
    for i in range(24):
        _,r=J.gradient(S,anchor,y.float())
        y,b=D3.step(w,scale,H,y,r)
    alpha,drift=T.pack(d,w,b,y+anchor[:,None],anchor.double(),False)
    assert torch.isfinite(alpha).all() and alpha.masked_fill((w>0)[...,None],0.).abs().max()<1.e-7
    return alpha.masked_fill((w==0)[...,None],0.),y.float()+anchor[:,None],e,drift
def initfile(p,name):return rec.checked(p/(name+".npz"))
def state(p,path,n,name,read,S,d,v,prior,init):
    if name in FROZEN:src=J.state(path,FROZEN[name])
    else:src=initfile(p,name)
    if name not in FROZEN and not read:
        a,x,e,r=fit(S,d,v,CASES[name][0],prior,init)
        with rec.produce(src) as out:
            np.savez(out,alpha=a.contiguous().cpu().numpy())
        expected,digest=R.digest(a),rec.sha(src)
    with np.load(src,allow_pickle=False) as f:
        assert f.files==["alpha"]
        alpha=torch.from_numpy(f["alpha"]).to(d.device)
    assert alpha.shape==d.shape and alpha.dtype==d.dtype and torch.isfinite(alpha).all()
    if name not in FROZEN and not read:
        assert R.digest(alpha)==expected and rec.sha(src)==digest
        return alpha,x,e,r
    return alpha,None,0.,0.
def allviews(n,g,p,read=False):
    (path,known,_),previous,guide=historical(n,g)
    f,S,c0,dirs,v,meta=J.inputs(n,g);d=fn.normalize(dirs.double(),dim=-1);s=v>0.
    choices,w,use,diag=L.setup(d,s,c0)
    assert diag==guide and diag["skipped"]==0
    views=list(P.cameras(n))[3:];assert [k for k,_,_ in views]==list(P.Cal.ALL)
    priors={m:torch.where(s.any(1,keepdim=True),val.float(),c0).contiguous() for m,val in choices.items()}
    meta=dict(meta,design=diag,priors={m:R.digest(val) for m,val in priors.items()})
    for name in NAMES:
        if name in ("KFree","KPoint"):
            base=f.run;shift=choices["Point"]-f.params[0].double()
            special=name=="KFree";start="K";mean="K";norm="K"
            pred=None;e=0.;drift=0.;sha="K5"
        else:
            norm,mean,start=CASES[name]
            prior=priors[mean];init=priors[start]
            alpha,pred,e,drift=state(p,path,n,name,read,S,d,v,prior,init)
            sha=R.digest(alpha)
            def base(c,a=alpha,b=prior):
                q=fn.normalize(c[None]-f.geo["xyz"],dim=1)
                return T.target(d,fn.normalize(q.double(),dim=-1),a,b.double(),False).float().contiguous()
            shift=choices["Point"]-prior.double()
            special=mean=="Point"
        # At a supported source the M2 correction is analytically zero.
        extra=J.source_quality(n,name,S,f,base,pred,e,drift,0.)
        k=FROZEN.get(name,"Base" if norm=="K" else None)
        if k:assert extra["sourceHash"]==known[k]["sourceHash"],(n,name,k)
        gap=0.
        for j in range(3):
            rho=E.rho(d,d[:,j],w,use);delta=rho[:,None]*shift
            gap=max(gap,float(delta[s[:,j]].abs().max()),float(rho[s[:,j]].abs().max()))
        assert gap<1.e-5
        train=dict(**extra,mean=mean,start=start,norm=norm,frozen=k or "new",state=sha,delta=gap)
        for idx,cam,ext in views:
            view=R.P.View("score",cam,ext,1200,1600,"readout",-1);c=Q.center(view)
            q=fn.normalize(fn.normalize(c[None]-f.geo["xyz"],dim=1).double(),dim=-1)
            x=L.changed(base(c),E.rho(d,q,w,use),shift,special)
            assert torch.isfinite(x).all()
            with M.strict():a=R.render(Q.uniform(f.geo,x),view)
            sig={u:V.msha(a[u]) for u in ("alpha","z","id","rgb")}
            z=dict(scan=n,method=name,camera=idx,color=V.msha(x),**sig)
            ref=previous[REPRO.get(name,"KFree"),idx]
            keys=("id","alpha","z","rgb","color") if name in REPRO else ("id","alpha","z")
            assert all(z[key]==ref[key] for key in keys),(n,name,idx)
            yield train,meta,z,a,cam,ext
def request(t,n,g,h):
    return dict(tag=t,scan=n,gpu=g,algebra=h,**proof())
@torch.no_grad()
def seal(t,n,g,h):
    p=folder(t,n,"pred");req=request(t,n,g,h);st=R.now()
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);train=[];rows=[]
        for s,z,w,a,_,_ in allviews(n,g,p):
            if len(rows)%25==0:
                train.append(s)
                print("FACTOR_SOURCE",n,s["method"],round(s["deployed"],5),s["frozen"],flush=True)
            rows.append(w)
        assert len(rows)==25*len(NAMES) and [r["method"] for r in train]==list(NAMES)
        rec.table(p/"source.csv",train);rec.table(p/"predictions.csv",rows);rec.put(p/"inputs.json",z)
        files=[p/y for y in ("request.json","source.csv","predictions.csv","inputs.json")]
        files.extend(initfile(p,name) for name in CASES if name not in FROZEN)
        rec.seal(p,req,files,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(p,req)
    print("FACTOR_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,h):
    algebra_check(t,h);pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=folder(t,n,"pred");rec.verify(p,request(t,n,g,h))
            pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=home(t)/"lock";req=dict(tag=t,pins=pins,algebra=h,**proof())
    rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("FACTOR_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("test","pred","lock"));p.add_argument("tag")
    p.add_argument("--gpu",choices=D.W.PART);p.add_argument("--pin")
    a=p.parse_args();assert __debug__
    if a.phase=="test":algebra(a.tag)
    elif a.phase=="lock":lock(a.tag,a.pin)
    else:
        algebra_check(a.tag,a.pin);assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu;R.setup()
        for n in D.W.PART[a.gpu]:
            torch.cuda.reset_peak_memory_stats();seal(a.tag,n,a.gpu,a.pin)
            gc.collect();torch.cuda.empty_cache()
