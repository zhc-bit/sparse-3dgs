"""45G5. Held-out fixed-budget depth diagnosis, after lock of all selection and candidate digests."""
from . import r46_matdiverge as A
from .r46_matdiverge import X,S,L,G,R,D,U,rec,torch,np,Path,argparse,os,cv2,gc,DEV,table,time
import json
def reference(h):
    p=A.root(None,"lock");rec.match(p/"verified.json",h);r=rec.verify(p)["request"]
    assert r==dict(pins=r["pins"],**A.alg()) and set(r["pins"])==set(map(str,DEV))
    for g,ns in D.W.PART.items():
        for n in ns:
            d=A.root(n,"pred");rec.match(d/"verified.json",r["pins"][str(n)])
            rec.verify(d,A.gen(n,g))
    return r
def evaluate(x,t,v):
    assert x.ndim==t.ndim==v.ndim==1 and x.shape==t.shape==v.shape and (x>10).all() and (t>0).all()
    good=(v>10)&np.isfinite(v)
    step=np.where(good,np.clip(v-x,-5.,5.),0.)
    assert np.all(abs(step)<=5.)
    e0=np.abs(x-t);err=np.abs(x+step-t);rev=np.abs(x-step-t)
    clean=np.minimum(200.,e0)
    num=lambda x:int(x.sum())
    p=dict(n=len(x),move=num(step!=0.),valid=num(good),positive=num(err<e0),negative=num(err>e0),
           depth_before=float(clean.sum()),depth_after=float(np.minimum(err,200.).sum()),depth_reverse=float(np.minimum(rev,200.).sum()),
           direct=float(np.minimum(np.where(good,abs(t-v),np.inf),200.).sum()))
    for b in (5,20):
        ok=e0<=b;now=err<=b
        z=dict(hit=num(ok),after=num(now),reverse=num(rev<=b),rescue=num(now&~ok),harm=num(~now&ok),raw=num((abs(v-t)<=b)&good))
        assert z["hit"]+z["rescue"]-z["harm"]==z["after"]
        p.update({k+str(b):u for k,u in z.items()})
    assert p["positive"]+p["negative"]<=p["move"]<=p["valid"]<=p["n"]
    return p
def test():
    t=np.array([300.,800.,500.,700.,900.,750.])
    y=t+np.array([1.,22.,-8.,0.,-28.,280.])
    v=np.array([310.,790.,510.,0.,940.,755.])
    u=evaluate(y,t,v)
    assert u["hit5"]==2 and u["rescue5"]==1 and u["harm5"]==1
    assert u["hit20"]==3 and u["rescue20"]==1 and u["harm20"]==0
    assert u["move"]==5 and u["positive"]==4 and u["negative"]==1 and u["n"]==6
    assert u["depth_before"]==259 and u["depth_after"]==249
    assert evaluate(y[:0],t[:0],v[:0])["n"]==0
    print("G5_VALID",u["after5"],u["after20"],flush=True)
def score(n,g,h,f):
    d=A.root(n,"score")
    sig,bank,prior,metrics=G.truth(n)
    ref=table(A.root(n,"pred")/"hash.csv")
    prior_score=S.folder("score",n)
    old=rec.verify(prior_score)["request"]
    assert old["truth"]==sig and old["lock"]==A.LOCK
    prev={int(a["camera"]):int(a["n"]) for a in table(prior_score/"results.csv") if a["part"]=="kept" and a["case"]=="All" and a["arm"]=="Metric"}
    assert len(prev)==len(ref)==4
    req=dict(scan=n,seal=h,selector=f["pins"][str(n)],truth=sig,source=rec.sha(Path(__file__)))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",req);parts=[];rows=[];start=time.monotonic()
        for a,ids,picks,y,prop,k,e in A.scene(n,g):
            assert ref[len(parts)]=={t:str(x) for t,x in a.items()}
            i=a["camera"];kk,ee,_,z,area=bank[i]
            assert np.array_equal(kk,k) and np.array_equal(ee,e)
            truth=z.double().cpu().numpy().ravel()[ids]
            fg=area["fg"][0].cpu().numpy().ravel()[ids]
            valid=fg&(truth>0.)&np.isfinite(truth);nvalid=int(valid.sum())
            assert 0<nvalid<=prev[i]<=int(metrics[i,"fg"]["n"])
            base=y*1000.
            entry=dict(scan=n,camera=i,nall=len(y),budget=len(picks["Metric"]),nvalid=nvalid,all_covered=prev[i])
            full=evaluate(base[valid],truth[valid],base[valid])
            parts.append(dict(**entry,h5=full["hit5"],h20=full["hit20"],loss=full["depth_before"]))
            for name,selected in picks.items():
                keep=selected[valid[selected]]
                assert len(np.unique(keep))==len(keep)
                for method,p in prop.items():
                    result=evaluate(base[keep],truth[keep],p[keep]*1000.)
                    rows.append(dict(**entry,selector=name,proposal=method,**result))
            print("G5_VIEW",n,i,nvalid,prev[i],len(rows),flush=True)
            del prop,picks
        assert len(parts)==4 and len(rows)==4*len(A.METHODS)*len(A.PROPS)
        rec.table(d/"base.csv",parts);rec.table(d/"cross.csv",rows)
        rec.seal(d,req,[d/u for u in ("request.json","base.csv","cross.csv")],elapsed=time.monotonic()-start)
    rec.verify(d,req)
    print("G5_RESULT",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("test","score"));p.add_argument("--gpu",choices=D.W.PART);p.add_argument("--pin")
    a=p.parse_args();assert __debug__;cv2.setNumThreads(1);torch.set_num_threads(2)
    if a.kind=="test":test()
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
        f=reference(a.pin);R.setup()
        for n in D.W.PART[a.gpu]:score(n,a.gpu,a.pin,f);gc.collect();torch.cuda.empty_cache()
