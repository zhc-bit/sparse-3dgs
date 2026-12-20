"""46M2. Change extrapolation only on each of three previously sealed appearance models."""
from . import r46_mstate as J,r46_priorcore as E
from .r46_mstate import B,P,Q,D,M,R,V,T,C,fn,io,Path,rec,torch,np,gc,argparse,os,DEV,table
MODEL="cd72d0360b87a02814e1c3d0daefe25cf910de451dd461c8252fb2741344b978"
BASE={"K":("Base","Free"),"G":("Global24","Zero"),"A":("Anchor24","Point")}
PRIOR=("Free","Point","Mean","Shift","Zero")
NAMES=[k+b for k in BASE for b in PRIOR]
ROOT=rec.checked(rec.base(46)/"results/46M2-mean")
def home(t):
    assert t.isalnum() and __debug__
    return rec.checked(ROOT/t)
def folder(t,n,phase):
    assert n in DEV and phase in ("pred","read")
    return home(t)/phase/f"scan{n}"
def proof():
    return dict(methods=NAMES,previous=MODEL,threshold=1.e-7,code={**J.proof()["code"],**{Path(m).name:rec.sha(Path(m)) for m in (__file__,E.__file__)}})
def algebra(t):
    r=E.test();p=home(t)/"algebra";q=proof()
    rec.table(p/"checks.csv",r);rec.seal(p,q,[p/"checks.csv"]);rec.verify(p,q)
    print("PR_ALGEBRA",rec.sha(p/"verified.json"),max(max(a["point"],a["free"]) for a in r),flush=True)
def algebra_check(t,h):
    p=home(t)/"algebra";rec.match(p/"verified.json",h);rec.verify(p,proof())
def previous(n,g):
    p=J.home("trial2")/"lock";rec.match(p/"verified.json",MODEL);q=rec.verify(p)["request"]
    assert q==dict(tag="trial2",pins=q["pins"],algebra=q["algebra"],**J.proof())
    path=J.folder("trial2",n,"pred");rec.match(path/"verified.json",q["pins"][str(n)])
    rec.verify(path,J.request("trial2",n,g,q["algebra"]))
    refs={x["method"]:x for x in table(path/"source.csv")}
    renders={(x["method"],int(x["camera"])):x for x in table(path/"predictions.csv")}
    return path,refs,renders
def setup(d,s,c0):
    # Explicitly use only the supported columns. Save exact names and sizes of the donor strata.
    codes=(s[:,0].int()+2*s[:,1].int()+4*s[:,2].int())
    labels=torch.arange(len(c0),device=c0.device)//(672*504)*8+codes
    alt=c0.clone()
    for k in range(24):
        idx=torch.nonzero(labels==k).flatten()
        if len(idx):alt[idx]=c0[idx.roll(len(idx)//2)]
    parts=[E.representer(d[sl],s[sl]) for sl in C.slices(len(d))]
    w,use,err=[torch.cat(b) for b in zip(*parts)]
    q=s.sum(1)
    meta=dict(groups=torch.bincount(labels,minlength=24).tolist(),source=R.digest(c0),shuffled=R.digest(alt),
          one=int((q==1).sum()),two=int((q==2).sum()),three=int((q==3).sum()),unsupported=int((q==0).sum()),
          skipped=int((~use&(q>0)).sum()),eq=float(err.max()))
    assert meta["skipped"]<.01*int(s.any(1).sum()),meta
    return dict(Point=c0.double(),Mean=c0.double().mean(0,keepdim=True),Shift=alt.double(),Zero=c0.new_zeros(1,3).double()),w,use,meta
def families(path,f,d,s,c0,weights,use,priors):
    for group,(old,default) in BASE.items():
        if group=="K":
            run=f.run;free=f.params[0].double()
        else:
            with np.load(J.state(path,old),allow_pickle=False) as a:
                alpha=torch.from_numpy(a["alpha"]).to(d.device)
            assert alpha.shape==d.shape and alpha.dtype==torch.float64
            prior=c0 if group=="A" else torch.where(s.any(1,keepdim=True),torch.zeros_like(c0),c0)
            def run(c,alpha=alpha,prior=prior):
                q=fn.normalize(c[None]-f.geo["xyz"],dim=1)
                return T.target(d,fn.normalize(q.double(),dim=-1),alpha,prior.double(),False).float().contiguous()
            free=prior.double()+alpha.sum(1)/(T.W[0]*weights.sum(1,keepdim=True).clamp_min(1.e-12))
            free[~use]=prior[~use].double()
        means=dict(Free=free,**priors)
        shifts={b:(means[b]-means[default]) for b in PRIOR}
        assert torch.isfinite(free).all() and not shifts[default].any()
        yield group,old,default,run,shifts
def changed(col,r,shift,orig):
    if orig:return col
    return (col.double()+r[:,None]*shift).float().contiguous()
def src(n,group,old,default,S,f,s,d,w,use,run,shifts,ref):
    data={b:[] for b in PRIOR};gap=0.
    for j,item in enumerate(S[0]):
        i=j%3;v=f.params[3][i].contiguous()
        col=run(v);r=E.rho(d,d[:,i],w,use)
        gap=max(gap,float(r[s[:,i]].abs().max()))
        for b in PRIOR:
            bias=shifts[b];delta=r[:,None]*bias
            gap=max(gap,float(delta[s[:,i]].abs().max()))
            x=changed(col,r.masked_fill(s[:,i],0.),bias,b==default)
            assert torch.equal(x[s[:,i]],col[s[:,i]])
            image=M.op(item,x.clamp(0.,1.),False)
            data[b].append(R.digest(image))
    assert gap<1.e-5,(n,group,gap)
    out={}
    for b in PRIOR:
        hashes=".".join(data[b]);assert hashes==ref[old]["sourceHash"],(n,group,b)
        out[b]=dict(scan=n,method=group+b,reference=old,gap=gap,sourceHash=hashes)
    return out
def allviews(n,g):
    path,refs,prior=previous(n,g)
    f,S,c0,dirs,v,meta=J.inputs(n,g)
    d=fn.normalize(dirs.double(),dim=-1);s=v>0.
    choices,w,use,info=setup(d,s,c0)
    meta=dict(meta,design=info)
    views=list(P.cameras(n))[3:];assert [k for k,_,_ in views]==list(P.Cal.ALL)
    for group,old,default,run,shifts in families(path,f,d,s,c0,w,use,choices):
        logs=src(n,group,old,default,S,f,s,d,w,use,run,shifts,refs)
        for idx,cam,ext in views:
            view=R.P.View("score",cam,ext,1200,1600,"readout",-1);c=Q.center(view)
            col=run(c);q=fn.normalize(fn.normalize(c[None]-f.geo["xyz"],dim=1).double(),dim=-1)
            r=E.rho(d,q,w,use)
            for key in PRIOR:
                x=changed(col,r,shifts[key],key==default)
                assert torch.isfinite(x).all()
                with M.strict():a=R.render(Q.uniform(f.geo,x),view)
                sig={k:V.msha(a[k]) for k in ("alpha","z","id","rgb")}
                z=dict(scan=n,method=group+key,camera=idx,color=V.msha(x),**sig)
                keys=("id","alpha","z","rgb","color") if key==default else ("id","alpha","z")
                assert all(z[k]==prior[old,idx][k] for k in keys),(n,idx,group,key)
                z.update(rmean=float(r[use].mean()),rmax=float(r.abs().max()),color_mae=float((x-col).abs().mean()),
                     one=float(r[(s.sum(1)==1)&use].mean()),two=float(r[(s.sum(1)==2)&use].mean()),three=float(r[(s.sum(1)==3)&use].mean()))
                yield logs[key],meta,z,a,cam,ext
def request(t,n,g,h):
    return dict(tag=t,scan=n,gpu=g,algebra=h,**proof())
@torch.no_grad()
def seal(t,n,g,h):
    p=folder(t,n,"pred");req=request(t,n,g,h);st=R.now()
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);train=[];rows=[]
        for s,z,w,a,_,_ in allviews(n,g):
            if len(rows)%125<5:
                train.append(s)
                print("PR_SOURCE",n,s["method"],round(s["gap"],5),s["reference"],flush=True)
            rows.append(w)
        assert len(rows)==25*len(NAMES) and [r["method"] for r in train]==list(NAMES)
        rec.table(p/"source.csv",train);rec.table(p/"predictions.csv",rows);rec.put(p/"inputs.json",z)
        rec.seal(p,req,[p/y for y in ("request.json","source.csv","predictions.csv","inputs.json")],
            peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(p,req)
    print("PR_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,h):
    algebra_check(t,h);pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=folder(t,n,"pred");rec.verify(p,request(t,n,g,h))
            pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=home(t)/"lock";req=dict(tag=t,pins=pins,algebra=h,**proof())
    rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("PR_LOCK",rec.sha(p/"verified.json"),flush=True)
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
