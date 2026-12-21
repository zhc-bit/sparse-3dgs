"""46M4b. Seal exact supported states at every checkpoint. Compare source and novel-view renderings of both starts."""
from . import r46_factorfit as F,r46_stepscheck as A
from .r46_factorfit import J,L,D3,E,B,P,Q,D,M,R,V,T,C,fn,io,Path,rec,torch,np,gc,argparse,os,DEV,table
from .r46_stepscheck import NAMES,INIT,MODES,STEPS
import math
PREV="845fd72e7b8f0ba257a27c9c14b4b4091203af8d9cb9b6955b185e153592efe4"
ROOT=rec.checked(rec.base(46)/"results/46M4-steps")
def home(t):
    assert t.isalnum() and __debug__
    return rec.checked(ROOT/t)
def folder(t,n,phase):
    assert n in DEV and phase in ("pred","read")
    return home(t)/phase/f"scan{n}"
def proof():
    return dict(methods=NAMES,previous=PREV,points=list(STEPS),code={**F.proof()["code"],
         **{Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,F.__file__,A.__file__)}})
def algebra(t):
    p=home(t)/"algebra";v=A.test();q=proof()
    assert len(v)==12;rec.table(p/"checks.csv",v)
    rec.seal(p,q,[p/"checks.csv"]);rec.verify(p,q)
    print("STEPS_TEST",rec.sha(p/"verified.json"),max(max(x["source"],x["off"],x["difference"]) for x in v),flush=True)
def algebra_check(t,h):
    p=home(t)/"algebra";rec.match(p/"verified.json",h);rec.verify(p,proof())
def previous(n,g):
    root=F.home("trial1")/"lock";rec.match(root/"verified.json",PREV)
    q=rec.verify(root)["request"];assert q==dict(tag="trial1",pins=q["pins"],algebra=q["algebra"],**F.proof())
    p=F.folder("trial1",n,"pred");rec.match(p/"verified.json",q["pins"][str(n)])
    rec.verify(p,F.request("trial1",n,g,q["algebra"]))
    (path,_,_),_,_=F.historical(n,g)
    train={v["method"]:v for v in table(p/"source.csv")}
    rows={(r["method"],int(r["camera"])):r for r in table(p/"predictions.csv")}
    old={"KFree":"KFree"}
    states={}
    for m in MODES:
        for j in INIT:
            name=m+j+"24";method=m+"Point"+("Point" if j=="P" else "Zero")
            old[name]=method
            states[name]=J.state(path,"Anchor24") if method=="GPointPoint" else F.initfile(p,method)
    return old,states,train,rows
def rms(a):return float(a.double().square().mean().sqrt())
def weighted(a,v):
    return float(((a.double().square().mean(2)*v).sum()/v.double().sum()).sqrt())
def savepoint(p,name,active,a):
    assert a.dtype==torch.float64 and a.shape==(*active.shape,3) and torch.isfinite(a).all()
    q=a[active].contiguous();assert not a[~active].any()
    with rec.produce(p/(name+".npz")) as f:np.savez(f,supported=q.cpu().numpy())
    return R.digest(a)
def pull(p,name,active,states):
    with np.load(states[name] if name in states else p/(name+".npz"),allow_pickle=False) as f:
        if name in states:
            assert f.files==["alpha"];a=torch.from_numpy(f["alpha"]).to(active.device)
        else:
            assert f.files==["supported"]
            q=torch.from_numpy(f["supported"]).to(active.device)
            assert q.dtype==torch.float64 and q.shape==(int(active.sum()),3)
            a=torch.zeros((*active.shape,3),device=active.device,dtype=q.dtype);a[active]=q
    assert a.shape==(*active.shape,3) and a.dtype==torch.float64 and torch.isfinite(a).all() and not a[~active].any()
    return a
def difference(p,name,active,states,raw=None):
    old=pull(p,name,active,states).contiguous()
    assert old.dtype==torch.float64
    target=p/(name+"-delta.npz")
    if raw is not None:
        assert raw.shape==old.shape and raw.dtype==old.dtype and torch.isfinite(raw).all()
        x=raw.contiguous().view(torch.int64).reshape(-1)
        y=old.view(torch.int64).reshape(-1)
        k=torch.nonzero(x!=y).reshape(-1)
        gap=float((raw-old).abs().max())
        print("STEPS_RESIDUAL",p.name,name,len(k),gap,R.digest(raw),R.digest(old),flush=True)
        assert len(k)<=32 and gap<=1.e-9 and torch.equal(raw[~active],old[~active])
        with rec.produce(target) as fp:
            np.savez(fp,before=y[k].cpu().numpy(),after=x[k].cpu().numpy(),offset=k.cpu().numpy(),
                previous=np.asarray(R.digest(old)),fresh=np.asarray(R.digest(raw)))
    with np.load(target,allow_pickle=False) as a:
        assert set(a.files)=={"before","after","offset","previous","fresh"}
        assert str(a["previous"])==R.digest(old)
        b,c,k=[torch.from_numpy(a[key]).to(old.device) for key in ("before","after","offset")]
        assert b.shape==c.shape==k.shape and b.ndim==1 and len(k)<=32
        assert all(u.dtype==torch.int64 for u in (b,c,k))
        assert bool((k[1:]>k[:-1]).all()) and bool(((k>=0)&(k<old.numel())).all())
        assert bool((b!=c).all())
        out=old.clone();y=out.view(torch.int64).reshape(-1)
        assert torch.equal(b,y[k]);y[k]=c
        assert torch.isfinite(out).all() and float((out-old).abs().max())<=1.e-9
        assert torch.equal(out[~active],old[~active]) and str(a["fresh"])==R.digest(out)
    return out
def trajectory(S,d,v,prior,active,p,states,m,read):
    if not read:
        w,s,H,e=D3.operator(d,v.double(),m)
        zero=torch.where(active.any(1,keepdim=True),torch.zeros_like(prior),prior)
        y=[torch.zeros_like(d),(zero.double()-prior.double())[:,None].expand_as(d).contiguous()]
    for i in range(1,max(STEPS)+1):
        pair=[]
        if i not in STEPS and read:continue
        for j,key in enumerate(INIT):
            name=m+key+str(i);x=None;drift=update=inv=0.
            if not read:
                _,r=J.gradient(S,prior,y[j].float())
                u,b=D3.step(w,s,H,y[j],r)
                if i in STEPS:
                    update=weighted(u-y[j],v);x=u.float()+prior[:,None];inv=e
                    alpha,drift=T.pack(d,w,b,u+prior[:,None],prior.double(),False)
                    assert float(alpha[~active].abs().max())<1.e-7 if bool((~active).any()) else True
                    alpha=alpha.masked_fill((~active)[...,None],0.)
                    check=R.digest(alpha) if name in states else savepoint(p,name,active,alpha)
                y[j]=u
            if i not in STEPS:continue
            a=difference(p,name,active,states,None if read else alpha) if i==24 else pull(p,name,active,states)
            if not read:assert check==R.digest(a),(name,"state mismatch")
            pair.append((name,a,x,inv,drift,update))
        if pair:yield i,pair
def compare(S,f,v,first,second):
    a,b=[torch.stack([run(c.contiguous()) for c in f.params[-1]],dim=1) for run in (first,second)]
    directions=weighted(a.double()-b.double(),v);train=[0.,0.]
    for j,z in enumerate(S[0]):
        u=a[:,j%3].contiguous();w=b[:,j%3].contiguous()
        for k in range(2):
            if k:u,w=u.clamp(0.,1.),w.clamp(0.,1.)
            h=M.op(z,u,False).double()-M.op(z,w,False).double()
            train[k]+=float(h.square().mean())/6.
    return dict(directionRMS=directions,rawRMS=math.sqrt(train[0]),trainRMS=math.sqrt(train[1]))
def allviews(n,g,p,read=False):
    old,states,history,rows=previous(n,g)
    f,S,c0,dirs,v,meta=J.inputs(n,g);d=fn.normalize(dirs.double(),dim=-1);s=v>0.
    views=list(P.cameras(n))[3:];assert [k for k,_,_ in views]==list(P.Cal.ALL)
    meta=dict(**meta,active=int(s.sum()),indices=R.digest(s))
    def variants():
        yield "K",0,[("KFree",None,None,0.,0.,0.)]
        for m in MODES:
            for i,pair in trajectory(S,d,v,c0,s,p,states,m,read):yield m,i,pair
    for m,i,pair in variants():
        def make(a):
            if a is None:return f.run
            def run(c):
                q=fn.normalize(c[None]-f.geo["xyz"],dim=1)
                return T.target(d,fn.normalize(q.double(),dim=-1),a,c0.double(),False).float().contiguous()
            return run
        runs=[make(z[1]) for z in pair]
        gap=compare(S,f,v,*runs) if i else dict(directionRMS=0.,rawRMS=0.,trainRMS=0.)
        refRGB={}
        for j,(name,a,x,inv,drift,update) in enumerate(pair):
            ext=J.source_quality(n,name,S,f,runs[j],x,inv,drift,0.)
            state=R.digest(a) if i else "K5"
            if name in old:
                ref=history[old[name]]
                assert ext["sourceHash"]==ref["sourceHash"],(n,name)
                if i:
                    assert i==24 and ref["state"]==R.digest(pull(p,name,s,states))
                else:assert state==ref["state"]
            train=dict(**ext,norm=m,steps=i,initial=INIT[j] if i else "K",update=update,state=state,**gap)
            for idx,cam,pose in views:
                view=R.P.View("score",cam,pose,1200,1600,"readout",-1)
                col=runs[j](Q.center(view));assert torch.isfinite(col).all()
                with M.strict():out=R.render(Q.uniform(f.geo,col),view)
                diff=0.
                if i:
                    if j==0:refRGB[idx]=out["rgb"].clone()
                    else:diff=rms(out["rgb"].double()-refRGB.pop(idx).double())
                sig={key:V.msha(out[key]) for key in ("alpha","z","id","rgb")}
                row=dict(scan=n,method=name,camera=idx,color=V.msha(col),pairRMS=diff,**sig)
                ref=rows[old.get(name,"KFree"),idx]
                keys=("id","alpha","z","rgb","color") if name in old else ("id","alpha","z")
                assert all(row[key]==ref[key] for key in keys),(n,name,idx)
                yield train,meta,row,out,cam,pose
        assert not refRGB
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
                print("STEPS_SOURCE",n,s["method"],round(s["deployed"],5),round(s["update"],7),flush=True)
            rows.append(w)
        assert len(rows)==25*len(NAMES) and [r["method"] for r in train]==list(NAMES)
        rec.table(p/"source.csv",train);rec.table(p/"predictions.csv",rows);rec.put(p/"inputs.json",z)
        files=[p/y for y in ("request.json","source.csv","predictions.csv","inputs.json")]
        files.extend(p/(m+c+str(i)+".npz") for m in MODES for i in STEPS if i!=24 for c in INIT)
        files.extend(p/(m+c+"24-delta.npz") for m in MODES for c in INIT)
        rec.seal(p,req,files,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(p,req)
    print("STEPS_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,h):
    algebra_check(t,h);pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=folder(t,n,"pred");rec.verify(p,request(t,n,g,h))
            pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=home(t)/"lock";req=dict(tag=t,pins=pins,algebra=h,**proof())
    rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("STEPS_LOCK",rec.sha(p/"verified.json"),flush=True)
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
