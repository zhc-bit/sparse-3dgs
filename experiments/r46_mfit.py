"""46M1. Fixed K5 geometry. Train source-only angular variants under the same visibility operators."""
from . import r46_mnormal as T,r46_hull as P,r41_triplet as k
from .r46_hull import B,D,M,Q,R,V,rec,io,Path,sh,np,torch,gc,argparse,os,table,DEV,INDEX
from .r46_mnormal import C,NAMES,fn
from unittest.mock import patch
import math
ROOT=rec.checked(rec.base(46)/"results/46M1-normal")
def home(t):
    assert t.isalnum() and __debug__
    return rec.checked(ROOT/t)
def folder(t,n,phase):
    assert n in DEV and phase in ("pred","read")
    return home(t)/phase/f"scan{n}"
def proof():
    files=(__file__,T.__file__,C.__file__,C.la.__file__,M.A.__file__,M.Rows.__file__,M.U.__file__,k.__file__,M.A.eq.__file__)
    return dict(methods=list(NAMES),parent=P.SRC,code={**P.code(),**{Path(x).name:rec.sha(Path(x).resolve()) for x in files}})
def algebra(t):
    out=home(t)/"algebra";req=proof();r=T.test();assert len(r)==24
    rec.table(out/"checks.csv",r);rec.seal(out,req,[out/"checks.csv"]);rec.verify(out,req)
    print("M_ALGEBRA",rec.sha(out/"verified.json"),max(max(x["source"],x["novel"]) for x in r),flush=True)
def algebra_check(t,h):
    p=home(t)/"algebra";rec.match(p/"verified.json",h);rec.verify(p,proof())
def inputs(n,g):
    f,model=B.get(n,g,"time1",P.SRC,"K")
    read=lambda s:D.artifact(n,"K",model,s)
    source=rec.read(read("complete.json"));name,trip,meta=k.read_inputs(read("triplet.json"))
    assert meta["aperture"]=="rectified" and source["video"]==0
    rgb=M.A.eq.lowres(n,"Native",source)
    assert k.rawsha(rgb)==source["inputs"]["rgb"]
    with np.load(read("median.npz"),allow_pickle=False) as a:
        data=dict(K=a["K"],E=a["E"],z=a["z"],rgb=rgb)
    assert np.array_equal(data["E"],trip[1])
    c0=M.A.T(rgb).reshape(-1,3)/255.;v=f.geo
    base=(v["xyz"],v["quat"],v["scale"],c0,v["axis"][:,1:].contiguous())
    obj=M.A.mix.make(base,v["reference"],v["axis"].T.contiguous(),c0)
    with patch.object(M.A.eq,"gettrip",lambda i,b:trip):bank=M.A.images(n,"Native",data)
    S,cost=M.cache(bank,obj,M.Rows.load())
    centres=M.centres(S,v["xyz"]);assert torch.equal(centres,f.params[3])
    dirs,mass=C.opt.source_mapping(S)
    assert torch.equal(C.support(mass),((f.params[2].long()&0xffffffff)>>24).byte())
    assert torch.isfinite(mass).all() and mass.shape==(1016064,3)
    z=dict(geo=model["geometry"],source=meta["manifest"],rgb=k.rawsha(rgb),field=model["files"]["field.json"]["sha"],
         rows=cost,support=R.digest(mass),directions=R.digest(dirs),adjoint=S[3],hidden=int((mass.sum(1)==0).sum()))
    return f,S,c0,dirs,mass,z
def gradient(S,c,tail):
    out=tail.new_zeros(tail.shape);g=torch.zeros_like(c)
    for i,item in enumerate(S[0]):
        col=c+tail[:,i%3];r=item["weight"]*M.op(item,col.contiguous(),True)
        g+=r;out[:,i%3]+=r
    return g,out
def uncentered(f,S,c0,dirs,v,model,accel):
    d=fn.normalize(dirs.double(),dim=-1)
    ic=model=="IC";norm=ic or model=="Spectrum";anchor=model=="Anchor"
    v=v.double();mass=v.sum(1,keepdim=True)
    scale=mass.masked_fill(mass==0.,1.) if norm else torch.ones_like(mass)
    w=v/scale
    H,e=T.system(d,w,ic)
    prior=c0 if anchor else torch.where(mass>0.,torch.zeros_like(c0),c0)
    y=torch.zeros_like(d);x=y
    for step in range(1,25):
        _,r=gradient(S,prior,y.float())
        b=w[:,:,None]*y-r.double()/scale[:,:,None]
        look=H@b
        mu=(step-1.)/(step+2.) if accel else 0.
        y=look+mu*(look-x);x=look
        if step!=24 and not (ic and not accel and step in (1,4)):continue
        name=model+("Acc" if accel else "")+str(step)
        alpha,drift=T.pack(d,w,b,x+prior[:,None],prior.double(),ic)
        assert torch.isfinite(alpha).all() and float(alpha.masked_fill((w>0)[...,None],0.).abs().max())<1.e-7
        alpha=alpha.masked_fill((w==0)[...,None],0.)
        def run(c,alpha=alpha):
            q=fn.normalize(c[None]-f.geo["xyz"],dim=1)
            return T.target(d,fn.normalize(q.double(),dim=-1),alpha,prior.double(),ic).float().contiguous()
        yield name,run,x.float()+prior[:,None],e,drift,0.
def centered(f,S,c0,dirs,v,clip,accel):
    arrays,inv=C.prepare(dirs,v)
    denom=(S[1]+C.LAMBDA)[:,None]
    c=c0.clone();y=c.clone();oldf=c0.new_zeros(len(c0),3,3);extrap=oldf
    for step in range(1,25):
        g=C.LAMBDA*(y-c0)
        r=torch.zeros_like(extrap)
        for j,m in enumerate(S[0]):
            dx=m["weight"]*M.op(m,y+extrap[:,j%3],True)
            g+=dx;r[:,j%3]+=dx
        new=y-g/denom
        if clip:new=new.clamp(0.,1.)
        mu=(step-1.)/(step+2.) if accel else 0.
        y=new+mu*(new-c);c=new
        nxt,b=C.la.advance(arrays,extrap,r);extrap=nxt+mu*(nxt-oldf);oldf=nxt
        if step!=24 and not (accel and step in (1,4)):continue
        name=("K" if accel else "Bound" if clip else "Center")+str(step)
        param,diag=C.pack(dirs,v,b,c,oldf)
        dc,bank,off,sources=f.params
        assert torch.equal(((off.long()&0xffffffff)>>24).byte(),param["code"])
        same=0.;items=[]
        for group in (3,5,6,7):
            ix=param["code"]==group
            a=param["coef"][ix,:M.Z.size(group,3)].reshape(-1,3)
            items.append(a)
        packed=torch.cat(items).contiguous()
        assert bank.shape==packed.shape
        if name=="K24":same=max(float((param["dc"]-dc).abs().max()),float((packed-bank).abs().max()))
        run=M.U.runner(M.U.load(),f.geo["xyz"],(param["dc"],packed,off,sources))
        yield name,run,c[:,None]+oldf,inv,diag["recovery_error"],same
def fits(f,S,c0,dirs,mass):
    yield "Base",f.run,None,0.,0.,0.
    for key,mom in (("IC",False),("IC",True),("Spectrum",False),("Global",False),("Anchor",False)):
        yield from uncentered(f,S,c0,dirs,mass,key,mom)
    for clip,accel in ((False,False),(True,False),(True,True)):
        yield from centered(f,S,c0,dirs,mass,clip,accel)
def source_quality(n,name,S,f,run,pred,inv,drift,diff):
    x=torch.stack([run(z.contiguous()) for z in f.params[-1]],dim=1)
    assert x.shape==(1016064,3,3) and torch.isfinite(x).all()
    v=C.opt.source_mapping(S)[1]
    gap=0. if pred is None else float(abs(pred-x)[v>0].max())
    assert gap<.0005,(name,gap)
    ms=[];unc=[];over=[];src=[]
    for j,i in enumerate(S[0]):
        col=x[:,j%3].contiguous();z=M.op(i,col,False);c=M.op(i,col.clamp(0.,1.),False)
        err=(c-i["y"]).double();ms.append(float(err.square().mean()))
        unc.append(float((z-i["y"]).double().square().mean()))
        over.append(float(((col>1)|(col<0)).float().mean()))
        src.append(R.digest(c))
    return dict(scan=n,method=name,before=-10.*math.log10(sum(unc)/6.),deployed=-10.*math.log10(sum(ms)/6.),
       meanFull=sum(-10.*math.log10(y)/3. for y in ms[:3]),clip=sum(over)/6.,rangeMax=float(x.abs().max()),
       inv=inv,drift=drift,roundtrip=gap,filediff=diff,sourceHash=".".join(src))
def allviews(n,g):
    f,S,c0,d,v,meta=inputs(n,g);geometry={};views=list(P.cameras(n))[3:]
    assert [z[0] for z in views]==list(P.Cal.ALL)
    for key,(name,run,pred,inv,drift,diff) in enumerate(fits(f,S,c0,d,v)):
        assert name==NAMES[key]
        src=source_quality(n,name,S,f,run,pred,inv,drift,diff)
        for idx,cam,e in views:
            view=R.P.View("score",cam,e,1200,1600,"readout",-1);c=Q.center(view)
            x=run(c);assert torch.isfinite(x).all()
            with M.strict():a=R.render(Q.uniform(f.geo,x),view)
            shape={k:V.msha(a[k]) for k in ("alpha","z","id")}
            assert geometry.setdefault(idx,shape)==shape
            digest=dict(scan=n,camera=idx,method=name,rgb=V.msha(a["rgb"]),color=V.msha(x),**shape)
            yield src,meta,digest,a,cam,e
def request(t,n,g,h):
    return dict(tag=t,scan=n,gpu=g,algebra=h,**proof())
@torch.no_grad()
def seal(t,n,g,h):
    p=folder(t,n,"pred");req=request(t,n,g,h);st=R.now()
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);train=[];rows=[]
        for s,z,w,a,_,_ in allviews(n,g):
            if len(rows)%25==0:
                train.append(s)
                print("M_SOURCE",n,s["method"],round(s["deployed"],5),s["roundtrip"],flush=True)
            rows.append(w)
        assert len(rows)==25*len(NAMES) and [r["method"] for r in train]==list(NAMES)
        rec.table(p/"source.csv",train);rec.table(p/"predictions.csv",rows);rec.put(p/"inputs.json",z)
        rec.seal(p,req,[p/y for y in ("request.json","source.csv","predictions.csv","inputs.json")],
            peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(p,req)
    print("M_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,h):
    algebra_check(t,h);pins={}
    for g,ns in D.W.PART.items():
        for n in ns:
            p=folder(t,n,"pred");rec.verify(p,request(t,n,g,h))
            pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=home(t)/"lock";req=dict(tag=t,pins=pins,algebra=h,**proof())
    rec.put(p/"request.json",req);rec.seal(p,req,[p/"request.json"]);rec.verify(p,req)
    print("M_LOCK",rec.sha(p/"verified.json"),flush=True)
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
