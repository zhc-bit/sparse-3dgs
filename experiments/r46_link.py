"""46N1. Three-source final position update, analytically coupled across matched charts.
Uses signed cached K front end and R movement only. No target poses, masks or scans are loaded.
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES","")
from . import r46_linkeq as E,r46_zerostep as H,r46_rowengine as M,r46_pairlock as D
from . import r46_riskfixed as Risk,r39_measure as S,r33_challenge as F,r33_refit as C,r34_photo as L
from .r46_zerostep import rec,Path,G,P,np,torch,k,patch,SPLIT,GPU,time,gc,argparse
from contextlib import ExitStack
from .r46_linkeq import METHODS
import itertools,csv,math
SRC="f296bb72300338de2dcdb83c67d2dd9960682eb8fd13fa8ba77d8ef705acfb21"
ROOT=rec.checked(rec.base(46)/"results/46N1-tie")
PRODUCT=(*M.PRODUCT,"median.npz","surface.ply")
SIX=(24,37,40,106)
def home(tag):
    assert tag.isalnum() and __debug__
    return rec.checked(ROOT/tag)
def folder(tag,n):
    assert n in SIX
    return home(tag)/"pred"/f"scan{n}"
def code():
    files=(__file__,E.__file__,H.__file__,G.__file__,P.__file__,M.__file__,D.__file__,Risk.__file__,S.__file__,C.__file__,F.__file__,L.__file__,k.__file__)
    return {Path(p).name:rec.sha(Path(p)) for p in files}
def design():
    return dict(methods=list(METHODS),base=SRC,code=code(),size=49,width=7,edge_mm=14.,scale=.5,
        smooth=1.5,prior=.004,pcg=128,bound=12.,version=torch.__version__)
def algebra(t):
    torch.set_num_threads(2)
    r=E.tests();p=home(t)/"test";q=design()
    rec.table(p/"test.csv",r);rec.seal(p,q,[p/"test.csv"]);rec.verify(p,q)
    print("N_ALGEBRA",rec.sha(p/"verified.json"),torch.__version__,r[0]["jac"],flush=True)
def checked(t,h):
    p=home(t)/"test";rec.match(p/"verified.json",h);rec.verify(p,design())
def setup():
    G.setup()
    k.precise()
    k.reset39()
    assert not torch.backends.cuda.matmul.allow_tf32
def initial(n):
    assert n in SPLIT[GPU]
    w=P.load(n)
    root,v=H.prior(n)
    with np.load(root/"output.npz",allow_pickle=False) as f:
        a={i:f[i] for i in ("z","rgb")}
    for r,u in a.items():assert k.rawsha(u)==v[r]
    old=D.locked("time1",SRC)[str(n)]["R"]
    name,trip,meta=k.read_inputs(D.artifact(n,"R",old,"triplet.json"))
    assert name==f"scan{n}" and meta["aperture"]=="rectified" and old["gpu"]==GPU
    assert all(x.shape==(1200,1600,3) for x in trip[2]) and np.array_equal(w["E"],trip[1])
    with np.load(D.artifact(n,"R",old,"median.npz"),allow_pickle=False) as f:
        for y in ("K","E"):assert np.array_equal(f[y],w[y])
    return w,a,trip,old,dict(source=meta["manifest"],front=P.PINS[str(n)],move=rec.sha(root/"verified.json"),
        z=v["z"],rgb=v["rgb"],model=old["files"]["field.json"]["sha"])
def matches(w,a,trip):
    z=k.T(a["z"]);K=k.T(trip[0]);im=k.T(np.stack(trip[2]))/255.
    bank={(i,j):S.sweep(0,w,K,im,z,i,j,49,7) for i,j in itertools.permutations(range(3),2)}
    for i,j in bank:S.cycle(z,bank,i,j)
    p=S.stack_33(w,bank)
    return bank,p
def links(w,z,bank,p):
    # Reuse original subpixel candidate coordinates. Derivatives are evaluated in the receiving chart.
    h,b=z.shape[-2:];size=h*b;K=k.T(w["K"])
    allidx=[];allv=[];stats=[]
    for (i,j),v in bank.items():
        admit=v["cycle"]&p["cycle_valid"][i]
        iloc=torch.nonzero(admit.flatten()).flatten()
        q=v["q"][admit].double();d=v["d"][admit].double();t=v["t"][admit].double()
        u=F.grid_33(w,K,z,i,j)[0][admit].double()
        safe=(q>=0.).all(1)&(q[:,0]<b-1)&(q[:,1]<h-1)&(t>0.)
        old=len(t)
        q,t,u,d,iloc=[x[safe] for x in (q,t,u,d,iloc)]
        ix,B,Bx,By=E.shape(q,h,b)
        values=z[j].reshape(-1)[ix].double()
        ok=(values.min(1).values>0.)&((values.max(1).values-values.min(1).values)<=.014)
        J=E.slope(q,t,u,values,Bx,By)
        target=1000.*(t-(B*values).sum(1))
        assert (v["gap"][admit][safe].double()-target).abs().masked_select(ok).abs().max()<.005
        idx=torch.cat([(i*size+iloc)[:,None],j*size+ix],1)
        allidx.append(idx[ok])
        allv.append(torch.cat([B,J[:,None],u[:,2:],d[:,None],target[:,None],q,t[:,None],u],1)[ok])
        stats.append(dict(i=i,j=j,cycles=int(v["cycle"].sum()),support=old,inside=len(t),accepted=int(ok.sum()),
              jmean=float(J[ok].mean()),slope=float((J-u[:,2]).abs()[ok].mean()),negative=int(((J<0.)&ok).sum())))
    ids=torch.cat(allidx);x=torch.cat(allv)
    assert torch.isfinite(x).all() and x.shape==(len(ids),14)
    obj=E.Edge(z.numel(),ids,x[:,:4],x[:,4],x[:,5],x[:,6],x[:,7],p["cycle"])
    return obj,stats,(x[:,8:10],x[:,10],x[:,11:14])
def update(n,z,w,p,op,method):
    assert method in METHODS[1:]
    op.init(method)
    tex=k.T(w["rgb"]).permute(0,3,1,2)/255.
    edges=[(j,b.double()) for j,b,_ in C.coeff32(tex,z,1,False)]
    weight=p["cycle_valid"].double()
    diag=.004+weight
    rhs=p["cycle"].double()*weight+op.rhs.reshape_as(z)
    h=diag+op.diag.reshape_as(z)
    for ax,b in edges:h=h+1.5*(b+b.roll(-1,ax))
    def A(x):
        out=diag*x
        for ax,b in edges:
            diff=1.5*b*(x-x.roll(1,ax))
            out=out+(diff-diff.roll(-1,ax))
        return out+op.system(x).reshape_as(x)
    history=[];u,e=C.pcg(rhs,h,A,128,history)
    assert torch.isfinite(u).all() and abs(float((A(u)-rhs).norm()/rhs.norm())-e)<1.e-8 and e<.004,(method,e)
    trace=[dict(scan=n,model=method,iteration=i,residual=l) for i,l in history]
    return z+.001*u.clamp(-12.,12.).float(),trace,int((u.abs()>12.).sum())
def diagnostic(z,z1,op,geom):
    q,t,Lc=geom
    h,w=z.shape[-2:]
    u=(z1.double()-z.double())*1000.
    # Compare every solution using the same full Jacobian, and also reproject actual updated coordinates.
    err=op.init("Joint").residual(u)
    y,r=E.project(q,t,Lc,u.flatten()[op.idx[:,0]]-op.shift)
    valid=(y>=0.).all(1)&(y[:,0]<w-1)&(y[:,1]<h-1)&(r>0.)
    ids,b,_,_=E.shape(y[valid],h,w)
    target_idx=(op.idx[valid,1]//(w*h))*w*h
    true=1000.*(r[valid]-(b*z1.flatten()[ids+target_idx[:,None]].double()).sum(1))
    return dict(delta=float(u.abs().mean()),limit=int((u.abs()>=11.999).sum()),linear=float(err.abs().mean()),
        real=float(true.abs().mean()),p95=float(true.abs().quantile(.95)),above=int((true.abs()>1.5).sum()),
        outside=int((~valid).sum()),points=len(err),linearization=float((true-err[valid]).abs().mean()))
def req(t,n,g,h):
    return dict(scan=n,gpu=g,tag=t,algebra=h,initial=H.LOCK[str(n)],front=P.PINS[str(n)],**design())
def now():
    torch.cuda.synchronize()
    return time.monotonic()
def construct(t,n,method,d,w,a,trip,old,p,new,y,mask,counts,trace):
    assert method in METHODS and torch.isfinite(new).all() and new.min()>.01
    d.mkdir(exist_ok=True,parents=True)
    before=now()
    def measured(num,init,K,im,z):
        assert num==0 and init is w and torch.equal(k.T(a["z"]),z)
        return p
    def solved(num,init,orig,pr,tr):
        assert num==0 and init is w and orig is a and pr is p
        tr.extend(trace)
        return new,y,mask,counts
    stages=[]
    with patch.object(k,"measure39",measured),patch.object(k,"refine39",solved),M.trajectory(stages.append),Risk.activate() as rd:
        field,_,checks=k.surface(trip,w,a,d)
    assert len(rd)==1 and field["degree"]==3 and field["count"]==1016064
    rec.put(d/"risk.json",rd[0])
    mesh=M.grid(d,w);elapsed=now()-before
    assert mesh["sha"]==rec.sha(d/"surface.ply")
    files={key:rec.sha(d/key) for key in PRODUCT}
    if method=="Base":
        dif=[key for key in PRODUCT if files[key]!=old["files"][key]["sha"]]
        assert not dif,(n,dif,"K13-R replay")
    row=dict(scan=n,method=method,vertices=mesh["vertices"],faces=mesh["faces"],position=G.digest(new),
             target=G.digest(y),mask=G.digest(mask),risk=rd[0]["final"],geometry=field["geometry"],seconds=elapsed)
    rec.put(d/"result.json",dict(**row,product=files,stages=stages,tests=checks))
    return row
@torch.no_grad()
def predict(t,n,h):
    root=folder(t,n);r=req(t,n,GPU,h)
    if not (root/"verified.json").exists():
        rec.put(root/"request.json",r)
        st=now();w,a,trip,old,desc=initial(n)
        z=k.T(a["z"]);steps=[];rows=[];edges=[];start=now()
        bank,p=matches(w,a,trip)
        base,y,mask,counts=S.refine39(0,w,a,p,steps);measure=now()-start
        stamp={key:G.digest(v) for key,v in p.items()}
        start=now();op,edges,geom=links(w,z,bank,p);del bank
        secs=now()-start
        rec.table(root/"links.csv",edges)
        rec.put(root/"input.json",dict(**desc,measure=measure,link_seconds=secs,observed=stamp,counts=counts,
            row_hash=G.digest(op.idx),weights=G.digest(op.w),torch=torch.__version__))
        print("N_LINKS",n,len(op.idx),int(p["cycle_valid"].sum()),flush=True)
        for method in METHODS:
            start=now()
            if method=="Base":new,trace,tails=base,steps,-1
            else:new,trace,tails=update(n,z,w,p,op,method)
            elapsed=now()-start
            aux=diagnostic(z,new,op,geom)
            row=construct(t,n,method,root/method,w,a,trip,old,p,new,y,mask,counts,trace)
            row.update(**aux,pcg_time=elapsed,iterations=trace[-1]["iteration"],residual=trace[-1]["residual"],truncated=tails)
            rows.append(row);rec.match(root/method/"field.json",rec.read(root/method/"result.json")["product"]["field.json"])
            print("N_PRODUCT",n,method,round(row["real"],6),round(row["linear"],6),round(elapsed,4),flush=True)
        assert len({x["mask"] for x in rows})==len({x["target"] for x in rows})==1
        rec.table(root/"fit.csv",rows)
        out=[root/s for s in ("request.json","input.json","links.csv","fit.csv")]
        for m in METHODS:
            out+=[root/m/v for v in (*PRODUCT,"solver.csv","result.json","risk.json","profile.json")]
        rec.seal(root,r,out,elapsed=now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(root,r)
    print("N_PRED",n,rec.sha(root/"verified.json"),flush=True)
def freeze(t,h):
    checked(t,h)
    pins={}
    for g,ns in SPLIT.items():
        for n in ns:
            d=folder(t,n);rec.verify(d,req(t,n,g,h))
            pins[str(n)]=rec.sha(d/"verified.json")
    assert set(pins)==set(map(str,SIX))
    q=dict(tag=t,pins=pins,algebra=h,**design());p=home(t)/"lock"
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("N_LOCK",rec.sha(p/"verified.json"),flush=True)
def locked(t,h):
    p=home(t)/"lock";rec.match(p/"verified.json",h);q=rec.verify(p)["request"]
    assert q==dict(tag=t,pins=q["pins"],algebra=q["algebra"],**design())
    assert set(q["pins"])==set(map(str,SIX))
    checked(t,q["algebra"])
    return q
def retained(t,n,h):
    q=locked(t,h);d=folder(t,n)
    g=next(g for g,ns in SPLIT.items() if n in ns)
    rec.match(d/"verified.json",q["pins"][str(n)]);v=rec.verify(d,req(t,n,g,q["algebra"]))
    return d,v
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("test","pred","lock"))
    parser.add_argument("tag");parser.add_argument("--gpu",choices=SPLIT);parser.add_argument("--pin")
    args=parser.parse_args();assert __debug__
    if args.mode=="test":algebra(args.tag)
    elif args.mode=="lock":freeze(args.tag,args.pin)
    else:
        assert args.gpu==GPU;checked(args.tag,args.pin);setup()
        for n in SPLIT[GPU]:
            torch.cuda.reset_peak_memory_stats();predict(args.tag,n,args.pin)
            gc.collect();torch.cuda.empty_cache()
