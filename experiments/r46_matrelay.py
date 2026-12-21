"""45G2. Predict relative depth in strictly empty pixels, reserving all external truth for the reader."""
from . import r46_matread as G
from .r46_matread import B,P,M,R,Q,V,D,rec,io,torch,np,Path,argparse,cv2,gc,DEV,os,U,table
from scipy.ndimage import distance_transform_edt,minimum_filter,maximum_filter
import math,time
SEAL="90f02077dc3a640f1c6d4475d24751008d3fbb64f62d57c5f90ce647cb64386a"
HOME=rec.checked(rec.base(45)/"results/45G2-relative")
NAMES=("Nearest","Relay","Wrong","Reverse","Raw","Global","ScaleOnly")
BELTS=("all","close","far","stable","nearest")
def folder(t,phase,n=None):
    assert t.isalnum() and phase in ("test","lock","pred","score")
    if n is not None:assert n in DEV and phase in ("pred","score")
    d=HOME/t/phase
    return rec.checked(d if n is None else d/f"scan{n}")
def proof():
    return dict(g1=SEAL,src={Path(f).name:rec.sha(Path(f)) for f in (G.__file__,U.__file__,U.S.__file__,__file__)},
        models=list(NAMES),parts=list(BELTS),alpha=.9,zrange=.005,radius=32,enable="positive-stencil-all",p=.25)
def select(alpha,z):
    assert alpha.shape==z.shape and z.ndim==2
    valid=(alpha>=.9)&(z>.01)&np.isfinite(z)&np.isfinite(alpha)
    hi=maximum_filter(np.where(valid,z,-1.),size=3,mode="constant",cval=-1.)
    lo=minimum_filter(np.where(valid,z,-1.),size=3,mode="constant",cval=-1.)
    return (lo>0.)&((hi-lo)<=.005)
def first(a,num):
    order=np.argsort(a,kind="stable")
    m=np.zeros(len(a),bool);m[order[:num]]=True
    assert m.sum()==num and (not num or np.max(a[m])<=np.min(a[~m]))
    return m
def summary(x):
    assert x.ndim==3 and x.shape[0]==4
    v=(x>0)&np.isfinite(x)
    good=np.all(v,axis=0)
    logs=np.log(np.where(v,x,1.))
    return logs,np.median(logs,axis=0),good
def calc(alpha,k,match,wrong):
    z=alpha==0.;use=select(alpha,k)
    assert not (z&use).any() and k.shape==match.shape[1:]==wrong.shape[1:]
    pixels=np.flatnonzero(z);count=len(pixels);assert count
    ok=bool(use.any())
    if ok:
        dist,inds=distance_transform_edt(~use,return_indices=True)
        a=(inds[0][z],inds[1][z]);d=dist[z]
        assert use[a].all() and np.all(d>=1.)
        assert np.array_equal(np.rint(d*d).astype("i8"),sum((b-c)**2 for b,c in zip(np.nonzero(z),a)))
        base=np.log(k[a]);center=np.median(np.log(k[use]))
    else:
        a=np.nonzero(z);d=np.full(count,float(k.size));base=np.zeros(count);center=0.
    logs,M,vm=summary(match)
    _,W,vw=summary(wrong)
    j=vm[z]&vm[a]&ok;jw=vw[z]&vw[a]&ok
    delta=M[z]-M[a];other=W[z]-W[a]
    u=logs[:,z]-logs[:,a[0],a[1]]
    disp=np.median(abs(u-np.median(u,axis=0,keepdims=True)),axis=0)
    disp=np.where(j,disp,np.float64(1.e30))
    reliable=use&vm
    bias=np.median(np.log(k[reliable])-M[reliable]) if reliable.any() else 0.
    def exp(x,v):return np.where(v,np.exp(x),0.)
    has=np.full(count,ok,dtype=bool)
    values=dict(Nearest=exp(base,has),Relay=exp(base+delta,j),Wrong=exp(base+other,jw),Reverse=exp(base-delta,j),
        Raw=exp(M[z],vm[z]),Global=exp(M[z]+bias,vm[z]&reliable.any()),ScaleOnly=exp(np.full(count,center),has))
    groups=dict(all=np.ones(count,bool),close=d<=32.,far=d>32.,stable=first(disp,count//4),nearest=first(d,count//4))
    assert list(values)==list(NAMES) and list(groups)==list(BELTS)
    assert np.all(groups["close"]^groups["far"])
    assert groups["stable"].sum()==groups["nearest"].sum()
    assert all(v.shape==(count,) and np.isfinite(v).all() and np.min(v)>=0. for v in values.values())
    for name in ("Relay","Reverse"):
        assert not np.any(values[name][~j])
    extra=dict(pixels=count,anchors=int(use.sum()),good=int(j.sum()),badW=int((~jw).sum()),area=int(reliable.sum()),
        mad=float(np.median(disp[j])) if j.any() else -1.,bias=float(bias),d50=float(np.median(d)),d90=float(np.quantile(d,.90)),
        valid=U.tag(use),ix=U.tag(np.stack(a)),pixelsHash=U.tag(pixels),dist=U.tag(d),madHash=U.tag(disp))
    return values,groups,extra
def unit(t):
    rng=np.random.default_rng(2831);out=[]
    for h,w in [(27,41),(62,69),(65,65),(120,160)]:
        yy,xx=np.indices((h,w),dtype="f8");k=.7+xx*.0007+yy*.0003
        cut=(xx>w*.41)&(yy>h*.2)
        alpha=np.where(cut,0.,1.)
        scales=np.array([.52,.94,1.17,2.65])[:,None,None]
        data=k[None]*scales;flat=np.ones_like(data)*scales
        vals,parts,r=calc(alpha,k,data,flat);true=k[cut]
        e=float(np.abs(vals["Relay"]-true).max())
        assert e<1.e-12 and np.max(abs(vals["Nearest"]-vals["Wrong"]))<1.e-12
        assert np.max(abs(vals["Global"]-true))<1.e-12
        assert np.max(abs(vals["Relay"]*vals["Reverse"]-vals["Nearest"]**2))<1.e-12
        unit,_,_=calc(alpha,k,flat,data)
        assert np.max(abs(unit["Nearest"]-unit["Relay"]))<1.e-12
        invalid=data.copy();bad=cut&(rng.random(k.shape)<.3)
        invalid[0,bad]=0.;invalid[3,bad]=np.inf
        v,_,_=calc(alpha,k,invalid,data)
        assert bad.any() and np.array_equal(v["Relay"]==0.,bad[cut]) and (v["Wrong"]>0).all()
        a,_,q=calc(np.zeros_like(k),k,data,data)
        assert q["anchors"]==0 and (a["Raw"]>0).all()
        for name,x in a.items():
            if name!="Raw":assert not x.any()
        assert np.array_equal(first(np.zeros(32),8),np.arange(32)<8)
        out.append(dict(H=h,W=w,pixels=r["pixels"],error=e,valid=r["anchors"],bad=int(bad.sum()),far=int(parts["far"].sum())))
    p=folder(t,"test");rec.table(p/"unit.csv",out);rec.seal(p,proof(),[p/"unit.csv"]);rec.verify(p,proof())
    print("REL_TEST",rec.sha(p/"verified.json"),len(out),max(x["error"] for x in out),flush=True)
def test(t,h):
    p=folder(t,"test");rec.match(p/"verified.json",h);rec.verify(p,proof())
def config(t,n,g,h):
    return dict(scan=n,tag=t,gpu=g,test=h,**proof())
def samples(n,i,v,book,old):
    selected=[x for x in old if int(x["camera"])==i];assert len(selected)==8
    both=[]
    for m in (1,0):
        maps=[]
        for seed in U.SEEDS:
            for slot in [0,1]:
                r,=[a for a in selected if (int(a["match"]),int(a["seed"]),int(a["slot"]))==(m,seed,slot)]
                b=book[int(r["pair"]),seed,int(r["swap"])]
                assert r["output"]==b["directory"] and int(r["render"])==int(b[("first","second")[slot]])
                assert bool(m)==(int(r["render"])==i) and int(r["scan"])==n
                x,y,z=U.decode(v,b,slot)
                assert U.digest(z)==r["depth"] and U.digest(x)==r["rgb"] and U.digest(y)==r["inv"]
                maps.append(z)
        both.append(np.stack(maps))
    return both
@torch.no_grad()
def scene(n,g):
    old,pin,data=G.inp(n,"ctrl1",SEAL)
    q,k,e,kdir,v,book,base=data
    f,model=B.get(n,g,"time1",P.SRC,"K");assert model["files"]["field.json"]["sha"]==q["field"]
    for j,i in enumerate(sum(q["pairs"],[]),3):
        view=R.P.View("score",k[j],e[j],1200,1600,"readout",-1)
        with M.strict():u=R.render(Q.uniform(f.geo,f.run(Q.center(view))),view)
        assert all(V.msha(u[key])==base[j-3][key] for key in ("z","id","alpha","rgb"))
        alpha=u["alpha"].squeeze().double().cpu().numpy();kz=u["z"].squeeze().double().cpu().numpy()
        z,low=U.mask(kdir,base[j-3]);assert np.array_equal(z,alpha==0.)
        values,belts,info=calc(alpha,kz,*samples(n,i,v,book,old))
        row=dict(scan=n,camera=i,G1=pin,field=q["field"],z=base[j-3]["z"],alpha=base[j-3]["alpha"],**info)
        for name,d in values.items():row[name]=U.tag(d)
        for name,b in belts.items():row[name]=U.tag(b)
        yield row,z,values,belts,k[j],e[j]
def predict(t,g,h):
    test(t,h);R.setup()
    for n in D.W.PART[g]:
        p=folder(t,"pred",n);q=config(t,n,g,h)
        if not (p/"verified.json").exists():
            begin=time.monotonic();rows=[]
            for r,*_ in scene(n,g):rows.append(r)
            assert len(rows)==4
            rec.put(p/"request.json",q);rec.table(p/"predictions.csv",rows)
            rec.seal(p,q,[p/"request.json",p/"predictions.csv"],seconds=time.monotonic()-begin)
        rec.verify(p,q);print("REL_PRED",n,rec.sha(p/"verified.json"),flush=True)
        gc.collect();torch.cuda.empty_cache()
def lock(t,h):
    test(t,h);pins={}
    for g,scans in D.W.PART.items():
        for n in scans:
            p=folder(t,"pred",n);rec.verify(p,config(t,n,g,h));pins[str(n)]=rec.sha(p/"verified.json")
    assert set(pins)==set(map(str,DEV))
    p=folder(t,"lock");q=dict(tag=t,pins=pins,test=h,**proof())
    rec.put(p/"request.json",q);rec.seal(p,q,[p/"request.json"]);rec.verify(p,q)
    print("REL_LOCK",rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("mode",choices=["test","pred","lock"]);a.add_argument("tag")
    a.add_argument("--gpu",choices=D.W.PART);a.add_argument("--pin");q=a.parse_args()
    assert __debug__ and q.tag.isalnum();cv2.setNumThreads(1)
    if q.mode=="test":unit(q.tag)
    elif q.mode=="lock":lock(q.tag,q.pin)
    else:assert os.environ["CUDA_VISIBLE_DEVICES"]==q.gpu;predict(q.tag,q.gpu,q.pin)
