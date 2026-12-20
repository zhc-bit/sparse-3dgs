"""43G7d. Reserve a fixed, camera-independent float rounding allowance."""
from . import r46_gramfit as F
from .r46_gramfit import M,rec,DEV,np,Path,argparse,gc,time
SOURCE="c449505aebc3476d70feb60f8a8893be9deda5bcaba33fa796309c76dd40f504"
SAFETY=2.**(-20)
KEYS=("Move1","Move10")
def root(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(46)/"results/43G-gram-safety"/tag)
def old(n):
    p=F.base("gram1");rec.match(p/"sealed/verified.json",SOURCE)
    r=rec.verify(p/"sealed")["request"];assert r["inputs"]==F.PIN
    d=p/f"scan{n}";rec.match(d/"verified.json",r["pins"][str(n)])
    v=rec.verify(d,F.request(n,"gram1"))
    return d,v
def spec(n,t):
    return dict(scan=n,tag=t,source=SOURCE,margin=SAFETY,model=F.PIN,
               code={Path(a).name:rec.sha(Path(a).resolve()) for a in (__file__,M.__file__,F.__file__)})
def fit(n,t):
    q=root(t)/f"scan{n}";req=spec(n,t)
    if (q/"verified.json").exists():rec.verify(q,req);return
    st=time.monotonic();p,doc=old(n);src,g,_=F.origin(n)
    assert doc["geometry"]==g
    with np.load(src/"geometry.npz",allow_pickle=False) as v:x=v["xyz"]
    assert x.shape==(1016064,3)
    with (src/"angles.bin").open("rb") as f:c,*raw=M.load(f,g,len(x),"Orig")
    files=[q/"request.json"];rec.put(files[0],req);summary=[]
    for key in KEYS:
        with (p/(key+".bin")).open("rb") as f:c0,*a=M.load(f,g,len(x),key)
        assert np.array_equal(c,c0)
        top=np.empty(len(x),"f8")
        for i in M.parts(len(x)):
            dw=M.expand(a[0][i]&7,a[2][i])-M.expand(raw[0][i]&7,raw[2][i])
            cost=M.support_error(dw,M.grams(M.units(x[i],c)))
            top[i]=(cost+np.abs(raw[1][i].astype("f8")-a[1][i])).max(1)
        mask=top>M.TOL[key]-SAFETY
        assert np.isfinite(top).all() and top.max()<=M.TOL[key]
        final=[u.copy() for u in a]
        for u,v in zip(final,raw):u[mask]=v[mask]
        path=q/(key+".bin");files.append(path)
        with rec.produce(path) as f:M.store(f,g,key,c,final)
        with path.open("rb") as f:c1,*out=M.load(f,g,len(x),key)
        assert np.array_equal(c,c1) and all(np.array_equal(l,w) for l,w in zip(out,final))
        row=F.brief(n,key,g,x,c,raw,out,path.stat().st_size)
        assert row["peak"]<=M.TOL[key]-SAFETY
        extra=row["size"]-(p/(key+".bin")).stat().st_size
        assert extra==int(M.cost(raw[0][mask]).sum())-int(M.cost(a[0][mask]).sum())
        row.update(restored=int(mask.sum()),extra=extra,restoreHash=__import__("hashlib").sha256(np.packbits(mask)).hexdigest())
        summary.append(row)
        print("SAFE",n,key,int(mask.sum()),extra,row["size"],row["peak"]*255.,flush=True)
    files.append(q/"summary.csv");rec.table(files[-1],summary)
    rec.seal(q,req,files,summary=summary,geometry=g,seconds=time.monotonic()-st);rec.verify(q,req)
def lock(t):
    out=[];pins={}
    for n in DEV:
        q=root(t)/f"scan{n}";a=rec.verify(q,spec(n,t));out+=a["summary"];pins[str(n)]=rec.sha(q/"verified.json")
    d=root(t)/"sealed";rec.table(d/"summary.csv",out)
    req=dict(source=SOURCE,tag=t,pins=pins,margin=SAFETY)
    rec.seal(d,req,[d/"summary.csv"]);rec.verify(d,req)
    print("SAFE_SOURCE",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    z=argparse.ArgumentParser();z.add_argument("--tag",default="safety1");x=z.parse_args()
    assert __debug__ and DEV==(24,37,40,106)
    for n in DEV:fit(n,x.tag);gc.collect()
    lock(x.tag)
