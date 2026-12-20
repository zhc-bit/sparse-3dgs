"""43G7 on the four immutable development solutions. CPU only. No training or test pictures."""
from . import r46_gramcode as M,r43_record as rec
from .r46_gramcode import np
from pathlib import Path
import argparse,time,gc
PIN="9fa6a5e90c0907a633e6c5f8dc2cba335e7ad8b35ab99d477fc381b5ce936ab6"
DEV=rec.DEV
def origin(n):
    assert n in DEV
    a=rec.checked(rec.base(46)/"results/43G-kernel/basis1")
    rec.match(a/"sealed/verified.json",PIN);t=rec.verify(a/"sealed")["request"]
    assert t["tag"]=="basis1" and set(t["pins"])==set(map(str,DEV))
    p=a/f"scan{n}";rec.match(p/"verified.json",t["pins"][str(n)])
    r=rec.verify(p)
    assert r["request"]["scan"]==n and r["request"]["step"]==24 and r["request"]["lam"]==.035
    assert r["request"]["code"]==t["code"] and r["summary"]["literal"]==0
    return p,r["summary"]["geometry"],r
def base(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/"results/43G-gram"/t)
def request(n,t):
    return dict(scan=n,tag=t,lock=PIN,cuts=M.TOL,version=1,code={Path(f).name:rec.sha(Path(f).resolve()) for f in [__file__,M.__file__,rec.__file__]})
def brief(n,name,g,x,c,raw,new,size):
    label,dc,b=new;orig=raw[0]&7;code=label&7;rank=M.RANK[code]
    assert np.isin(code,M.NAMES).all() and not np.any(code&~orig)
    q=[];diff=[]
    for i in M.parts(len(x)):
        G=M.grams(M.units(x[i],c))
        dw=M.expand(code[i],b[i])-M.expand(orig[i],raw[2][i])
        delta=np.abs(dc[i].astype("f8")-raw[1][i])
        s=M.support_error(dw,G)
        q.append((s+delta).max(1));diff.append(s.max(1))
    z=np.concatenate(q);w=np.concatenate(diff)
    assert np.isfinite(z).all()
    if name not in ("Orig","Half"):assert z.max()<=M.TOL[name],(name,z.max())
    f0,f1,f2=[int((rank==i).sum()) for i in range(3)]
    return dict(scan=n,method=name,N=len(x),geometry=g,size=size,device=int(len(x)*16+12*rank.sum()+36),
             flat=f0,rank1=f1,rank2=f2,changed=int((code!=orig).sum()),dc32=int(((label&8)>0).sum()),
             rgb32=int(((label&16)>0).sum()),avg=float(z.mean()),p95=float(np.quantile(z,.95)),
             peak=float(z.max()),dirpeak=float(w.max()),over1=int((z>.01/255.).sum()),
             over10=int((z>.1/255.).sum()),over50=int((z>.5/255.).sum()))
def encode(n,t):
    dest=base(t)/f"scan{n}";req=request(n,t)
    if (dest/"verified.json").exists():rec.verify(dest,req);return
    src,g,r=origin(n)
    with np.load(src/"geometry.npz",allow_pickle=False) as v:x=v["xyz"]
    assert x.shape==(1016064,3) and x.dtype==np.float32 and np.isfinite(x).all()
    with (src/"angles.bin").open("rb") as f:c,*raw=M.load(f,g,len(x),"Orig")
    st=time.monotonic();data=M.encode(x,c,raw);end=time.monotonic()
    print("G7_ENCODE",n,round(end-st,3),flush=True)
    files=[dest/"request.json"];rec.put(files[0],req)
    summary=[brief(n,"Orig",g,x,c,raw,raw,(src/"angles.bin").stat().st_size)]
    for k in M.VARIANTS:
        h=dest/(k+".bin");files.append(h)
        with rec.produce(h) as f:M.store(f,g,k,c,data[k])
        with h.open("rb") as f:c2,*new=M.load(f,g,len(x),k)
        assert np.array_equal(c,c2) and all(np.array_equal(q,j) for q,j in zip(new,data[k]))
        a=brief(n,k,g,x,c,raw,new,h.stat().st_size);summary.append(a)
        print("G7_ENCODED",n,k,a["size"],a["changed"],round(255*a["peak"],7),a["over10"],flush=True)
    for j in (2,4,6):
        h=summary[j];z=summary[j+1]
        assert h["changed"]==0 and h["device"]==summary[0]["device"]
        assert z["size"]<=h["size"] and z["device"]<=h["device"]
    files.append(dest/"summary.csv");rec.table(files[-1],summary)
    rec.seal(dest,req,files,geometry=g,summary=summary,select=end-st,alltime=time.monotonic()-st)
    rec.verify(dest,req)
def lock(t):
    rows=[];pins={};ts=[]
    for n in DEV:
        p=base(t)/f"scan{n}";a=rec.verify(p,request(n,t));pins[str(n)]=rec.sha(p/"verified.json")
        assert len(a["summary"])==8 and a["summary"][0]["N"]==1016064
        rows+=a["summary"];ts.append(dict(scan=n,select=a["select"],alltime=a["alltime"]))
    d=base(t)/"sealed";files=[d/"summary.csv",d/"times.csv"];rec.table(files[0],rows);rec.table(files[1],ts)
    req=dict(inputs=PIN,pins=pins,tag=t)
    rec.seal(d,req,files);rec.verify(d,req)
    print("G7_PIN",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="gram1");a=p.parse_args()
    assert __debug__ and DEV==(24,37,40,106)
    for n in DEV:encode(n,a.tag);gc.collect()
    lock(a.tag)
