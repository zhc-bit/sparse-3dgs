"""45D11. Keep support from a valid single side. Resolve source-pixel and 1 mm cell conflicts only."""
from . import r44_crossbaseline as X
from .r44_crossbaseline import H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A,KEYS
BASE="133726e2d2c76bcbb8c06d13ff61ab0c35ff917945be0c77b9fd03145571445a"
MODES=("Resolve","Local")
def folder(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/"results/44F-crossmerge"/t)
def original(n):
    a,ix,o,proof=X.read("d10a","Long",n,"Cross",BASE)
    p=X.folder("d10a")/f"scan{n}"
    e=rk.arr(p/"checks.npz");assert L.digest(e)==proof["ids"] and np.array_equal(ix,e["Cross"])
    return a,e,o,proof
def select(a,e,m):
    idx=np.arange(len(a["x"]));bank=a["bank"]
    assert m in MODES and len(bank)==len(idx)
    passes=np.stack([e[k+"truepass"] for k in ("fit","check")])
    merit=np.stack([e[k+"truegap"]-e[k+"truecost"] for k in ("fit","check")])
    assert np.isfinite(merit).all()
    number=passes.astype("i4").sum(0)
    score=np.where(passes,merit,-1.e9).max(0)
    order=np.lexsort((idx,bank,-score,-number)) if m=="Resolve" else np.lexsort((idx,bank))
    # One action per calibrated donor pixel. Collision removal only. No score-based global cap.
    _,q=np.unique(a["id"][order],return_index=True)
    y=order[np.sort(q)]
    vox=np.floor(a["x"][y].astype("f8")/.001).astype("i8")
    _,k=np.unique(vox,axis=0,return_index=True)
    z=np.sort(y[k]);valid=np.zeros(len(idx),bool);valid[z]=True
    take=np.flatnonzero(J.pick(dict(a,legal=valid)))
    assert len(take)<=W.f.CAP and np.isin(take,z).all()
    assert len(take)==len(np.unique(a["id"][take]))==len(np.unique(np.floor(a["x"][take].astype("f8")/.001),axis=0))
    return take,dict(mode=m,before=len(a["id"]),pixels=len(y),voxel=len(z),take=len(take),R=int((bank[take]==0).sum()),
       W=int((bank[take]==1).sum()),supported=int((number[take]>0).sum()),both=int((number[take]==2).sum()),
       tasks=len(np.unique(a["task"][take])))
def code():return R.meta(__file__,X.__file__,J.__file__,W.__file__,H.__file__)
def freeze(t):
    rows=[];sig={};total=0
    for n in DEV:
        a,e,o,pr=original(n);items={}
        for m in MODES:
            ix,x=select(a,e,m);items[m]=ix;rows.append(dict(scan=n,**x))
        add=len(np.setdiff1d(items["Resolve"],items["Local"]));remove=len(np.setdiff1d(items["Local"],items["Resolve"]))
        total+=add+remove
        d=folder(t)/f"scan{n}";q=dict(tag=t,scan=n,base=BASE,proof=pr,actions=o["hash"],**code())
        f=d/"selection.npz";rec.put(d/"request.json",q);rk.pack(f,**items)
        assert L.digest(items)==L.digest(rk.arr(f))
        rec.seal(d,q,[d/"request.json",f],selection=L.digest(items),add=add,remove=remove)
        rec.verify(d,q);sig[str(n)]=rec.sha(d/"verified.json")
        print("D11_SOURCE",n,len(items["Resolve"]),len(items["Local"]),add,remove,flush=True)
    p=folder(t)/"sealed";q=dict(tag=t,pins=sig,base=BASE,**code())
    rec.table(p/"counts.csv",rows);rec.seal(p,q,[p/"counts.csv"],different=total);rec.verify(p,q)
    print("D11_LOCK",rec.sha(p/"verified.json"),total,flush=True)
def read(t,k,n,m,h):
    assert k=="Long" and m in MODES and n in DEV
    p=folder(t)/"sealed";rec.match(p/"verified.json",h);v=rec.verify(p)
    if m=="Local":assert v["different"]>0
    q=v["request"];assert q==dict(tag=t,pins=q["pins"],base=BASE,**code())
    a,e,o,pr=original(n)
    d=folder(t)/f"scan{n}";rec.match(d/"verified.json",q["pins"][str(n)])
    b=rec.verify(d,dict(tag=t,scan=n,base=BASE,proof=pr,actions=o["hash"],**code()))
    w=rk.arr(d/"selection.npz");assert L.digest(w)==b["selection"]
    assert np.array_equal(select(a,e,m)[0],w[m])
    return a,w[m],o,dict(policy=k,method=m,bank=h,tag=t,balls=V.BALLS,ids=b["selection"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="merge1")
    assert __debug__;a=p.parse_args();R.setup();freeze(a.tag)
