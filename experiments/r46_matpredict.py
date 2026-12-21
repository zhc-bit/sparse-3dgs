"""45G1. Decode calibrated paired images, inverse depths and protected edits. No target photographs."""
from . import r46_matsetup as S
from .r46_matsetup import rec,HOME,DEV,INDEX,D,P,np,os,Path,argparse,cv2,gc,json
from .r46_hull import table
from scipy.ndimage import distance_transform_edt
import hashlib,time
KPINS={"24":"93f72e5b21e7bedb3add4670d4740453ff98fbe33e8a99036b504ced1b886c85","37":"59aae0eb0a438d74e6ed8444d8eb2e0afdfe491857b32a89a09e356c7b485207","40":"4ddce3cc9ac541484efbc84891ad580b98e7dafd1fb2d343f055820d326b0d50","106":"187211205bc7d9cf7223d76e80e37c9324670d9b4aeb8bbea96195a572630d45"}
SRC="e2ee398667522ef4a3d4a3476075b1a2bbf610c41b20818d88844cfa5cbf877b"
NET="b6acaf50638d09b26f511c0c6ae21d2f56b96ecb25381816f9e9d171eb9a704a"
BACK="df35b0880da788f378a17b7b6d5ffb4f04b5b0d8616dbb6a5bffdaacc9addfe6"
SEEDS=(451101,451107)
def digest(x):
    a=np.ascontiguousarray(x)
    assert np.isfinite(a).all()
    return hashlib.sha256(a.tobytes()).hexdigest()
def tag(x):
    return hashlib.sha256(json.dumps([str(x.dtype),list(x.shape),digest(x)],sort_keys=True).encode()).hexdigest()
def cfg():
    return dict(source=SRC,net=NET,k5=KPINS,backbone=BACK,tag="ctrl1",code={Path(f).name:rec.sha(Path(f)) for f in [S.__file__,__file__]})
def read(n,t,pin):
    q,k,e,rgb=S.inputs("ctrl1",n,SRC)
    kdir=S.path("ctrl1",n,"k5")
    rec.match(kdir/"verified.json",KPINS[str(n)])
    locked=rec.verify(kdir)["request"]
    assert locked["cfg"]==q and locked["scan"]==n and locked["stage"]==rec.sha(Path(S.__file__))
    assert locked["mu"]==(rgb.mean((0,1,2))/255.).astype("f4").tolist()
    assert locked["levels"]==list(S.LEVELS) and locked["source"]==SRC
    v=S.path(t,n,"sample");rec.match(v/"verified.json",pin)
    seal=rec.verify(v);r=seal["request"]
    assert r["tag"]==t and r["scan"]==n and r["backbone"]==BACK and r["code"]["r45_matpairs.py"]==NET
    assert r["cfg"]==1.5 and r["steps"]==50 and r["enc"]==451099 and r["register"]==SRC
    assert r["seeds"]==list(SEEDS) and r["pairs"]==q["pairs"]==[[29,2],[32,42]] and r["box"]==[64,0,384,512]
    assert r["source"]==rec.sha(S.path("ctrl1",n,"sources")/"verified.json")
    calls=table(v/"calls.csv")
    book={(int(a["pair"]),int(a["seed"]),int(a["swap"])):a for a in calls}
    assert len(calls)==len(book)==8
    for j,pair in enumerate(q["pairs"]):
        for seed in SEEDS:
            l,b=book[j,seed,0],book[j,seed,1]
            assert all(l[z]==b[z] for z in ("D","neutral","rng","finish")) and l["neutral"]==l["pin"]!=b["pin"]
            for swap,c in enumerate((l,b)):
                assert [int(c["first"]),int(c["second"])]==[pair[swap],pair[1-swap]]
                assert c["directory"]==f"pair{j}-s{seed}-x{swap}"
                u=rec.verify(v/c["directory"]);r=u["request"]
                assert all(str(r[k])==c[k] for k in ("pair","seed","swap","D","pin","neutral","scan"))
                assert r["encoded"]==seal["features"] and r["code"]==seal["request"]["code"]
                assert all(str(val)==c[key] for key,val in u["result"].items())
                assert float(c["D"])>0 and float(c["error"])<1.e-6
    base=table(kdir/"hash.csv");assert [int(x["camera"]) for x in base]==sum(q["pairs"],[])
    return q,k,e,kdir,v,book,base
def decode(v,call,slot):
    with np.load(v/call["directory"]/"prediction.npz",allow_pickle=False) as a:
        rgb,disp=a["rgb"],a["disp"]
    assert tag(rgb)==call["rgb"] and tag(disp)==call["disp"]
    assert rgb.dtype==disp.dtype==np.float32 and rgb.shape==(2,512,512,3) and disp.shape==(2,128,128)
    assert rgb.min()>=0 and rgb.max()<=1
    def res(a):return cv2.resize(a,(1600,1200),interpolation=cv2.INTER_LINEAR)
    x=res(rgb[slot,64:448])
    y=res(disp[slot,16:112])
    assert np.isfinite(y).all()
    depth=np.divide(float(call["D"]),y.astype("f8"),out=np.zeros(y.shape,"f8"),where=y>0)
    assert np.isfinite(depth).all() and (depth>=0).all()
    return x,y,depth
def mask(kdir,u):
    with np.load(kdir/f"empty{u['camera']}.npz",allow_pickle=False) as a:idx,base=a["row"],a["base"]
    assert len(idx)==int(u["pixels"]) and base.shape==(len(idx),3)
    z=np.zeros(1200*1600,bool);z[idx]=True;z=z.reshape(1200,1600)
    assert np.array_equal(np.flatnonzero(z),idx) and np.isfinite(base).all()
    return z,base
class Edit:
    def __init__(self,z,low):
        self.z=z;self.base=low.astype("f8")
        self.tmp=np.zeros(z.shape+(3,),dtype="f8")
        if len(low):
            assert np.any(~z)
            q=np.rint(distance_transform_edt(z)[z]**2).astype("i8")
            self.g=np.minimum((np.sqrt(q.astype("f8"))[:,None]-1.)/32.,1.)
            self.d=self.smooth(z.astype("f8"))[z,None]
            assert (self.d>0).all() and (self.g>=0.).all() and (self.g<=1.).all()
            self.lo=-self.g*self.conv(self.base)
        else:
            self.g=np.empty((0,1));self.lo=self.base.copy()
    @staticmethod
    def smooth(x):return cv2.GaussianBlur(x,(65,65),8.,borderType=cv2.BORDER_CONSTANT)
    def conv(self,x):
        self.tmp[self.z]=x-x.mean(0)
        return self.smooth(self.tmp)[self.z]/self.d
    def result(self,img):
        v=self.g*self.conv(img[self.z].astype("f8")) if len(self.base) else self.base.copy()
        zero=np.zeros_like(v)
        edits={}
        for k,delta in zip(("Low","Shrink","Video","Smooth"),(zero,self.lo,v,v+self.lo)):
            out=np.ascontiguousarray(np.clip(self.base+.10*delta,0.,1.),dtype="f4")
            edge=self.g[:,0]==0
            assert np.array_equal(out[edge],self.base[edge].astype("f4"))
            edits[k]=out
        return edits
def pieces(n,q,kdir,v,book,base):
    for j,pair in enumerate(q["pairs"]):
        for target,camera in enumerate(pair):
            z,low=mask(kdir,base[2*j+target]);filtering=Edit(z,low)
            for seed in SEEDS:
                for slot in (0,1):
                    for matched in (1,0):
                        swap=slot^target^(1-matched)
                        call=book[j,seed,swap]
                        used=int(call[("first","second")[slot]])
                        assert (used==camera)==bool(matched)
                        x,y,d=decode(v,call,slot);edits=filtering.result(x)
                        row=dict(scan=n,pair=j,camera=camera,seed=seed,slot=slot,match=matched,swap=swap,render=used,
                                output=call["directory"],D=float(call["D"]),zero=int(z.sum()),protected=int((filtering.g==0).sum()),
                                mask=digest(z),rgb=digest(x),inv=digest(y),depth=digest(d),bad=int((y<=0).sum()),
                                **{k:digest(img) for k,img in edits.items()})
                        yield row,z,x,d,edits
def pred(t,n,pin):
    cv2.setNumThreads(1);begin=time.monotonic()
    q,k,e,kdir,v,book,base=read(n,t,pin);p=S.path(t,n,"pred")
    req=dict(scan=n,sample=pin,run=t,**cfg())
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);rows=[]
        for row,*_ in pieces(n,q,kdir,v,book,base):
            rows.append(row)
            if len(rows)%8==0:print("MAT_CAMERA",n,row["camera"],row["zero"],row["protected"],flush=True)
        assert len(rows)==32
        for i in sum(q["pairs"],[]):
            selected=[r for r in rows if r["camera"]==i]
            assert len(selected)==8 and len({(r["mask"],r["Low"],r["Shrink"]) for r in selected})==1
        rec.table(p/"digest.csv",rows)
        rec.seal(p,req,[p/"request.json",p/"digest.csv"],seconds=time.monotonic()-begin)
    rec.verify(p,req);print("MAT_PRED",n,rec.sha(p/"verified.json"),flush=True)
def lock(t,pins):
    assert t.isalnum() and set(pins)==set(map(str,DEV))
    for i,h in pins.items():
        n=int(i);p=S.path(t,n,"pred");rec.match(p/"verified.json",h)
        a=rec.verify(p)["request"]
        assert a==dict(scan=n,sample=a["sample"],run=t,**cfg())
        read(n,t,a["sample"])
    d=rec.checked(HOME/t/"lock");q=dict(run=t,pins=pins,**cfg())
    rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
    print("MAT_LOCK",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("pred","lock"));p.add_argument("run");p.add_argument("pins")
    a=p.parse_args();assert __debug__
    pins=json.loads(a.pins)
    if a.mode=="lock":lock(a.run,pins)
    else:
        for i,h in pins.items():pred(a.run,int(i),h)
