"""45B3b. A second actual reconstruction after resampling the hidden source patches."""
from . import r45_withhold as F
from .r45_withhold import k,A,S,LOCK,SOURCES,rec,L,rk,np,Path,torch,cv2,gc,argparse,cal,PILOT
import csv
from unittest.mock import patch
MODEL="7b95c404141b5416265739f17c70cea429adddedf71e3426d44cebbb81beac0c"
def primary(t,n,rad):
    d=S.root(t)/"blind"/"sealed";rec.match(d/"verified.json",MODEL);b=rec.verify(d)["request"]
    assert b["lock"]==LOCK and b["tag"]==t
    q=F.target(t,n,rad);h=b["pins"][f"{n}_{rad}"]
    rec.match(q/"verified.json",h);r=rec.verify(q);x=rk.arr(q/"reference.npz")
    assert L.digest(x)==r["identity"]
    return q,r,x,h
def run(n,t,rad,model,api,net):
    base,r,x,h=primary(t,n,rad)
    out=S.root(t)/"altered"/f"scan{n}"/f"r{rad}"
    origin=cal.input42;old=F.make
    def replace(*a):
        name,(K,E,imgs,ids),m,info,u=origin(*a)
        v=np.stack(imgs);use=np.zeros(v.shape[:3],bool)
        with (base/"withheld.csv").open() as f:
            for item in csv.DictReader(f):
                i=SOURCES.index(int(item["source"]));a0,b0=int(item["u"]),int(item["v"])
                use[i,max(0,b0-rad):b0+rad+1,max(0,a0-rad):a0+rad+1]=True
        assert [int(z.sum()) for z in use]==r["request"]["count"]
        rng=np.random.default_rng(450912)
        v[use]=rng.integers(0,256,(int(use.sum()),3),dtype=np.uint8)
        assert not np.array_equal(v,imgs)
        return name,(K,E,list(v),[k.rawsha(i) for i in v]),m,info,u
    def make(*a):
        trip,masks,obs,req=old(*a)
        assert req["masked"]==r["request"]["masked"] and req["post"]==r["request"]["post"]
        assert req["source"]!=req["masked"] and req["source"]!=r["request"]["source"]
        req.update(challenge=450912,original=h,extra=rec.sha(Path(__file__).resolve()))
        return trip,masks,obs,req
    with patch.object(cal,"input42",replace),patch.object(F,"target",lambda *a:out),patch.object(F,"make",make):
        F.run(n,t,rad,model,api,net)
    v=rec.verify(out);a=rk.arr(out/"reference.npz")
    assert L.digest(a)==v["identity"]
    for name in ["sensor","rgb","k","e","valid"]:assert np.array_equal(x[name],a[name])
    diff=np.abs(x["z"].astype("f8")-a["z"])*1000.
    print("CHALLENGE",n,rad,int(np.array_equal(x["depth"],a["depth"])),int(np.array_equal(x["z"],a["z"])),
          float(diff.mean()),float(np.quantile(diff,.99)),float(diff.max()),flush=True)
    print("COUNTER",n,rad,rec.sha(out/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("scan",type=int,choices=PILOT);q=a.parse_args()
    assert __debug__;A.R.setup();cv2.setNumThreads(1);model,api,_=k.setup();net=k.getnet()
    for rad in (64,96):run(q.scan,"trial1",rad,model,api,net);gc.collect();torch.cuda.empty_cache()
