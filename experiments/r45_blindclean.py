"""45B3b. A second actual reconstruction without any source edits."""
from . import r45_withhold as F
from .r45_withhold import k,A,S,LOCK,SOURCES,rec,L,rk,np,Path,torch,cv2,gc,argparse,cal,PILOT
import csv
from unittest.mock import patch
from . import r45_blindtwins as Y
MODEL="7b95c404141b5416265739f17c70cea429adddedf71e3426d44cebbb81beac0c"
CHG={"37_64":"d6dbefb780ed64e7150a997ed85522d3b44f655bcf7f5adca0c8537fb94feaac","37_96":"dc3c184d32619178951534c29ea454c646a6d556ec2b99ee006bc8e4252cea9a","40_64":"5324e8c817c579c440a2ab70fb4ebce58af480b8e42b20a58c8b40755834b7e4","40_96":"7f64a6d85bce5b4680322d98d68c31bc04cf28d9bb0647b15d5335cc3d9c8ebd"}
def run(n,t,rad,model,api,net):
    base,r,x,h=Y.primary(t,n,rad)
    ref=S.root(t)/"altered"/f"scan{n}"/f"r{rad}"
    rec.match(ref/"verified.json",CHG[f"{n}_{rad}"]);j=rec.verify(ref)
    w=rk.arr(ref/"reference.npz");assert L.digest(w)==j["identity"]
    root=S.root(t)/"repeat"/f"scan{n}"/f"r{rad}"
    old=F.make
    def make(*a):
        trip,masks,obs,req=old(*a)
        assert req["post"]==r["request"]["post"] and req["source"]==r["request"]["source"]
        req.update(challenge="unchanged",original=h,extra=rec.sha(Path(__file__).resolve()))
        return trip,masks,obs,req
    with patch.object(F,"target",lambda *a:root),patch.object(F,"make",make):
        F.run(n,t,rad,model,api,net)
    v=rec.verify(root);a=rk.arr(root/"reference.npz")
    assert L.digest(a)==v["identity"]
    for name in ["sensor","rgb","k","e","valid","depth"]:assert np.array_equal(x[name],a[name]) and np.array_equal(x[name],w[name])
    for target,z in [("Clean",x),("Altered",w)]:
        diff=np.abs(z["z"].astype("f8")-a["z"])*1000.
        print("DIFF45",n,rad,target,float(diff.mean()),float(np.quantile(diff,.99)),float(diff.max()),int((diff>5).sum()),flush=True)
    print("REPLICATE",n,rad,rec.sha(root/"verified.json"),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("scan",type=int,choices=PILOT);q=a.parse_args()
    assert __debug__;A.R.setup();cv2.setNumThreads(1);model,api,_=k.setup();net=k.getnet()
    for rad in (64,96):run(q.scan,"trial1",rad,model,api,net);gc.collect();torch.cuda.empty_cache()
