"""46K15b. Identical trajectories to three K9 reference runs, with two new fresh processes."""
from . import r46_warp as U,r46_fixedrun as T
from .r46_exactcheck import F,P,G,k,np,torch,Path,rec,patch,GPU,SPLIT,tempfile,os,time,gc,argparse
import csv
LOCK={"24":"e7d1ecd739bfe866c1f881c78ce422513f6311934c5cd122fdd0f17b9ea2885b","37":"73c1268f48ad1986b7c4139a3496bbc1e62cbce30849848e4bfaf2250c182a30","40":"12b3f63f368f8455fad86d996da856aa90cac4ba189eff1713a25a969326f6e3","106":"7df58acbdd593dc225a3fe8e25b03a5932024533d9e3b236c0ab251fdc750e2c"}
OBS={"24":"1ed430651dd1f6f38cb220c4704c9d87d7b34a57d83933505f90eb66e88ced9b","37":"c6285c0648166152899f9297ff70fab2ea0a30c02cc0295524f98607528ff672","40":"f4e9cd54797473dd9c6638705abd38247cbc4314e4b32bd2c6f6d9e4e4e9ed4d","106":"8fc9fec3d97a9847b7b26b44a9b29d24cba57f5a424e1b9b2d38f3669f057a5c"}
def prior(n):
    d=T.D/"full1";f=d/"compared"/f"scan{n}"
    rec.match(f/"verified.json",LOCK[str(n)]);base=rec.verify(f)
    assert base["first"]==181 and base["depth"]==base["rgb"]==1
    e=d/"p0"/f"scan{n}";rec.match(e/"verified.json",base["request"]["pins"]["0"]);b=rec.verify(e)
    assert b["request"]["scan"]==n and b["request"]["source"]==P.PINS[str(n)]
    for p in ("p1","p2"):
        a=d/p/f"scan{n}";rec.match(a/"verified.json",base["request"]["pins"][p[-1]])
        u=rec.verify(a)
        assert u["rgb"]==b["rgb"] and u["z"]==b["z"]
        assert rec.sha(a/"controls.csv")==rec.sha(e/"controls.csv")
    return e,b
def run(n,tag,i,lib,pin):
    ref,hist=prior(n)
    a=U.ROOT/"trial1"/f"scan{n}";rec.match(a/"verified.json",OBS[str(n)])
    assert rec.verify(a)["request"]["op"]["Z"]==pin
    d=rec.checked(U.ROOT/tag/f"scan{n}"/f"p{i}")
    req=dict(scan=n,tag=tag,trial=i,mode="Z",op=pin,old=LOCK[str(n)],initial=OBS[str(n)],gpu=GPU,
          code={Path(f).name:rec.sha(Path(f)) for f in (__file__,U.__file__,F.__file__,T.__file__,G.__file__,P.__file__)})
    rec.put(d/"request.json",req)
    w=P.load(n);r=list(csv.DictReader((ref/"controls.csv").open()));assert len(r)==180
    old=P.ADAM;rows=[]
    def observe(opt,*args,**kw):
        out=old(opt,*args,**kw);x,y=[g["params"][0] for g in opt.param_groups]
        z=dict(step=len(rows)+1,geo=G.digest(x),paint=G.digest(y))
        assert {k:str(v) for k,v in z.items()}==r[len(rows)],("diverged",n,i,len(rows)+1)
        rows.append(z)
        return out
    torch.cuda.reset_peak_memory_stats()
    with patch.object(P,"ADAM",observe),F.active(lib) as calls:
        result,s,elapsed=P.replay(n,w,"Fixed",i,d)
    assert len(rows)==len(calls)==180 and len(s)==8
    assert k.rawsha(result["z"])==hist["z"] and k.rawsha(result["rgb"])==hist["rgb"]
    with np.load(ref/"output.npz",allow_pickle=False) as q:
        assert set(result)==set(q.files)
        for key in ("z","rgb"):
            x,y=result[key],q[key]
            assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
    rec.table(d/"controls.csv",rows);rec.match(d/"controls.csv",rec.sha(ref/"controls.csv"))
    rec.seal(d,req,[d/"request.json",d/"controls.csv"],pid=os.getpid(),elapsed=elapsed,peak=torch.cuda.max_memory_allocated(),
             depth=hist["z"],rgb=hist["rgb"],prior=rec.sha(ref/"output.npz"))
    rec.verify(d,req)
    if i==1:
        s=rec.verify(d.parent/"p0")
        assert s["request"]==dict(req,trial=0) and s["pid"]!=os.getpid()
        assert s["depth"]==hist["z"] and s["rgb"]==hist["rgb"]
    print("ZERO_STEP",n,i,len(rows),os.getpid(),rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("rep",choices=(0,1),type=int);a=p.parse_args()
    assert __debug__ and a.tag.isalnum();G.setup();lib,pin=U.lib("Z")
    for n in SPLIT[GPU]:
        run(n,a.tag,a.rep,lib,pin);gc.collect();torch.cuda.empty_cache()
