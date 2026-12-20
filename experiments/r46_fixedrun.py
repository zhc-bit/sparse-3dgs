"""K9b. Three independent processes per scene and signed comparison with earlier uncontrolled repetitions."""
from . import r46_exactcheck as A
from .r46_exactcheck import F,P,G,k,np,torch,Path,rec,patch,GPU,SPLIT,tempfile,os,time,gc,argparse
from contextlib import contextmanager
import csv,json
VALID={"24":"ba54a65a880c17093e062e86b123f765c6d3df6e80a37f5a182e377c0a68f8f8","37":"0d809e747d8cddaa274d9adfb68cecf4a5d8c1bc5b5b7d55c5ce4147d727d483","40":"227174c8475445973c6a31bc2a122d66a285f4be55aac5ca67eccd9683ca65c4","106":"a66a8182552367c670399ae11d505bd81a59f5039fbcff3e4f7b8611fbe5c022"}
REF={"24":"726dd58152f829a5e464dd0db4733f0fded77951e35197e84835a19db10a2321","37":"61f3158522eee0734aa49518e9e7ad7bfe7517912f7a2ba033681c854637a208","40":"a5901afa45ce345acd7f025c156d868f9c4a0f30dfd54829d0c1b9accb44a009","106":"d7b1c8116389be23f16d0f0074c0ea97f9d6e1df99111ae11f8654b92fcb6fed"}
D=F.BASE
def verify():
    lib,pin=F.compiled()
    for n,h in VALID.items():
        d=D/"pair1"/("scan"+n);rec.match(d/"verified.json",h);q=rec.verify(d)["request"]
        assert q["op"]==pin and q["code"]==rec.sha(Path(A.__file__)) and q["parent"]==P.PINS[n]
        x=list(csv.DictReader((d/"adjoint.csv").open()))
        assert len(x)==24 and max(float(t["relative"]) for t in x)<.00002
        for j in range(3):
            for name in ("xyz","color"):
                z=[t for t in x if t["key"]==name and int(t["camera"])==j]
                assert len(z)==4 and len({t["hash"] for t in z})==1
    return lib,pin
def path(tag,n,i):return D/tag/f"p{i}"/f"scan{n}"
def config(tag,n,i,pin):
    return dict(tag=tag,rep=i,scan=n,gpu=GPU,op=pin,source=P.PINS[str(n)],vjp=VALID,prior=REF[str(n)],
           code={Path(m).name:rec.sha(Path(m)) for m in (__file__,P.__file__,G.__file__,F.__file__,A.__file__)})
def run(tag,n,i,lib,pin):
    d=path(tag,n,i);req=config(tag,n,i,pin);w=P.load(n)
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    old=P.ADAM;rows=[]
    def measure(opt,*args,**kw):
        r=old(opt,*args,**kw)
        x,y=[g["params"][0] for g in opt.param_groups]
        rows.append(dict(step=len(rows)+1,geo=G.digest(x),paint=G.digest(y)))
        return r
    torch.cuda.reset_peak_memory_stats()
    with patch.object(P,"ADAM",measure),F.active(lib) as calls:
        result,s,elapsed=P.replay(n,w,"Fixed",i,d)
    assert len(rows)==len(calls)==180 and len(s)==8 and all(rows[r["step"]-1][a]==r[a] for r in s for a in ("geo","paint"))
    with (d/"output.npz").open("xb") as f:np.savez(f,**result)
    rec.table(d/"controls.csv",rows)
    ref=P.ROOT/"rep1"/f"scan{n}";rec.match(ref/"verified.json",req["prior"]);base=rec.verify(ref)["request"]
    dif=[]
    for j,mode in enumerate(base["order"]):
        with np.load(ref/f"{j}-{mode}.npz") as z:dif.append(dict(scan=n,rep=i,origin=mode,index=j,**P.distance(result,z)))
    rec.table(d/"comparison.csv",dif)
    rec.seal(d,req,[d/name for name in ("request.json","output.npz","controls.csv","comparison.csv")],
        elapsed=elapsed,peak=torch.cuda.max_memory_allocated(),z=k.rawsha(result["z"]),rgb=k.rawsha(result["rgb"]),pid=os.getpid())
    rec.verify(d,req);print("MOTION_FIXED",n,i,rec.sha(d/"verified.json"),flush=True)
def compare(tag,n,pin):
    rows=[];pins={};meta=[]
    for i in range(3):
        d=path(tag,n,i);m=rec.verify(d,config(tag,n,i,pin));meta.append(m);pins[str(i)]=rec.sha(d/"verified.json")
        rows.append(list(csv.DictReader((d/"controls.csv").open())))
    assert len({m["pid"] for m in meta})==3 and all(len(x)==180 for x in rows)
    d=D/tag/"compared"/f"scan{n}"
    q=dict(tag=tag,scan=n,pins=pins,source=rec.sha(Path(__file__)))
    rec.put(d/"request.json",q)
    r=[dict(step=j+1,geo=len({x[j]["geo"] for x in rows}),paint=len({x[j]["paint"] for x in rows})) for j in range(180)]
    rec.table(d/"distinct.csv",r)
    z=len({t["z"] for t in meta});rgb=len({t["rgb"] for t in meta})
    first=min([v["step"] for v in r if v["geo"]>1 or v["paint"]>1]+[181])
    rec.seal(d,q,[d/"request.json",d/"distinct.csv"],depth=z,rgb=rgb,first=first,elapsed=[t["elapsed"] for t in meta])
    print("MOTION_IDENTICAL",n,first,z,rgb,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("rep",type=int,choices=range(4));a=p.parse_args()
    assert a.tag.isalnum();G.setup();lib,pin=verify()
    for n in SPLIT[GPU]:
        if a.rep==3:compare(a.tag,n,pin)
        else:run(a.tag,n,a.rep,lib,pin)
        gc.collect();torch.cuda.empty_cache()
