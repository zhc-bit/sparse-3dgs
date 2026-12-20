"""45A9. Choose both translations together from the frozen source-only geometry.
No previous experimental rewards are an input. Freeze controls in the same frame."""
from . import r45_longroutes as Z
from .r45_longroutes import A,V,rec,rk,L,np,argparse
from .r45_stereovis import P,SOURCES
from scipy.spatial import cKDTree
from itertools import product
import csv
from pathlib import Path
SEAL="ef8f69321b1ef40ff20f6a7ed28f16522b789899609074ca970bdf49a25ab75d"
TYPES=("Left","Right","Static","Turn")
PILOT=(37,40)
SEEDS=(440031,440047)
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/"results/45B-pilot"/t)
def evidence(n):
    d=V.book(Z.TAG);rec.match(d/"verified.json",SEAL);q=rec.verify(d)["request"]
    assert q["tag"]==Z.TAG and q["code"]["r45_longroutes.py"]==rec.sha(Path(Z.__file__).resolve())
    p=V.place(n,Z.TAG);rec.match(p/"verified.json",q["pins"][str(n)]);a=rec.verify(p)
    assert a["request"]["location"]==Z.REACH and a["request"]["generated"]==0
    z=rk.arr(p/"audit.npz");assert L.digest(z)==a["identity"]
    with (p/"routes.csv").open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==144 and np.array_equal(z["points"][1,:,0],Z.volume(n)["xyz"])
    return rows,z
def bits(x):
    return sum(1<<int(j) for j in np.flatnonzero(x))
def pair(valid,c,flags):
    ok=V.support(flags)
    together=c[:,:,None]&flags[:,None,:]
    hits=together[1:10].any(0)&together[10:].any(0)&ok[None,:]&valid[:,None]
    return hits,hits.any(1)
def route(x,z):
    j,ref=int(x["route"]),int(x["ref"]);p=f'r{ref}_';r=p+x["method"]+"_Opportunity"
    c=z[p+"target"][j,:,120:].reshape(16,24,5)[:,:,0]
    live=(c[1:10].sum(0)>=2)&c[10:].any(0)&z["covered"][1,:,0]
    assert live.sum()==int(x["visible"])
    f=z[r+"_clear"][j];labels=z[r+"_xyz"]
    assert f.shape==(16,len(labels))
    C,s1=pair(live,c,f[:,::2]);T,s2=pair(live,c,f[:,1::2])
    ready=s1&V.support(f[:,1::2]).any()
    assert not (bits(ready)&~int(x["taskBits"]))
    roles=dict(live=live,C=C,T=T,fixed=s1&V.support(f[:,1::2]).any(),double=s1&s2,points=labels)
    return roles
def count(x):return int(x.sum())
def choose(n):
    rows,z=evidence(n);data={};allrows=[];lookup=[]
    for index,ref in enumerate((25,22,28)):
        for m,method in enumerate(("SIFT","SGM")):
            records=[x for x in rows if x["group"]=="Opportunity" and int(x["ref"])==ref and x["method"]==method]
            assert len(records)==12
            ids=[];summary={}
            for x in records:
                j=int(x["route"]);o=route(x,z)
                data[ref,method,j]=o
                r=dict(scan=n,ref=ref,method=method,route=j,legal=int(x["legal"]),chosen=int(x["actual"]),
                    c=int(x["C"]),t=int(x["T"]),visible=count(o["live"]),fixed=count(o["fixed"]),double=count(o["double"]),
                    liveBits=bits(o["live"]),fixedBits=bits(o["fixed"]),doubleBits=bits(o["double"]))
                allrows.append(r);summary[j]=r
                if int(x["actual"]):assert int(x["legal"]);ids.append(j)
            assert len(ids)<=6
            for l,h in product([j for j in ids if j<6],[j for j in ids if j>=6]):
                a,b=(data[ref,method,k] for k in (l,h))
                both=lambda key:count(a[key]|b[key])
                minimum=lambda key:min(count(a[key]),count(b[key]))
                score=(both("double"),minimum("double"),both("fixed"),both("live"),minimum("live"),
                        int(round(100*(A.RATES[l%2]+A.RATES[h%2]))),-index,-m,-l,-h)
                lookup.append((score,ref,method,l,h))
    assert lookup
    lookup.sort(reverse=True)
    ranks=[dict(scan=n,rank=i,ref=ref,method=m,left=l,right=h,dual=q[0],minDual=q[1],fixed=q[2],
             seen=q[3],minSeen=q[4],baseline100=q[5]) for i,(q,ref,m,l,h) in enumerate(lookup)]
    q,ref,m,l,h=lookup[0]
    K=z[f"r{ref}_K"];E=z[f"r{ref}_poses"]
    first=E[l,0];assert np.array_equal(first,E[h,0])
    center=P.center(first);static=np.repeat(first[None],16,axis=0)
    turn=E[h].copy();turn[1:,:3,3]=-(turn[1:,:3,:3]@center)
    poses=np.stack((E[l],E[h],static,turn))
    baseline=np.linalg.norm(np.stack([P.center(e) for e in poses.reshape(-1,4,4)]).reshape(4,16,3)-center,axis=2)*1000.
    assert baseline[:2,-1].min()>1 and baseline[2:].max()<.001
    for e in poses.reshape(-1,4,4):P.check_cam(K,e)
    assert all(np.array_equal(x,first) for x in poses[:,0])
    i=SOURCES.index(ref);kin,ein=V.R.src.camera(n,SOURCES)
    assert np.max(np.abs(ein[i]-first))<1.e-5
    tr=K@np.linalg.inv(kin[i])
    marks=np.stack(np.meshgrid(np.linspace(0,1599,17),np.linspace(0,1199,13)),axis=-1).reshape(-1,2)
    x=P.unproject(marks,np.full(len(marks),.8),kin[i],first)
    uv,_=P.project(x,K,first)
    back=np.column_stack((uv,np.ones(len(uv))))@np.linalg.inv(tr).T
    error=abs(back[:,:2]-marks).max()
    assert error<.004
    pairdata=[data[ref,m,k] for k in [l,h]]
    shot=dict(K=K,poses=poses,base=baseline,trans=tr,points=z["points"][1],behind=z["covered"][1],ct=pairdata[0]["points"])
    assert np.array_equal(pairdata[0]["points"],pairdata[1]["points"])
    for key in ["live","C","T","fixed","double"]:shot[key]=np.stack([o[key] for o in pairdata])
    assert np.all(shot["double"]<=shot["fixed"]) and np.all(shot["fixed"]<=shot["live"])
    if len(shot["ct"]):
        assert cKDTree(shot["points"][:,0]).query(shot["ct"])[0].min()>.030
    info=dict(**ranks[0],leftMM=baseline[0,-1],rightMM=baseline[1,-1],nullmax=baseline[2:].max(),
          probeError=error,available=len(lookup),points=len(shot["ct"]),leftDouble=bits(shot["double"][0]),
          rightDouble=bits(shot["double"][1]),leftLive=bits(shot["live"][0]),rightLive=bits(shot["live"][1]))
    return info,shot,allrows,ranks
def main(t):
    p=root(t)/"routes";req=dict(tag=t,source=SEAL,domain=Z.REACH,types=list(TYPES),pilot=list(PILOT),seeds=list(SEEDS),
                             **A.meta(__file__,Z.__file__,V.__file__))
    if not (p/"verified.json").exists():
        rows=[];routes=[];rank=[];pins={};files=[p/"request.json"];rec.put(files[0],req)
        for n in rec.DEV:
            r,x,a,b=choose(n);rows.append(r);routes+=a;rank+=b
            if n in PILOT:
                f=p/f"scan{n}.npz";rk.pack(f,**x);files.append(f);pins[str(n)]=L.digest(x)
                assert L.digest(rk.arr(f))==pins[str(n)]
            print("PATHS",n,r["ref"],r["method"],r["left"],r["right"],r["dual"],r["fixed"],r["seen"],r["points"],flush=True)
        assert len(routes)==288 and len(rows)==4
        for name,tab in (("chosen",rows),("pairs",rank),("routes",routes)):
            f=p/(name+".csv");files.append(f);rec.table(f,tab)
        rec.seal(p,req,files,identity=pins)
    rec.verify(p,req);print("CAMERA_LOCK",rec.sha(p/"verified.json"),flush=True)
def load(t,pin,n):
    assert n in PILOT
    p=root(t)/"routes";rec.match(p/"verified.json",pin);q=rec.verify(p);r=q["request"]
    assert r["source"]==SEAL and r["pilot"]==list(PILOT) and r["code"]["r45_pilotpick.py"]==rec.sha(Path(__file__).resolve())
    with (p/"chosen.csv").open() as f:a=next(x for x in csv.DictReader(f) if int(x["scan"])==n)
    data=rk.arr(p/f"scan{n}.npz");assert L.digest(data)==q["identity"][str(n)]
    return a,data
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tag",default="trial1");args=p.parse_args()
    assert __debug__;main(args.tag)
