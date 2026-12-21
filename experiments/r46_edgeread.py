"""46S1. Sealed selection, evaluation only. Camera depth in mm. Lower delta is better."""
from pathlib import Path
import numpy as np
import torch,sys,os,time
from . import r46_edgeprobe as A,r43_record as rec
from .r32_restore import referee
LOCK="9648c9eb0b7c672db57ac2967c7b56ea086d47bf0668f2e58d389ec4a4fcd81e"
def truth(t,p):
    assert np.isfinite(p).all() and p.shape[1]==2
    x,y=np.floor(p).astype(np.int64).T
    assert x.min()>=0 and x.max()<1599 and y.min()>=0 and y.max()<1199
    a,b=p[:,0]-x,p[:,1]-y
    t4=np.stack([t[y,x],t[y,x+1],t[y+1,x],t[y+1,x+1]],1).astype(float)
    smooth=(t4.min(1)>0)&(np.ptp(t4,axis=1)<=5.)
    f=((1-a)*(1-b)*t4[:,0]+a*(1-b)*t4[:,1]+(1-a)*b*t4[:,2]+a*b*t4[:,3])
    u,v=np.rint(p).astype(np.int64).T
    r=t[v,u].astype(float)
    return {"Smooth":(smooth,f),"Nearest":(r>0,r)}
def verify(n,device,h):
    base=A.root(None,"lock");rec.match(base/"verified.json",h)
    q=rec.verify(base)["request"]
    assert h==LOCK and q==dict(pins=q["pins"],**A.alg())
    assert sorted(map(int,q["pins"]))==sorted(A.DEV) and len(q["pins"])==4
    d=A.root(n);rec.match(d/"verified.json",q["pins"][str(n)])
    req,z,k,e,K,X=A.source(n);req.update(device=device)
    assert n in A.GP[device]
    rec.verify(d,req)
    return q,z,k,K
def data(n,i,mode,k,K):
    f=A.root(n)/f"{mode}-{i}.npz"
    with np.load(f,allow_pickle=False) as b:
        ids=b["ids"];p=b["uv"];v=b["values"]
        assert np.isfinite(v).all() and np.all(v[:,0]==1.) and (np.abs(v[:,1])<=3.).all()
        assert len(np.unique(ids))==len(ids)==len(p)==len(v) and np.all(np.diff(ids)>0)
        ranks=A.ranking(v,A.SEED+100*n+i)
        for a in A.NAMES:assert np.array_equal(ranks[a],b[a])
    how=np.stack([ids%672,ids//672,np.ones_like(ids)],1)@np.linalg.inv(k[i].astype(float)).T@K[i].astype(float).T
    np.testing.assert_allclose(how[:,:2]/how[:,2:],p,atol=.002,rtol=0)
    return ids,p,v,ranks
def metric(x,d):
    base=np.abs(x);e=np.abs(x+d)
    plus=lambda u:float(np.sum(u,dtype=np.float64))
    count=lambda u:int(np.count_nonzero(u))
    c=np.minimum(base,20.);q=np.minimum(e,20.)
    row=dict(L0=plus(c),L=plus(q),dl=plus(q-c),raw=plus(e-base),abs_step=plus(abs(d)),sq=plus((q-c)**2),
        closer=count(e<base),farther=count(e>base),toward=count(d*x<0),overshoot=count((e>base)&(d*x<0)),
        best=plus(np.minimum(np.abs(x-d),np.minimum(e,base))-base))
    for k in (1,5):
        hit=base<=k;after=e<=k
        row.update({f"origin{k}":count(hit),f"rescued{k}":count(~hit&after),f"broken{k}":count(hit&~after)})
    return row
def score(n,device,h):
    tic=time.monotonic();q,z,k,K=verify(n,device,h);dest=A.root(n,"score")
    gths={};rows=[];overlap=[];parts=[]
    for i,vv in enumerate(A.L.VIEWS):
        t,gh=referee(n,vv);gths[str(vv)]=gh
        assert t.shape==(1200,1600) and np.isfinite(t).all() and np.median(t[t>0])>100
        for mode in A.MODES:
            ids,p,v,ranks=data(n,i,mode,k,K)
            raw=z[i].reshape(-1)[ids].astype(float)*1000.
            d=v[:,1].astype(float)
            for label,(ok,y) in truth(t,p).items():
                total=int(ok.sum());assert total>50
                x=raw-y
                ref=dict(scan=n,view=vv,mode=mode,depth=label,pool=len(x),valid=total,base=float(np.minimum(abs(x[ok]),20.).sum()))
                for rate in (1,5,20,100):
                    size=len(x)*rate//100
                    selected={a:rank[:size] for a,rank in ranks.items()}
                    both=np.intersect1d(selected["Dual"],selected["Tri"],assume_unique=True)
                    for method,idx in selected.items():
                        idx=idx[ok[idx]]
                        for mul in (1,-1):
                            rows.append(dict(**ref,rate=rate,method=method,sign=mul,count=size,evaluated=len(idx),
                                      **metric(x[idx],mul*d[idx])))
                    if rate==5:
                        for name,index in [("Shared",both),("Veto",np.setdiff1d(selected["Dual"],both,assume_unique=True)),
                                           ("New",np.setdiff1d(selected["Tri"],both,assume_unique=True))]:
                            j=index[ok[index]]
                            overlap.append(dict(**ref,kind=name,count=len(index),evaluated=len(j),**metric(x[j],d[j])))
                if mode=="Plane" and label=="Smooth":
                    bins=[("all",ok),("positive",ok&(v[:,2:5].min(1)>0)),("ab_only",ok&(v[:,2:4].min(1)>0)&(v[:,4]<=0)),
                         ("oppose",ok&(v[:,2:4].min(1)<=0)&(v[:,4]>0)),("weak",ok&(v[:,2:4].min(1)<=0)&(v[:,4]<=0))]
                    for a,b in bins:
                        parts.append(dict(**ref,kind=a,evaluated=int(b.sum()),**metric(x[b],d[b])))
    req=dict(scan=n,lock=h,receipt=q["pins"][str(n)],truth=gths,readout=rec.sha(Path(__file__)),views=list(A.L.VIEWS))
    assert len(rows)==384 and len(overlap)==36 and len(parts)==15
    files=[]
    for name,m in [("metrics",rows),("replace",overlap),("parts",parts)]:
        f=dest/(name+".csv");rec.table(f,m);files.append(f)
    rec.put(dest/"request.json",req);files.append(dest/"request.json")
    rec.seal(dest,req,files,elapsed=time.monotonic()-tic);rec.verify(dest,req)
    for a in A.NAMES:
        s=[r for r in rows if r["mode"]=="Plane" and r["depth"]=="Smooth" and r["rate"]==5 and r["sign"]==1 and r["method"]==a]
        print("S1_DATA",n,a,sum(r["evaluated"] for r in s),sum(r["dl"] for r in s)/sum(r["valid"] for r in s),sum(r["rescued1"]-r["broken1"] for r in s),flush=True)
if __name__=="__main__":
    assert __debug__ and sys.argv[1]==LOCK
    torch.set_num_threads(2)
    for g,ns in A.GP.items():
        for n in ns:score(n,g,LOCK)
