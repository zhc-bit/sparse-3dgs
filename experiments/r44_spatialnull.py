"""44F20b. Matched-count randomized controls on the original D14 frozen proposals."""
from . import r44_taskvote as P
from .r44_taskvote import rec,X,np,hashlib,rk,L,Path,DEV,os
from unittest.mock import patch
HOME=rec.checked(rec.base(44)/"results/44F-taskvote/null1")
MODES=tuple(f"I{i:02d}" for i in range(2,21))+tuple(f"S{i:02d}" for i in range(1,21))
def signature():
    return dict(prior=os.environ["R44_D14_SEAL"],code=rec.sha(Path(__file__)),sel=rec.sha(Path(P.__file__)),
                grid=17,namespace="4514b",policies=list(MODES))
def key(pixels):
    x=pixels%1600;y=pixels//1600
    assert x.min()>=0 and x.max()<1600 and y.min()>=0 and y.max()<1200
    return sum((((x>>i)&1)+2*((y>>i)&1))<<(2*i) for i in range(11))
def derive(n):
    with patch.object(X,"KEYS",("Long",)):a,pin=P.get(n)
    masks={};rows=[]
    for mode in MODES:
        target=np.zeros(len(a["id"]),bool)
        for side in (0,1):
            for origin in (0,1):
                idx=np.flatnonzero((a["donor"]==side)&(a["bank"]==origin))
                seed=int(hashlib.sha256(f"4514b.{mode}.{n}.{side}.{origin}".encode()).hexdigest()[:16],16)
                gen=np.random.default_rng(seed)
                k=int(a["Evidence"][idx].sum())
                offset=-1
                if mode[0]=="I":target[gen.choice(idx,size=k,replace=False)]=True
                elif len(idx):
                    pix=a["id"][idx].astype(np.int64)%1920000
                    order=idx[np.argsort(key(pix),kind="stable")]
                    offset=int(gen.integers(len(idx)))
                    target[order]=np.roll(a["Evidence"][order],offset)
                assert int(target[idx].sum())==k
                rows.append(dict(scan=n,mode=mode,side=side,bank=origin,n=len(idx),kept=k,offset=offset,
                       changed=int(np.sum(target[idx]!=a["Evidence"][idx])),seed=seed))
        assert target.sum()==a["Evidence"].sum();masks[mode]=target
    return a,masks,rows
def freeze():
    q=signature();assert len(MODES)==39
    rec.put(HOME/"request.json",q);files=[HOME/"request.json"];seals={};rows=[]
    for n in DEV:
        a,m,r=derive(n);rows+=r
        p=HOME/f"scan{n}.npz";rk.pack(p,**m);files.append(p)
        seals[str(n)]=L.digest(m);assert seals[str(n)]==L.digest(rk.arr(p))
        print("NULL_SAMPLE",n,len(a["id"]),int(a["Evidence"].sum()),len(set(x.tobytes() for x in m.values())),flush=True)
    p=HOME/"draws.csv";rec.table(p,rows);files.append(p)
    rec.seal(HOME,q,files,plans=seals);rec.verify(HOME,q)
    print("NULL_LOCK",rec.sha(HOME/"verified.json"),flush=True)
def get(n):
    pin=os.environ["R44_NULL_SEAL"];rec.match(HOME/"verified.json",pin);q=rec.verify(HOME,signature())
    a,m,r=derive(n);z=rk.arr(HOME/f"scan{n}.npz")
    assert q["plans"][str(n)]==L.digest(z)==L.digest(m)
    return dict(a,**z),pin
if __name__=="__main__":assert __debug__;freeze()
