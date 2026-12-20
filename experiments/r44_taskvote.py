"""45D14. A real-versus-swapped consistency veto on frozen Local donor groups, no reference data."""
from . import r44_mergepair as M,r44_spaceadd as A
from .r44_spaceadd import X,rec,L,R,DEV,np,rk,argparse,Path
import os,hashlib
PARENT="3286d4edab4e189365b7c3b12d2ba56641dd7a5e04c56464446839845a011405"
TAG="f17aLocalLow"
BASE="133726e2d2c76bcbb8c06d13ff61ab0c35ff917945be0c77b9fd03145571445a"
HOME=rec.checked(rec.base(44)/"results/44F-taskvote/vote1")
MODES=("Evidence","Random")
def data(n):
    assert n in DEV and M.BASE==BASE
    t=X.root(TAG)/"Long"/"sealed";rec.match(t/"verified.json",PARENT)
    f=rec.verify(t)["request"]
    assert f["key"]=="Long" and f["tag"]==TAG
    d=X.folder(TAG,n,"Long");rec.match(d/"verified.json",f["pins"][str(n)])
    rec.verify(d)
    raw=rk.arr(d/"layer.npz");tasks=rk.arr(d/"selection.npz")["task"]
    root=M.X.folder("d10a");p=root/"sealed"
    rec.match(p/"verified.json",BASE);obj=rec.verify(p)
    p=root/f"scan{n}";rec.match(p/"verified.json",obj["request"]["pins"][str(n)])
    w=rec.verify(p);x=rk.arr(p/"candidates.npz");e=rk.arr(p/"checks.npz")
    assert L.digest(x)==w["actions"] and L.digest(e)==w["evidence"]
    ix=raw["ix"];ids=raw["row"]
    assert len(ix)==len(np.unique(ids)) and len(ix)>0
    assert np.array_equal(ids,x["id"][ix]) and np.array_equal(raw["q0"],x["x"][ix])
    assert np.array_equal(tasks,x["task"][ix])
    j=ids//1920000
    assert np.array_equal(j,x["donor"][ix])
    scores={}
    for lab in ("true","swap"):
        scores[lab]=np.logical_or(*[e[z+lab+"pass"][ix] for z in ("fit","check")])
    return dict(id=ids,x=raw["q0"],ix=ix,donor=j,bank=x["bank"][ix],task=tasks,**scores)
def select(n):
    a=data(n);ids=a["id"]%1920000
    cells=np.stack(((ids//1600)//17,(ids%1600)//17),axis=1)
    voted=np.zeros(len(ids),bool);rows=[];counts=[]
    for task,side in np.unique(np.stack([a["task"],a["donor"]],1),axis=0):
        mask=(a["task"]==task)&(a["donor"]==side)
        tiles,group=np.unique(cells[mask],axis=0,return_inverse=True)
        votes=[len(np.unique(group[a[k][mask]])) for k in ("true","swap")]
        voted[mask]=votes[0]>=votes[1]
        rows.append(dict(scan=n,task=int(task),side=int(side),n=int(mask.sum()),tiles=len(tiles),true_block=votes[0],
                         swap_block=votes[1],keep=int(votes[0]>=votes[1])))
    random=np.zeros(len(ids),bool)
    for side in (0,1):
        for origin in (0,1):
            idx=np.flatnonzero((a["donor"]==side)&(a["bank"]==origin))
            seed=int(hashlib.sha256(f"4514.{n}.{side}.{origin}".encode()).hexdigest()[:16],16)
            k=int(voted[idx].sum())
            random[np.random.default_rng(seed).choice(idx,size=k,replace=False)]=True
            assert int(random[idx].sum())==k
            counts.append(dict(scan=n,side=side,bank=origin,n=len(idx),keep=k,seed=seed))
    assert random.sum()==voted.sum() and sum(len0["n"] for len0 in counts)==len(ids)
    return dict(Evidence=voted,Random=random,**a),rows,counts
def signature():
    return dict(code=rec.sha(Path(__file__)),base=BASE,parent=PARENT,grid=17,seed=4514,
            previous=rec.sha(Path(M.X.__file__)),loader=rec.sha(Path(A.__file__)))
def freeze():
    q=signature();rows=[];counts=[];seals={}
    rec.put(HOME/"request.json",q);files=[HOME/"request.json"]
    for n in DEV:
        a,t,f=select(n);rows+=t;counts+=f
        d=HOME/f"scan{n}.npz";rk.pack(d,**a);files.append(d)
        seals[str(n)]=L.digest(a);assert L.digest(rk.arr(d))==seals[str(n)]
        print("D14_PLAN",n,len(a["id"]),int(a["Evidence"].sum()),len(t),sum(r["keep"] for r in t),
           int(np.sum(a["Random"]!=a["Evidence"])),sum(r["true_block"] for r in t),sum(r["swap_block"] for r in t),flush=True)
    for k,u in (("votes",rows),("counts",counts)):
        p=HOME/(k+".csv");rec.table(p,u);files.append(p)
    rec.seal(HOME,q,files,plans=seals);rec.verify(HOME,q)
    print("D14_SEALED",rec.sha(HOME/"verified.json"),flush=True)
def get(n):
    pin=os.environ["R44_D14_SEAL"];rec.match(HOME/"verified.json",pin);q=rec.verify(HOME,signature())
    a=rk.arr(HOME/f"scan{n}.npz")
    assert q["plans"][str(n)]==L.digest(a)==L.digest(select(n)[0])
    return a,pin
if __name__=="__main__":assert __debug__;freeze()
