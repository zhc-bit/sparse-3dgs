"""46S7C. Independent CPU readout on frozen witness votes, with explicit matching by motion size."""
from pathlib import Path
from scipy.spatial import cKDTree
from . import r46_witnesscheck as V,r43_record as rec
import numpy as np,sys,torch,cv2,time,csv,gc
T=V.T;A=V.A;E=V.E
ROOT=rec.checked(rec.base(46)/"results/46S7C-votes/v1")
PIN="0be93eed374408c535acf7cf6b8857b3eac827d5ffda4ec9e74fb5798f053bff"
def score(n,g):
    tic=time.monotonic();d=ROOT/f"scan{n}"
    book=rec.read(T.folder(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**T.config())
    p=T.folder(n);rec.match(p/"verified.json",book["pins"][str(n)])
    req,b,x,faces,cam,m,t,r=T.source(n,g);meta=rec.verify(p,req)
    with np.load(p/"steps.npz",allow_pickle=False) as f:shared=f["Shared"]
    with np.load(p/"voting.npz",allow_pickle=False) as f:votes=f["votes"]
    assert votes.shape==shared.shape==(int(m.sum()),3)
    prev=T.folder(n,"score");proof=rec.verify(prev)
    assert proof["request"]["pin"]==PIN and proof["meters_verified"]
    with (prev/"results.csv").open() as stream:
        old,=[r for r in csv.DictReader(stream) if r["kind"]=="Vertex" and r["arm"]=="Shared"]
    info=dict(scan=n,prior=PIN,input=rec.sha(p/"verified.json"),baseline=rec.sha(prev/"verified.json"),truth=E.ground(n),
                 bins=[.1,.2,.3,.4],script=rec.sha(Path(__file__)))
    if (d/"verified.json").exists():rec.verify(d,info);return
    rec.put(d/"request.json",info);loc=E.dataset(n);obs=V.U.loadmat(loc/f"ObsMask/ObsMask{n}_10.mat")
    visible=V.U.P.visible(obs,x);count=visible.sum()
    assert count==int(old["count"])
    x=x[m];cam=cam[m];seed=t[m]!=0.;norm=T.norm(shared)
    mask=(norm>0.)&visible[m]
    x=x[mask];cam=cam[mask];seed=seed[mask];votes=votes[mask];motion=norm[mask]
    y=x+shared[mask]
    cloud=V.U.o.io.read_point_cloud(str(loc/f"Points/stl/stl{n:03d}_total.ply"))
    tree=cKDTree(np.array(cloud.points));del cloud
    olddist=tree.query(x,k=1,eps=0,workers=2)[0];newdist=tree.query(y,k=1,eps=0,workers=2)[0]
    delta=newdist-olddist;difference=abs(delta.sum()-float(old["rawsum"]))
    print("S7C_TEST",n,len(x),difference,flush=True)
    assert difference<1.e-5
    assert (abs(delta)<=motion+1.e-8).all()
    valid=votes[:,0]==1.;gain=votes[:,1];rank=np.searchsorted(info["bins"],motion,side="right")
    masks=dict(Yes=valid&(gain>0),No=valid&(gain<0),Tie=valid&(gain==0),Invalid=~valid)
    assert ((sum(x.astype(int) for x in masks.values()))==1).all()
    cells=[];summary=[];bygroup=[]
    for label,obj in (("Seed",seed),("Other",~seed)):
        def make(sub,action,i=-1,j=-1):
            h=masks[action]&sub
            return dict(scan=n,role=label,view=i,band=j,signal=action,eligible=count,n=int(h.sum()),motion=motion[h].sum(),
                pre=olddist[h].sum(),change=delta[h].sum(),near=int((delta[h]<0.).sum()),far=int((delta[h]>0.).sum()),
                net1=int((newdist[h]<=1.).sum()-(olddist[h]<=1.).sum()),net5=int((newdist[h]<=5.).sum()-(olddist[h]<=5.).sum()))
        for action in masks:summary.append(make(obj,action))
        matched=0;check=np.zeros((2,3))
        for i in range(3):
            for j in range(5):
                subset=obj&(cam==i)&(rank==j)
                pair=[make(subset,k,i,j) for k in ("Yes","No")];cells.extend(pair)
                w=min(t["n"] for t in pair)
                if not w:continue
                matched+=w
                for k,e in enumerate(pair):
                    check[k]+=np.array([e["change"],e["near"],e["motion"]])*w/e["n"]
        assert matched>0
        for code,a in zip(("Yes","No"),check):
            bygroup.append(dict(scan=n,role=label,signal=code,n=matched,delta=a[0]/matched,better=a[1]/matched,motion=a[2]/matched))
    assert sum(r["n"] for r in summary)==len(x) and abs(sum(r["change"] for r in summary)-delta.sum())<1.e-7
    assert all(sum(r[k] for r in summary)==int(old[u]) for k,u in [("net1","n1"),("net5","n5")])
    files=[d/"request.json"]
    for kind,rows in [("summary",summary),("cells",cells),("matched",bygroup)]:
        f=d/(kind+".csv");rec.table(f,rows);files.append(f)
    rec.seal(d,info,files,error=difference,seconds=time.monotonic()-tic);rec.verify(d,info)
    print("S7C_DONE",n,*[round(r["delta"],7) for r in bygroup[-2:]],flush=True)
if __name__=="__main__":
    assert __debug__ and sys.argv[1] in A.GP
    torch.set_num_threads(1);cv2.setNumThreads(1);g=sys.argv[1]
    for n in A.GP[g]:score(n,g);gc.collect()
