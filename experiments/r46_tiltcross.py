"""46S4E. Replay both fixed samplers at the same vertex or barycentric locations in both surfaces."""
from pathlib import Path
import os,sys,gc,time,hashlib
import numpy as np,torch,open3d as o
from scipy.io import loadmat
from . import r46_edgepair as P,r46_tiltmesh as B,r43_record as rec,r46_fifteen_eval as E
from .dtu_fast_samples import pattern
from .dtueval_chunked import fingerprint
from .r6_dtu_nvrtc import Engine
from .r7_audit import hist
S=B.S
PIN=B.U.PIN
BASE=rec.checked(rec.base(46)/"results/46S4E-cross/v1")
def pairgrid(vertices,faces,moved):
    tri=vertices[faces];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0]
    ar=np.linalg.norm(np.cross(a,b),axis=1);use=ar>0
    if not use.any():raise ValueError("No positive-area triangle")
    origin=tri[use,0];a=a[use];b=b[use]
    la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
    spacing=.2*np.sqrt(la*lb/ar[use])
    bins=np.column_stack((np.floor(la/spacing),np.floor(lb/spacing))).astype(np.int64)
    pairs,inverse=np.unique(bins,axis=0,return_inverse=True);inverse=inverse.reshape(-1)
    lengths=np.array([sum(len(x) for x,_ in pattern(int(nx),int(ny))) for nx,ny in pairs],dtype=np.int64)
    offsets=len(vertices)+np.r_[0,np.cumsum(lengths[inverse])]
    output=np.empty((int(offsets[-1]),3),np.float64);output[:len(vertices)]=vertices
    other=np.empty_like(output);other[:len(vertices)]=moved
    dest=moved[faces[use]];u0=dest[:,0];u1=dest[:,1]-u0;u2=dest[:,2]-u0
    order=np.argsort(inverse,kind="stable");stops=np.r_[0,np.cumsum(np.bincount(inverse))]
    for k,(nx,ny) in enumerate(pairs):
        if not lengths[k]:continue
        ids=order[stops[k]:stops[k+1]];written=0
        for x,y in pattern(int(nx),int(ny)):
            width=len(x);batch=max(1,100000//width);local=np.arange(width)
            for j in range(0,len(ids),batch):
                m=ids[j:j+batch]
                data=a[m,None,:]*x[None,:,None]+b[m,None,:]*y[None,:,None]+origin[m,None,:]
                output[offsets[m,None]+written+local]=data
                other[offsets[m,None]+written+local]=u1[m,None,:]*x[None,:,None]+u2[m,None,:]*y[None,:,None]+u0[m,None,:]
            written+=width
        if written!=lengths[k]:raise ValueError("Changed sampling grid")
    return output,other

def readout(n,arm):
    root=E.GEO/f"scan{n}/K5" if arm=="K5" else S.folder(n,"score")/"Spread"
    mesh=E.OUT/f"fixed-{n}-c1/cold/products/surface.ply" if arm=="K5" else S.folder(n)/"Spread.ply"
    a=rec.read(root/"proof.json");m=rec.read(root/"verified.json",a["verified"])["row"]
    comp=rec.read(root/"visual-pack.json")
    assert comp["proof"]==rec.sha(root/"proof.json") and comp["input"]==rec.sha(mesh)==m["mesh"]
    z=rec.match(root/"visual-pack.npz",comp["payload"])
    y=rec.read(root/"output/dtueval-trace.json",a["out"]["dtueval-trace.json"])
    assert y["inputs"]["seed"]==23 and y["inputs"]["mesh"]==m["mesh"]
    g=o.io.read_triangle_mesh(str(mesh));g.scale(1.e3,center=(0.,0.,0.))
    x=np.array(g.vertices);t=np.array(g.triangles)
    return dict(x=x,t=t,comp=z,trace=y,row=m)
def score(engine,raw,obs,stl,valid,touched,trace=None):
    bb=obs["BB"].astype(np.float32)
    ok=((raw>=bb[:1]-60)&(raw<bb[1:]+120)).all(1)
    inside=raw[ok];grid=np.around((inside-bb[:1])/obs["Res"]).astype("i4")
    mask=obs["ObsMask"];yes=((grid>=0)&(grid<np.array(mask.shape)[None])).all(1)
    vis=mask[tuple(grid[yes].T)].astype(bool)
    query=inside[yes][vis]
    touch=touched[ok][yes][vis]
    del grid
    s=[]
    for name,ref,z in [("d2s",stl,query),("s2d",inside,stl[valid])]:
        d=engine.fit(ref).kneighbors(z,n_neighbors=1,return_distance=True)[0].ravel()
        if trace is not None:
            wanted=trace["dist_"+name]
            assert fingerprint(d.reshape(*wanted["shape"]))==wanted
        now=hist(d)
        summary=dict(direction=name,count=len(d),keep=now["keep"],cap20=now["cap20"],bad=now["bad"],hit1=now["F1"],hit5=now["F5"])
        if name=="d2s":
            for key,flag in [("touch",touch),("remain",~touch)]:
                g=flag&(d<20)
                summary.update({key+"_seen":int(flag.sum()),key+"_kept":int(g.sum()),key+"_sum":float(d[g].sum())})
        s.append(summary)
    return s
def run(n):
    dest=BASE/f"scan{n}";dest.mkdir(parents=True,exist_ok=True);tic=time.monotonic()
    B.get(n,PIN);gt=E.ground(n)
    path=E.dataset(n);obs=loadmat(path/f"ObsMask/ObsMask{n}_10.mat")
    plane=loadmat(path/f"ObsMask/Plane{n}.mat")["P"]
    cloud=o.io.read_point_cloud(str(path/f"Points/stl/stl{n:03d}_total.ply"))
    stl=np.array(cloud.points);del cloud
    valid=((plane.reshape(1,4)*np.c_[stl,np.ones(len(stl))]).sum(-1)>0)
    arms=("K5","Spread");bank={k:readout(n,k) for k in arms}
    assert np.array_equal(bank["K5"]["t"],bank["Spread"]["t"])
    req=dict(scan=n,lock=PIN,truth=gt,arms=list(arms),packs={k:rec.sha(v["comp"]) for k,v in bank.items()},script=rec.sha(Path(__file__)))
    if (dest/"verified.json").exists():
        rec.verify(dest,req);return
    rec.put(dest/"request.json",req)
    rows=[];counts=[];engine=Engine("cuda",dest)
    for j,key in enumerate(arms):
        v=bank[key];other=arms[1-j]
        raw,moved=pairgrid(v["x"],v["t"],bank[other]["x"])
        assert len(raw)==v["trace"]["raw_sample_count"] and np.isfinite(moved).all()
        with np.load(v["comp"],allow_pickle=False) as mask:
            index=np.arange(len(raw),dtype=np.int64);np.random.default_rng(23).shuffle(index,axis=0)
            saved=index[np.unpackbits(mask["bits"],count=len(raw)).astype(bool)]
        assert fingerprint(raw[saved])==v["trace"]["data_down"]
        del index
        diff=np.any(raw!=moved,axis=1)
        counts.append(dict(scan=n,sampler=key,total=len(raw),affected=int(diff.sum()),kept=len(saved),selected=int(diff[saved].sum())))
        for method,field in ((key,raw),(other,moved)):
            a=score(engine,field[saved],obs,stl,valid,diff[saved],v["trace"] if method==key else None)
            for x in a:
                if method==key:assert abs(x["keep"]-v["row"][x["direction"]+"_keep"])<1e-10
                rows.append(dict(scan=n,sampler=key,geometry=method,**x))
            print("S4E_CELL",n,key,method,a[0]["keep"],a[1]["keep"],flush=True)
        del raw,moved,field,saved,diff
        gc.collect()
    assert len(rows)==8
    files=[dest/"request.json"]
    for l,t in [("scores",rows),("pools",counts)]:
        f=dest/(l+".csv");rec.table(f,t);files.append(f)
    rec.seal(dest,req,files,seconds=time.monotonic()-tic);rec.verify(dest,req)
    print("S4E_VERIFIED",n,rec.sha(dest/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__ and B.GPU in S.A.GP
    torch.set_num_threads(2)
    for n in S.A.GP[B.GPU]:run(n)
