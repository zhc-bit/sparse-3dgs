"""Post-lock geometric inspection. Constant support, exact topology, no refit."""
from . import r46_selfsweep as T,r46_edgepair as P,r43_record as rec,r46_fifteen_eval as E
from .r6_dtu_nvrtc import Engine
from pathlib import Path
from scipy.io import loadmat
import numpy as np,torch,cv2,sys,os,gc,time,tempfile
import open3d as o
S=T.S
PIN="3de8e294578f6bb467054308555ef5c42bd69c687eeb2d66e0dbafded836cc79"
def get(n,g):
    d=T.folder(None,"lock");rec.match(d/"verified.json",PIN);m=rec.verify(d)["request"]
    assert m==dict(pins=m["pins"],**T.config()) and set(map(int,m["pins"]))==set(T.A.DEV)
    p=T.folder(n);rec.match(p/"verified.json",m["pins"][str(n)])
    req,z,k,e,seed,_=T.data(n,g);q=rec.verify(p,req)
    with np.load(p/"steps.npz",allow_pickle=False) as a:
        arrays=dict(Sparse=seed,**{x:a[x] for x in T.ARMS});region=a["region"]
    for a in arrays.values():assert np.isfinite(a).all() and np.all(a[~region]==0.)
    return q["meshes"],z,k,e,arrays,region
def rel(b,p,sel,weights=None):
    mask=sel;w=np.ones_like(b) if weights is None else weights
    before=b[mask];after=p[mask];ww=w[mask];assert mask.any()
    base=float(ww@before/ww.sum());now=float(ww@after/ww.sum())
    return dict(count=len(ww),area=float(ww.sum()),base=base,new=now,gain=now-base,rawsum=float((ww*(after-before)).sum()),
            n1=int((after<=1.).sum()-(before<=1.).sum()),n5=int((after<=5.).sum()-(before<=5.).sum()))
def ref(n,z,k):
    _,_,_,_,K,_=T.A.source(n)
    valid=[];offset=[];proof=[]
    for i,c in enumerate(T.A.L.VIEWS):
        y,x=np.indices(z[i].shape)
        p=np.column_stack((x.ravel(),y.ravel(),np.ones(x.size)))@np.linalg.inv(k[i].astype(float)).T@K[i].astype(float).T
        p=p[:,:2]/p[:,2:]
        v,h=P.M.referee(n,c);proof.append(h)
        ok,t=P.M.truth(v,np.clip(p,0.,[1598.999,1198.999]))["Smooth"]
        ok&=(p>=0.).all(1)&(p<[1599,1199]).all(1)
        valid.append(ok.reshape(z[i].shape))
        offset.append((z[i].ravel().astype(float)*1e3-t).reshape(z[i].shape))
    return np.stack(valid),np.stack(offset),proof
def run(n,g):
    tic=time.monotonic();meshes,z,k,e,arrays,region=get(n,g)
    d=T.folder(n,"score");p=T.folder(n)
    ok,u,truth=ref(n,z,k);gt=E.ground(n)
    req=dict(scan=n,pin=PIN,receipt=rec.sha(p/"verified.json"),source=truth,gt=gt,script=rec.sha(Path(__file__)))
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    root=E.dataset(n);obs=loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    stl=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points)
    eng=Engine("cuda",d);eng.fit(stl)
    def nearest(x):return eng.kneighbors(x,n_neighbors=1,return_distance=True)[0].reshape(-1)
    blocks,ids,cams=S.build_indices(z,k,e)
    x,f=S.M.merge(blocks);x*=1000.
    pos=np.concatenate([region[i].ravel()[idx] for i,idx in enumerate(ids)])
    v0=P.visible(obs,x);c0=x[f].mean(1);fc=P.visible(obs,c0)
    n0=S.normals(x,f);a0=np.linalg.norm(n0,axis=1)*.5
    den=pos[f].any(1)
    original=nearest(x[v0]);base=nearest(c0[fc]);fixed=v0&pos
    rows=[];shape=[];digests=[]
    for key,step in arrays.items():
        alt=[(S.M.points(cams[i],z[i].astype(float)+step[i]*.001)[ids[i]],b[1]) for i,b in enumerate(blocks)]
        y,h=S.M.merge(alt);assert np.array_equal(h,f)
        with tempfile.TemporaryDirectory(dir=d) as tmp:assert S.M.write_mesh(Path(tmp)/"m.ply",alt)["sha"]==meshes[key]
        y*=1000.;assert np.array_equal(x[~pos],y[~pos])
        c=y[f].mean(1)
        n1=S.normals(y,f);a1=np.linalg.norm(n1,axis=1)*.5
        dot=(n0*n1).sum(1);assert a0.min()>0 and a1.min()>0
        angle=np.rad2deg(np.arccos(np.clip(dot/(4.*a0*a1),-1.,1.)))
        def add(kind,r):rows.append(dict(scan=n,arm=key,kind=kind,**r))
        val=nearest(y[v0]);center=nearest(c[fc])
        add("Vertex",rel(original,val,np.ones(len(val),bool)))
        add("VertexIn",rel(original,val,pos[v0]))
        add("Center",rel(base,center,np.ones(len(center),bool),a0[fc]))
        add("CenterIn",rel(base,center,den[fc],a0[fc]))
        add("Source",rel(np.minimum(abs(u),20.),np.minimum(abs(u+step),20.),ok&region))
        shape.append(dict(scan=n,arm=key,vertices=len(x),faces=len(f),count=int(fixed.sum()),mask=int(pos.sum()),
            moved=int((abs(step)>.001).sum()),avgmm=float(abs(step[region]).mean()),maxmm=float(abs(step).max()),
            angle=float(angle.max()),p99=float(np.quantile(angle[den],.99)),area=float(a1.sum()/a0.sum()-1),
            gt60=int((angle>60.).sum()),gt90=int((angle>90.).sum()),area60=float(a0[angle>60.].sum()/a0.sum()),
            area90=float(a0[angle>90.].sum()/a0.sum())))
        print("S6B_MAP",n,key,round(rows[-5]["gain"],7),round(rows[-3]["gain"],7),round(angle.max(),2),shape[-1]["gt60"],flush=True)
        del y,h,c,n1,a1,val,center,alt
    files=[d/"request.json"]
    for name,r in [("results",rows),("angles",shape)]:
        f=d/(name+".csv");rec.table(f,r);files.append(f)
    rec.seal(d,req,files,seconds=time.monotonic()-tic);rec.verify(d,req)
if __name__=="__main__":
    g=os.environ["CUDA_VISIBLE_DEVICES"];assert __debug__ and g in T.A.GP and sys.argv[1]==PIN
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for v,ns in T.A.GP.items():
        for n in ns:rec.verify(T.folder(n))
    for n in T.A.GP[g]:run(n,g);gc.collect();torch.cuda.empty_cache()
