"""46S3. DTU. Restore locked mesh topology before moving any vertices. No evaluation assets."""
from pathlib import Path
import numpy as np,torch,sys,time,os,tempfile,hashlib,cv2
from unittest.mock import patch
from . import r46_edgestep as S,r7_mesh as M,r43_record as rec
A=S.A
ROOT=rec.checked(rec.base(46)/"results/46S3-locked/v1")
PIN="48d5caec23c29256c0a43a3a5ab34aa4eccffc4dcf12c6936f5a2afba68e1557"
ARMS=("Half","Three","Minus")
def folder(n=None,kind="pred"):
    assert kind in ("lock","pred","score") and (n is None)==(kind=="lock")
    if n is None:return rec.checked(ROOT/kind)
    assert n in A.DEV
    return rec.checked(ROOT/kind/f"scan{n}")
def config():
    return dict(script=rec.sha(Path(__file__)),mesh_module=rec.sha(Path(M.__file__)),seal=PIN,rate=20,arms=list(ARMS))
def source(n):
    l=S.folder(None,"lock");rec.match(l/"verified.json",PIN)
    a=rec.verify(l)["request"];assert a==dict(pins=a["pins"],**S.static())
    d=S.folder(n);rec.match(d/"verified.json",a["pins"][str(n)])
    g,=tuple(k for k,v in A.GP.items() if n in v)
    q,z,k,e,data=S.inputs(n,g);proof=rec.verify(d,q)
    p=A.L.OUT/f"fixed-{n}-c1/cold/products/surface.ply";h=A.L.inspect(n)["mesh"];rec.match(p,h)
    req=dict(scan=n,original=h,receipt=a["pins"][str(n)],**config())
    return req,z,k,e,data,d,proof,p
def build_indices(z,k,e):
    blocks=[];used=[];cams=[]
    for i in range(3):
        cam=dict(K=k[i],w2c=e[i]);cams.append(cam)
        with patch.object(M,"points",lambda v,d:np.arange(d.size,dtype=np.int32)):
            ids,t=M.grid_mesh(cam,z[i])
        x=M.points(cam,z[i])[ids]
        assert np.all(np.diff(ids)>0) and np.isfinite(x).all()
        blocks.append((x,t));used.append(ids)
    return blocks,used,cams
def normals(x,t):
    a,b,c=(x[t[:,i]] for i in range(3))
    return np.cross(b-a,c-a)
def assess(old,new,t,moved):
    mask=moved[t].any(1);x=normals(old,t)
    w=np.linalg.norm(x,axis=1);assert w.sum()>0
    orig=x[mask];wo=w[mask];y=normals(new,t[mask]);wn=np.linalg.norm(y,axis=1)
    dot=(orig*y).sum(1);den=wo*wn
    return dict(vertices=len(old),moved=int(moved.sum()),faces=len(t),affected=int(mask.sum()),
         area_m2=float(w.sum()*.5),touched_m2=float(wo.sum()*.5),updated_m2=float(wn.sum()*.5),
         zero=int((wn<1.e-16).sum()),flipped=int((dot<0).sum()),over60=int((dot<.5*den).sum()),
         mean_mm=float(np.linalg.norm(old[moved]-new[moved],axis=1).mean()*1.e3) if moved.any() else 0.,
         max_mm=float(np.linalg.norm(old-new,axis=1).max()*1.e3))
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).view("u1")).hexdigest()
def construct(n,folder_path):
    req,z,k,e,data,d,p,original=source(n);out=folder_path;t0=time.monotonic()
    if (out/"verified.json").exists():return rec.verify(out,req)
    rec.put(out/"request.json",req);files=[out/"request.json"]
    blocks,used,cams=build_indices(z,k,e)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        f=Path(tmp)/"baseline.ply";M.write_mesh(f,blocks)
        assert rec.sha(f)==req["original"] and f.read_bytes()==original.read_bytes()
    shifts=[]
    for i in range(3):
        with np.load(d/f"step-{i}.npz",allow_pickle=False) as u:
            assert p["hashes"][i]==S.proof(n,i,data[i],u["step"],u["geom"])
            j,variants=S.design(n,i,20,data[i],u["step"],u["geom"])
        ix=data[i][0][j]
        assert len(np.unique(ix))==len(ix) and np.isin(ix,used[i]).all()
        shifts.append((ix,dict(Half=variants["Half"],Three=variants["Three"],Minus=-variants["Half"])))
    rows=[];meshes={}
    import open3d as o
    for arm in ARMS:
        alt=[]
        for i in range(3):
            idx,vals=shifts[i];x0,tr=blocks[i]
            a=z[i].astype(float).copy();a.ravel()[idx]+=vals[arm]*.001
            x=M.points(cams[i],a)[used[i]]
            mask=np.isin(used[i],idx);assert np.array_equal(x[~mask],x0[~mask])
            row=assess(x0,x,tr,mask)
            assert row["moved"]==len(idx) and np.isfinite(x).all()
            rows.append(dict(scan=n,arm=arm,camera=A.L.VIEWS[i],**row))
            alt.append((x,tr))
        dst=out/(arm+".ply");assert not dst.exists()
        header=M.write_mesh(dst,alt);files.append(dst)
        x,t=M.merge(alt);g=o.io.read_triangle_mesh(str(dst))
        assert np.array_equal(np.asarray(g.vertices),x) and np.array_equal(np.asarray(g.triangles),t)
        meshes[arm]=dict(sha=header["sha"],triangles=digest(t),faces=len(t),vertices=len(x))
        del g,x,t,alt
    assert len(set(q["triangles"] for q in meshes.values()))==1 and len(set(q["sha"] for q in meshes.values()))==3
    rec.table(out/"stats.csv",rows);files.append(out/"stats.csv")
    rec.seal(out,req,files,meshes=meshes,seconds=time.monotonic()-t0)
    print("S3_READY",n,req["original"][:12],sum(r["moved"] for r in rows[:3]),sum(r["flipped"] for r in rows),flush=True)
    return rec.verify(out,req)
def lock():
    pins={}
    for n in A.DEV:
        d=folder(n);rec.verify(d,source(n)[0]);pins[str(n)]=rec.sha(d/"verified.json")
    des=folder(None,"lock");req=dict(pins=pins,**config());rec.put(des/"request.json",req)
    rec.seal(des,req,[des/"request.json"]);rec.verify(des,req)
    print("S3_LOCK",rec.sha(des/"verified.json"),flush=True)
if __name__=="__main__":
    torch.set_num_threads(2);cv2.setNumThreads(1);assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    if sys.argv[1]=="lock":lock()
    else:
        assert sys.argv[1]=="pred"
        for n in A.GP[sys.argv[2]]:construct(n,folder(n))
