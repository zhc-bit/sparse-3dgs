"""Score frozen world-space meshes in mm. Recompute all dimensional diagnostics with unit checks."""
from . import r46_jointspace as T,r46_supportread as U,r43_record as rec
from pathlib import Path
import numpy as np,torch,cv2,csv,gc,sys,os,tempfile,time
E=U.E;S=T.S;A=T.A
PIN="bf722f1818789561e7b7eee495c6dd6ce79790ded3ff9bdbecf55deb21221e85"
def get(n,g):
    meta=rec.read(T.folder(None,"lock")/"verified.json",PIN)["request"]
    assert meta==dict(pins=meta["pins"],**T.config()) and set(map(int,meta["pins"]))==set(A.DEV)
    root=T.folder(n);rec.match(root/"verified.json",meta["pins"][str(n)])
    q,b,x,f,i,m,t,r=T.source(n,g);u=rec.verify(root,q)
    bank={}
    with np.load(root/"steps.npz",allow_pickle=False) as z:
        assert set(z.files)==set(T.ARMS)
        for k in T.ARMS:
            v=np.zeros_like(x);v[m]=z[k];bank[k]=v
    with (root/"shapes.csv").open() as stream:saved={a["arm"]:a for a in csv.DictReader(stream)}
    assert set(saved)==set(T.ALL)==set(u["meshes"])
    return u,b,x,f,m,T.expand(bank),saved
def run(n,g):
    tic=time.monotonic();d=T.folder(n,"score")
    model,b,x,f,m,bank,saved=get(n,g);root=E.dataset(n)
    q=dict(scan=n,pin=PIN,receipt=rec.sha(T.folder(n)/"verified.json"),gt=E.ground(n),script=rec.sha(Path(__file__)))
    if (d/"verified.json").exists():rec.verify(d,q);return
    rec.put(d/"request.json",q)
    mat=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    stl=np.asarray(U.o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points).copy()
    eng=U.Engine("cuda",d);eng.fit(stl)
    def nn(p):return eng.kneighbors(p,n_neighbors=1,return_distance=True)[0].reshape(-1)
    a=x[f].mean(1);v0=U.P.visible(mat,x);w0=U.P.visible(mat,a)
    base=nn(x[v0]);origin=nn(a[w0])
    nv=S.normals(x,f);w=T.norm(nv);assert w.min()>0
    rows=[];measures=[];cache={}
    for k,v in bank.items():
        alt=T.alter(b,v)
        with tempfile.TemporaryDirectory(dir=d) as tmp:assert S.M.write_mesh(Path(tmp)/"s.ply",alt)["sha"]==model["meshes"][k]
        y,tri=S.M.merge(alt);assert np.array_equal(tri,f)
        y*=1000.;assert np.array_equal(y[~m],x[~m]) and np.max(abs((y-x)-v))<1.e-9
        moved=T.norm(v)>0;affected=moved[f].any(1);s=y[f].mean(1)
        now=S.normals(y,f);w1=T.norm(now);assert w1.min()>0.
        angle=np.rad2deg(np.arccos(np.clip((nv*now).sum(1)/(w*w1),-1.,1.)))
        t=saved[k]
        # S.assess historically receives metre coordinates, while this predictor uses millimetres.
        corrected=S.assess(x*.001,y*.001,f,moved)
        for name in ("area_m2","touched_m2","updated_m2","mean_mm","max_mm"):
            factor=1.e6 if name.endswith("m2") else 1.e3
            assert np.isclose(float(t[name])/factor,corrected[name],rtol=1.e-9,atol=1.e-10)
        assert int(t["flipped"])==corrected["flipped"] and int(t["over60"])==corrected["over60"]
        assert np.isclose(corrected["max_mm"],T.norm(v).max(),atol=1.e-9)
        code=model["meshes"][k]
        if code in cache:yy,cc=cache[code]
        else:
            yy=base.copy();cc=origin.copy();yy[moved[v0]]=nn(y[v0&moved]);cc[affected[w0]]=nn(s[w0&affected])
            if list(model["meshes"].values()).count(code)>1:cache[code]=(yy,cc)
        def add(kind,r):rows.append(dict(scan=n,arm=k,kind=kind,**r))
        add("Vertex",U.rel(base,yy,np.ones(len(base),bool)))
        add("VertexIn",U.rel(base,yy,m[v0]))
        add("Center",U.rel(origin,cc,np.ones(len(origin),bool),.5*w[w0]))
        add("CenterIn",U.rel(origin,cc,m[f].any(1)[w0],.5*w[w0]))
        measures.append(dict(scan=n,arm=k,angle=float(angle.max()),p99=float(np.quantile(angle[affected],.99)),
             area=float(w1.sum()/w.sum()-1.),mass=T.norm(v).sum(),**corrected))
        print("S7A_SCAN",n,k,round(rows[-4]["gain"],7),round(rows[-2]["gain"],7),round(angle.max(),2),flush=True)
        del y,tri,alt,now,s,yy,cc
    files=[d/"request.json"]
    for name,tab in [("results",rows),("measure",measures)]:
        p=d/(name+".csv");rec.table(p,tab);files.append(p)
    rec.seal(d,q,files,meters_verified=True,seconds=time.monotonic()-tic);rec.verify(d,q)
if __name__=="__main__":
    assert __debug__ and sys.argv[1]==PIN
    g=os.environ["CUDA_VISIBLE_DEVICES"];assert g in A.GP
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for n in A.DEV:rec.verify(T.folder(n))
    for n in A.GP[g]:run(n,g);gc.collect();torch.cuda.empty_cache()
