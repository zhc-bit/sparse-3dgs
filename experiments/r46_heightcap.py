"""46T1C. Signed movement with a per-triangle distortion budget and fixed-sample controls."""
from . import r46_planeconfirm as B
from .r46_planeconfirm import rec,A,S,E,U,Path,np,o,torch,cv2,time,sys,gc,cKDTree,norm
PIN="4a7433b607568cc55aa4f510baff7f6d24a252672401cac7d2bcf5069d10c2d4"
ROOT=rec.checked(rec.base(46)/"results/46T1C-height/v1")
ARMS=("Raw","Bound","Mass","Reverse")
LIMIT=.30
def params():
    return dict(prior=PIN,code=rec.sha(Path(__file__)),edge=LIMIT,arms=list(ARMS),state="Outside",max_mm=1.)
def path(n=None,k="pred"):
    assert k in ("pred","lock","score") and (n is None)==(k=="lock")
    return rec.checked(ROOT/k if n is None else ROOT/k/f"scan{n}")
def read(n):
    d=B.path(n);book=rec.read(B.path(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**B.params())
    rec.match(d/"verified.json",book["pins"][str(n)])
    cfg,x,cam,role,v,dirs=B.read(n);rec.verify(d,cfg)
    with np.load(d/"probe.npz",allow_pickle=False) as f:
        assert np.array_equal(cam,f["camera"]) and np.array_equal(role,f["role"])
        m=f["chosen"];shift=np.zeros(len(x));shift[m]=f["shift"][:,B.ARMS.index("Self")]
    use=m&(role==5);shift[~use]=0.
    src=E.OUT/f"fixed-{n}-c1/cold/products/surface.ply";rec.match(src,cfg["mesh"])
    g=o.io.read_triangle_mesh(str(src));g.scale(1000.,center=(0.,0.,0.))
    assert np.array_equal(x,np.asarray(g.vertices))
    faces=np.array(g.triangles);del g
    assert use.sum()>0 and np.all(abs(shift)<=1.) and np.allclose(norm(dirs),1.,rtol=0,atol=1.e-10)
    return dict(scan=n,parent=book["pins"][str(n)],mesh=cfg["mesh"],**params()),x,faces,cam,dirs,use,shift
def heights(x,t):
    y=x[t]
    a=y[:,1]-y[:,0];b=y[:,2]-y[:,0]
    area=norm(np.cross(a,b));long=np.maximum(np.maximum(norm(a),norm(b)),norm(b-a))
    assert (area>0.).all()
    return area/long
def contract(x,tri,cam,dirs,use,raw):
    t=tri[use[tri].any(1)]
    h=heights(x,t);edge=[];bad=np.zeros(len(t),bool);mag=abs(raw)
    for j in range(3):
        a,b=t[:,j],t[:,(j+1)%3]
        assert np.array_equal(cam[a],cam[b])
        weight=LIMIT*h-norm(dirs[a]-dirs[b])
        bad|=weight<=0.
        flip=(raw[a]*raw[b]<0.)
        w=weight.clip(min=0.)
        np.minimum.at(mag,a[flip],w[flip]*.5);np.minimum.at(mag,b[flip],w[flip]*.5)
        keep=use[a]|use[b];edge.append((a[keep],b[keep],w[keep]))
    mag[t[bad].ravel()]=0.
    i,j,cost=(np.concatenate(k) for k in zip(*edge))
    count=0
    while True:
        before=mag.copy()
        np.minimum.at(mag,i,before[j]+cost);np.minimum.at(mag,j,before[i]+cost)
        count+=1
        if np.array_equal(mag,before):break
        assert count<=len(mag)
    out=np.sign(raw)*mag
    assert (mag<=abs(raw)).all() and not np.any(mag[~use])
    mass=raw.copy()
    for j in range(3):
        subset=use&(cam==j)
        a=mag[subset].sum();b=abs(raw[subset]).sum()
        if b:mass[subset]*=a/b
        assert abs(abs(mass[subset]).sum()-a)<1.e-8
    z=np.stack((raw,out,mass,-out),1)
    return z,dict(iterations=count,low=int(bad.sum()),height_min=h.min(),height_mid=float(np.median(h)))
def audit(x,t,v):
    a=x[t[:,1]]-x[t[:,0]];b=x[t[:,2]]-x[t[:,0]]
    da=v[t[:,1]]-v[t[:,0]];db=v[t[:,2]]-v[t[:,0]]
    width=heights(x,t);ratio=np.maximum(np.maximum(norm(da),norm(db)),norm(da-db))/width
    area0=np.cross(a,b);area1=np.cross(a+da,b+db)
    w=norm(area0);z=norm(area1);assert (w>0).all()
    cosine=(area0*area1).sum(1)/np.maximum(w*z,1.e-16)
    turn=np.degrees(np.arccos(cosine.clip(-1.,1.)))
    unit=a/norm(a)[:,None];proj=(unit*b).sum(1)
    g1=da/norm(a)[:,None];g2=(db-proj[:,None]*g1)/norm(b-proj[:,None]*unit)[:,None]
    r=(g1*g1).sum(1);s=(g2*g2).sum(1);q=(g1*g2).sum(1)
    spec=np.sqrt(.5*(r+s+np.sqrt((r-s)**2+4.*q**2)))
    return dict(faces=len(t),zero=int((z<1.e-14).sum()),flip=int((cosine<0.).sum()),over60=int((turn>60.).sum()),
      area0=w.sum()*.5,area1=z.sum()*.5,minratio=(z/w).min(),maxratio=(z/w).max(),
      turn=turn.max(),maxedge=ratio.max(),jac=spec.max(),p99=np.quantile(turn,.99))
def predict(n):
    d=path(n);tic=time.monotonic();cfg,x,t,cam,dirs,use,raw=read(n)
    if (d/"verified.json").exists():rec.verify(d,cfg);return
    rec.put(d/"request.json",cfg)
    steps,record=contract(x,t,cam,dirs,use,raw)
    near=t[use[t].any(1)];checks=[]
    for j,key in enumerate(ARMS):
        a=steps[:,j];q=audit(x,near,a[:,None]*dirs)
        if key in ("Bound","Reverse"):
            assert q["maxedge"]<=LIMIT+1.e-8 and q["jac"]<=2.*LIMIT+1.e-8 and q["flip"]==q["over60"]==q["zero"]==0
            assert q["turn"]<=np.degrees(np.arcsin(2.*LIMIT))+1.e-5
        checks.append(dict(scan=n,arm=key,count=int(use.sum()),moved=int((a!=0.).sum()),total=abs(a).sum(),reduced=int((abs(a)<abs(raw)-1.e-10).sum()),**q))
    rec.table(d/"shape.csv",checks)
    with rec.produce(d/"steps.npz") as z:np.savez_compressed(z,steps=steps[use],chosen=use)
    rec.seal(d,cfg,[d/z for z in ("request.json","steps.npz","shape.csv")],timing=time.monotonic()-tic,diagnostics=record)
    rec.verify(d,cfg);print("T1C_FROZEN",n,record["iterations"],round(checks[1]["total"]/checks[0]["total"],4),round(checks[1]["turn"],3),flush=True)
def lock():
    pins={}
    for n in A.DEV:
        d=path(n);q=rec.verify(d)["request"];assert q["scan"]==n and all(q[k]==v for k,v in params().items())
        pins[str(n)]=rec.sha(d/"verified.json")
    d=path(None,"lock");h=dict(pins=pins,**params());rec.put(d/"request.json",h);rec.seal(d,h,[d/"request.json"]);rec.verify(d,h)
    print("T1_LOCK",rec.sha(d/"verified.json"),flush=True)
def score(n,pin):
    import csv
    tic=time.monotonic();dest=path(n,"score")
    h=rec.read(path(None,"lock")/"verified.json",pin)["request"]
    assert h==dict(pins=h["pins"],**params())
    d=path(n);rec.match(d/"verified.json",h["pins"][str(n)])
    cfg,x,t,cam,ray,use,raw=read(n);rec.verify(d,cfg)
    with np.load(d/"steps.npz",allow_pickle=False) as f:
        assert np.array_equal(use,f["chosen"])
        steps=np.zeros((len(x),len(ARMS)));steps[use]=f["steps"]
    assert np.array_equal(steps[:,0],raw) and np.array_equal(steps[:,1],-steps[:,3])
    prior=B.path(n,"score");check=rec.verify(prior)
    assert check["request"]["pin"]==PIN
    with (prior/"probe.csv").open() as a:ref,=[r for r in csv.DictReader(a) if r["role"]=="Outside" and r["arm"]=="Self"]
    doc=dict(scan=n,code=params()["code"],pin=pin,pred=h["pins"][str(n)],truth=E.ground(n),check=rec.sha(prior/"verified.json"))
    if (dest/"verified.json").exists():rec.verify(dest,doc);return
    rec.put(dest/"request.json",doc)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    pts=np.array(o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points);tree=cKDTree(pts)
    limited=abs(steps[:,1])<abs(steps[:,0])-1.e-10
    rows=[];total=[]
    for kind in ("vertex","face"):
        if kind=="vertex":
            base=x;select=use;reduced=limited
        else:
            base=x[t].mean(1);select=use[t].any(1);reduced=limited[t].any(1)
        visible=U.P.visible(obs,base);ids=np.flatnonzero(visible&select)
        loc=base[ids];old=tree.query(loc,k=1,workers=2,eps=0.)[0]
        whole=int(visible.sum());eligible=len(ids)
        if kind=="vertex":assert eligible==int(ref["n"]) and whole==int(ref["eligible"])
        for j,arm in enumerate(ARMS):
            motion=ray*steps[:,j,None]
            m=motion[ids] if kind=="vertex" else motion[t[ids]].mean(1)
            dst=tree.query(loc+m,k=1,workers=2,eps=0.)[0]
            change=dst-old;dist=norm(m)
            assert (abs(change)<=dist+1.e-8).all()
            def result(label,h):
                out=dict(scan=n,kind=kind,arm=arm,part=label,eligible=whole,n=int(h.sum()),
                   raw=change[h].sum(),cap=(dst[h].clip(max=20.)-old[h].clip(max=20.)).sum(),move=dist[h].sum(),pre=old[h].sum())
                for th in (1,5):
                    enter=int(((old[h]>th)&(dst[h]<=th)).sum())
                    leave=int(((old[h]<=th)&(dst[h]>th)).sum())
                    out.update({"enter"+str(th):enter,"exit"+str(th):leave,"net"+str(th):enter-leave})
                return out
            r=result("All",np.ones(len(loc),bool));total.append(r)
            for subset,k in (("Limited",reduced[ids]),("Unchanged",~reduced[ids])):
                rows.append(result(subset,k))
            rows.append(result("Protected",dist==0.))
            if kind=="vertex" and arm=="Raw":
                assert abs(r["raw"]-float(ref["raw"]))<1.e-6 and all(r[h]==int(ref[h]) for h in ("net1","net5"))
    rec.table(dest/"parts.csv",rows);rec.table(dest/"full.csv",total)
    rec.seal(dest,doc,[dest/z for z in ("request.json","parts.csv","full.csv")],seconds=time.monotonic()-tic);rec.verify(dest,doc)
    print("T1C_SCORE",n,[(round(r["raw"]/r["eligible"],6),r["net1"]) for r in total[:3]],flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        action,g=sys.argv[1:3];assert action in ("pred","score") and g in A.GP
        for n in A.GP[g]:
            if action=="pred":predict(n)
            else:score(n,sys.argv[3])
            gc.collect()
