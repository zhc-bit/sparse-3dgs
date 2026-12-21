"""46S6A second process. Source and scan distances at locked, co-visible positions."""
from . import r46_readorigin as T,r46_supportread as U,r43_record as rec
from pathlib import Path
import os,sys,numpy as np,torch,cv2,time,gc
A=T.A;S=U.S;E=U.E
PIN="03adae90ef5eb9780d612f9a87f6c3e79f0597ad2846c5921897b5b86edc5ac3"
def measure(n,g):
    tic=time.monotonic();d=T.folder(n,"score")
    meta=rec.read(T.folder(None,"lock")/"verified.json",PIN)["request"]
    assert meta==dict(pins=meta["pins"],**T.config()) and set(map(int,meta["pins"]))==set(A.DEV)
    parent=T.folder(n)
    rec.match(parent/"verified.json",meta["pins"][str(n)])
    req,z,k,e,m,t,_=T.sources(n,g);rec.verify(parent,req)
    with np.load(parent/"read.npz",allow_pickle=False) as f:field=dict(f)
    ok,err,truth=U.ref(n,z,k);gt=E.ground(n)
    req=dict(scan=n,pin=PIN,receipt=meta["pins"][str(n)],source=truth,gt=gt,script=rec.sha(Path(__file__)))
    if (d/"verified.json").exists():rec.verify(d,req);return
    rec.put(d/"request.json",req)
    root=E.dataset(n);obs=U.loadmat(root/f"ObsMask/ObsMask{n}_10.mat")
    stl=np.asarray(U.o.io.read_point_cloud(str(root/f"Points/stl/stl{n:03d}_total.ply")).points).copy()
    eng=U.Engine("cuda",d);eng.fit(stl)
    def nearest(x):return eng.kneighbors(x,n_neighbors=1,return_distance=True)[0].reshape(-1)
    blocks,ids,cams=S.build_indices(z,k,e)
    coords=U.S.M.merge(blocks)[0]*1000.;vis=U.P.visible(obs,coords)
    ix=np.concatenate([idx.astype(np.int64)+i*z[0].size for i,idx in enumerate(ids)])
    test=vis&m.ravel()[ix];ids_full=ix[test]
    base=np.full(z.size,np.nan);base[ids_full]=nearest(coords[test])
    def scan(delta):
        y=np.concatenate([S.M.points(cams[i],z[i].astype(float)+delta[i]*.001)[idx] for i,idx in enumerate(ids)])*1000.
        a=np.full(z.size,np.nan);a[ids_full]=nearest(y[test]);return a.reshape(z.shape)
    base=base.reshape(z.shape);seen=np.isfinite(base)
    assert (field["Opacity"][m]>=.5).all() and not ((t!=0)&~m).any()
    methods=["Own","Solo","Expect"]
    joint=m.copy()
    for name in methods:joint&=field[name]>.01
    rows=[];groups=[];z0=z.astype(float)
    for key in methods:
        val=field[key].astype(float);valid=m&(val>.01)
        delta=np.where(valid,(val-z0)*1000.,0.);dest=scan(delta)
        for role,active in [("Region",m),("Seed",m&(t!=0)),("Rest",m&(t==0)),("Common",joint)]:
            kept=valid&active;dx=np.zeros_like(err)
            for i in range(3):
                b=kept[i];assert b.any();dx[i][b]=delta[i][b].mean()
            alt=scan(dx)
            def stats(select):
                eligible=int(select.sum());p=select&valid
                q=p&ok;v=p&seen;raw=delta[p]
                r=dict(total=eligible,used=len(raw),source=int(q.sum()),scanpts=int(v.sum()))
                if len(raw)>0:
                    shift=t[p];support=(shift!=0.)
                    r.update(shift=raw.mean(),median=np.median(raw),abs=np.abs(raw).mean(),positive=np.mean(raw>0.),
                        align=np.mean(raw[support]*shift[support]>0.) if support.any() else "",p95=np.quantile(np.abs(raw),.95),
                        opacity=field["Opacity"][p].mean(),one_alpha=field["SingleOpacity"][p].mean())
                if q.any():
                    b=err[q];e1=b+delta[q];e2=b+dx[q]
                    score=lambda x:np.minimum(abs(x),20.).mean()
                    r.update(bias=b.mean(),median_bias=np.median(b),new_bias=e1.mean(),new_median=np.median(e1),
                         orig=score(b),gain=score(e1)-score(b),control=score(e2)-score(b),
                         h1=int((abs(e1)<=1.).sum()-(abs(b)<=1.).sum()),h5=int((abs(e1)<=5.).sum()-(abs(b)<=5.).sum()),
                         fitbase=np.mean(delta[q]*b<0.),tail=int((abs(delta[q])>5.).sum()))
                if v.any():
                    b=base[v];y=dest[v];x=alt[v]
                    assert np.isfinite(y).all() and np.isfinite(x).all()
                    r.update(vertex=b.mean(),vgain=(y-b).mean(),vcontrol=(x-b).mean(),v1=int((y<=1.).sum()-(b<=1.).sum()),v5=int((y<=5.).sum()-(b<=5.).sum()))
                return r
            sums=stats(active)
            rows.append(dict(scan=n,arm=key,role=role,**sums))
            for i in range(3):
                for band in range(3):
                    alpha=field["Opacity"][i]
                    part=active[i] & ((alpha<.9) if band==0 else ((alpha>=.9)&(alpha<.98)) if band==1 else (alpha>=.98))
                    sel=np.zeros_like(active);sel[i]=part
                    groups.append(dict(scan=n,arm=key,role=role,view=i,band=band,**stats(sel)))
            for c in ("total","used","source","scanpts","v1","v5","h1","h5"):
                assert sums[c]==sum(row.get(c,0) for row in groups[-9:])
        print("S6A_COMPARE",n,key,round(rows[-4]["shift"],6),round(rows[-4]["gain"],6),round(rows[-4]["vgain"],6),flush=True)
    files=[d/"request.json"]
    for label,tab in [("scores",rows),("groups",groups)]:
        p=d/(label+".csv");rec.table(p,tab);files.append(p)
    rec.seal(d,req,files,seconds=time.monotonic()-tic);rec.verify(d,req)
    print("S6A_INSPECT",n,rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    g=os.environ["CUDA_VISIBLE_DEVICES"];assert __debug__ and g in A.GP and sys.argv[1]==PIN
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for x in A.DEV:rec.verify(T.folder(x))
    for x in A.GP[g]:measure(x,g);gc.collect();torch.cuda.empty_cache()
