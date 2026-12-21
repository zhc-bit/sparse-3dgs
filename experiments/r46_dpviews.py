"""46P DP-GS. Source grid mesh plus 25 full-frame camera hashes. No RGB, mask or depth of a target.
For both fitted variants use one physical DPP readout. Never estimate an appearance correction from a held-out photo.
"""
from . import r46_dptrain as T
from .r46_dptrain import I,C,P,rec,HOME,SIX,IDS,torch,np,time,os,sys,Path,argparse
from unittest.mock import patch
from types import SimpleNamespace
import csv
def where(n,arm,t,stage="pred"):
    assert n in SIX and arm in T.CAL and t.isalnum() and stage in ("pred","read")
    return rec.checked(HOME/stage/t/f"scan{n}"/arm)
def units(E,m):
    u=E.astype(float).copy();u[:3,3]=(u[:3,:3]@np.asarray(m["origin"])+E[:3,3])/m["unit"]
    return u
def rig(n):
    from . import r34_fov as F
    f=rec.match(F.openroot(n)/f"scan{n}/cameras.npz",F.HASHES[n][0])
    assert len(F.ALL)==25 and not set(IDS).intersection(F.ALL) and len(set(F.ALL))==25
    with np.load(f,allow_pickle=False) as c:
        for v in F.ALL:
            K,E,_,_=F._calibration(dict(camera_id=v,size=[1600,1200]),c)
            E[:3,3]*=.001
            yield v,K,E
def load_model(path,num):
    from gaussian_renderer import GaussianModel
    g=GaussianModel(2);g.load_ply(str(path))
    assert g.get_xyz.shape==(num,3) and g.active_sh_degree==2 and not g.use_app
    return g
@torch.no_grad()
def render(g,i,k,e,m,w,h):
    from gaussian_renderer import render as draw
    from diff_plane_rasterization import GaussianRasterizer
    E=units(e,m)
    c=C.photo(i,E,k,w,h,True)
    diag=C.axis(c,k,E,True)
    opt=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False)
    forward=GaussianRasterizer.forward
    captured=[]
    def keep(self,*a,**kw):
        assert kw["all_map"].shape[1]==5
        out=forward(self,*a,**kw)
        captured.append(out[3][3])
        return out
    with patch.object(GaussianRasterizer,"forward",keep):
        z=draw(c,g,opt,C.tensor([0.,0.,0.]),return_plane=True,return_depth_normal=False)
    assert len(captured)==1 and "app_image" not in z
    rgb=z["render"].permute(1,2,0).contiguous()
    alpha=captured[0].contiguous();dep=(z["plane_depth"].reshape(h,w)*m["unit"]).contiguous()
    assert rgb.shape==(h,w,3) and alpha.shape==dep.shape==(h,w)
    assert all(torch.isfinite(a).all() for a in (rgb,dep,alpha))
    assert alpha.min()>=0 and alpha.max()<=1.00002
    assert not (rgb[alpha==0]!=0).any() and not (dep[alpha==0]!=0).any()
    a=dict(rgb=rgb,z=dep,alpha=alpha)
    return a,dict(camera=i,**{k:I.sha(C.cpu(v)) for k,v in a.items()},negative=int((dep<0.).sum()),
                  support=int((alpha>0.).sum()),optical=diag[2],pixel=diag[1],center=diag[0])
def source_mesh(n,g,m,d):
    from . import r7_mesh as M
    doc,u,folder=I.original(n)
    v=rec.match(folder/"median.npz",u["files"]["median.npz"]["sha"])
    with np.load(v,allow_pickle=False) as f:
        K,E=f["K"],f["E"];assert f["z"].shape==(3,504,672)
    assert np.allclose(E,np.asarray(m["E"]),atol=1.e-5,rtol=0.)
    z=[];data=[]
    for idx,k,e in zip(IDS,K,E):
        arr,meta=render(g,idx,k,e,m,672,504)
        z.append(C.cpu(arr["z"]));data.append(meta)
    Z=np.stack(z);assert Z.shape==(3,504,672)
    with rec.produce(d/"planes.npz") as fp:np.savez(fp,z=Z,K=K,E=E)
    item=M.write_mesh(d/"surface.ply",[M.grid_mesh(dict(K=k,w2c=e),zz) for k,e,zz in zip(K,E,Z)])
    rec.table(d/"sources.csv",data)
    return dict(grid=item,k_mesh=u["files"]["surface.ply"]["sha"],k_cameras=u["files"]["median.npz"]["sha"])
def run(n,arm,t,tag,h):
    T.entry("DPP")
    from . import r7_mesh as M,r34_fov as F
    tr,r,src,m=T.verify(n,t,arm,h)
    d=where(n,arm,tag)
    q=dict(scan=n,arm=arm,model=h,train=t,tag=tag,render="DPP",cal=T.CAL["DPP"],inputs=rec.sha(src/"verified.json"),
        rig=F.HASHES[n][0],code={Path(f).name:rec.sha(Path(f)) for f in [__file__,C.__file__,T.__file__,M.__file__,F.__file__]})
    T.work(d);rec.put(d/"request.json",q)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic()
    g=load_model(tr/"model"/T.POINT,r["checks"][0]["count"])
    torch.cuda.synchronize();start=time.monotonic()
    info=source_mesh(n,g,m,d)
    torch.cuda.synchronize();end=time.monotonic()
    rows=[]
    for idx,k,e in rig(n):
        a,z=render(g,idx,k,e,m,1600,1200)
        rows.append(z)
    torch.cuda.synchronize();finish=time.monotonic()
    assert len(rows)==25
    rec.table(d/"cameras.csv",rows)
    rec.seal(d,q,[d/z for z in ("request.json","planes.npz","surface.ply","sources.csv","cameras.csv")],info=info,
        load=start-begin,common=end-start,views=finish-end,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,q)
    print("DP_PRED",arm,n,rec.sha(d/"verified.json"),info["grid"]["faces"],sum(x["negative"] for x in rows),round(finish-end,3),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("scan",type=int,choices=SIX);p.add_argument("arm",choices=T.CAL)
    p.add_argument("train");p.add_argument("tag");p.add_argument("pin")
    x=p.parse_args();assert __debug__
    run(x.scan,x.arm,x.train,x.tag,x.pin)
