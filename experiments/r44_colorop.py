"""44G16-M common-head refits. Frozen Gaussian fields and source RGB only.
Capture each MAtCha view at the original rasterization call; retain mip-filtered scale and alpha."""
from . import r44_mipcommon as D
from .r44_mipcommon import P,H,T,B,Q,G,N,M,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
from .r44_mipkernel import S0,C,Z,timestamp
from unittest.mock import patch
import sys,hashlib,cv2
def geom(sc,kind):
    assert sc in SCENES and kind in ("M0","K")
    pin=P.J.trainpin() if sc=="garden" else P.K["pin"]
    if kind=="K":
        h=D.KMODEL[sc+str(N)];folder=Q.folder(sc,"compact2");rec.match(folder/"verified.json",h)
        q=rec.verify(folder)["request"];assert q["pin"]==pin
        def get():
            model,w,b,a,c,doc,meta=S0.load(sc,pin,front(sc),"geo1")
            assert q["geometry"]==sh.geo_digest(a) and q["source"]==meta
            return model
        return get(),h,q["geometry"],pin
    loc=M.path(sc);stamp=rec.sha(loc/"verified.json")
    r=rec.verify(loc);m=r["request"]
    assert m["lock"]==pin and m["scene"]==sc and m["upstream"]==M.up.OFFICIAL_SHA
    src=P.base()/"input"/sc;rec.match(src/"verified.json",m["source"])
    assert rec.verify(src)["request"]["train"]==M.train(sc,pin)[2]
    sys.path.insert(0,str(M.REPO/"2d-gaussian-splatting"))
    import gaussian_renderer
    assert M.REPO in Path(gaussian_renderer.__file__).resolve().parents
    cfg=B.model_config(loc/"model/cfg_args");assert cfg.sh_degree==3 and not cfg.white_background
    pc=gaussian_renderer.GaussianModel(3);f=loc/"model"/M.PLY;pc.load_ply(str(f))
    assert len(pc.get_xyz)==r["vertices"] and pc.active_sh_degree==3 and pc.use_mip_filter
    return pc,stamp,rec.sha(f),pin
def front(sc):return "grid1" if sc=="garden" else ("front1" if N==5 else "front2")
def xyz(m,k):return m["base"][0] if k=="K" else m.get_xyz
def call(pc,k,e,h,w,c0):
    from diff_surfel_rasterization import GaussianRasterizer
    import gaussian_renderer
    old=GaussianRasterizer.forward;ops=[]
    def wrapper(self,*args,**kw):
        assert not args and kw.get("cov3D_precomp") is None
        ops.append(tuple(kw[v] for v in ("means3D","rotations","scales","opacities")))
        return old(self,*args,**kw)
    with patch.object(GaussianRasterizer,"forward",wrapper):
        rgb,alpha=B.draw("M0",pc,k,e,w,h)
    assert len(ops)==1
    x,q,s,a=ops[0]
    assert torch.equal(x,pc.get_xyz) and s.shape==(len(x),2)
    op=(x.detach(),q.detach(),s.detach(),c0,a.detach());cam=S0.calibration(k,e,h,w)
    verify=S0.render(cam,*op)
    assert torch.equal(verify["alpha"],alpha)
    view=B.calibrated_camera(dict(K=k,w2c=e),torch,w,h)
    opts=B.SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=.5,debug=False)
    control=gaussian_renderer.render(view,pc,opts,torch.zeros(3,device="cuda"),override_color=c0)
    diff=float((control["render"].permute(1,2,0)-verify["rgb"]).abs().max())
    assert diff==0. and torch.equal(control["rend_alpha"][0],alpha)
    return op,cam,alpha,diff
def load(sc,kind):
    model,proof,geometry,pin=geom(sc,kind)
    trip,meta=Q.read(sc,pin);k,e,ims,h=trip
    E=np.array([a["E"] for a in M.train(sc,pin)[1]],dtype="f8")
    assert np.array_equal(Q.invert_unit(E,meta["unit"]),e)
    u=Q.folder(sc,front(sc));v=rec.verify(u)
    assert v["request"]["source"]==meta and v["request"]["pin"]==pin
    raw=Q.load(u/"front.npz");assert np.array_equal(raw["E"],e)
    mu=D.D.X.color_prior(sc,pin)
    x=xyz(model,kind).detach()
    zero=S0.T(mu).expand(len(x),3).clone().contiguous()
    bank=[(i,k[i],ims[i]) for i in range(N)]+[(i,raw["K"][i],raw["rgb"][i]) for i in range(N)]
    views=[];mass=x.new_zeros(len(x));moment=torch.zeros_like(x);trace=[];ad=0.
    local=E if kind=="M0" else e
    for j,(i,K,img) in enumerate(bank):
        K=np.asarray(K,dtype="f8");height,width=img.shape[:2];target=S0.T(img)/255.
        if j>=N:assert height==448 and width==672
        print("COLOR_VIEW",sc,kind,j,height,width,flush=True)
        if kind=="M0":
            op,cam,alpha,diff=call(model,K,E[i],height,width,zero)
        else:
            cam=S0.calibration(K,e[i],height,width)
            base=S0.query(cam,model);op=S0.set_rgb(base,zero)
            alpha=S0.render(cam,*base)["alpha"]
            assert torch.equal(S0.render(cam,*op)["alpha"],alpha);diff=0.
        weight=S0.PIXELS/(height*width*2.)
        assert torch.equal(op[0],x) and torch.isfinite(alpha).all()
        _,w,_=S0.adjoint(cam,op);res=S0.verify_w(cam,op);ad=max(ad,res)
        v=w[:,0]*weight;d=S0.direction(cam,x)
        assert v.min()>=0. and torch.isfinite(v).all()
        mass+=v;moment+=d*v[:,None]
        view=dict(cam=cam,y=target,op=op,d=d,v=v,weight=weight)
        views.append(view)
        trace.append(dict(source=i,standard=int(j>=N),height=height,width=width,
         image=B.sha(img),intrinsics=B.sha(np.asarray(K,dtype="f8")),alpha=B.sha(sh.numpy(alpha)),
         n=len(x),weight=weight,mass=float(v.sum()),adjoint=res,constant=diff))
    assert all(torch.equal(z["d"],views[i%N]["d"]) for i,z in enumerate(views))
    S=(views,mass,moment/mass[:,None].clamp_min(1.e-12),ad)
    cams=torch.stack([z["cam"].raster_settings.campos for z in views[:N]]).contiguous()
    assert all(torch.equal(u["d"],t) for u,t in zip(views,Z.directions(x,cams).unbind(1)))
    info=dict(scene=sc,kind=kind,n=len(x),pin=pin,meta=meta,mu=mu.tolist(),model=proof,geometry=geometry,
         train=rec.sha(u/"verified.json"),seen=int((mass>0).sum()),zero=int((mass==0).sum()),adjoint=ad)
    return S,cams,zero,trace,info
def dest(sc,tag,kind):
    assert sc in SCENES and tag.isalnum() and kind in ("M0","K","all")
    return rec.checked(P.root(sc,tag)/kind)
def proof(sc,tag):
    p=dest(sc,tag,"all");req=dict(scene=sc,tag=tag,inputs=N,
        code={Path(f).name:rec.sha(Path(f).resolve()) for f in (__file__,S0.__file__,T.__file__,B.__file__,M.__file__)})
    if (p/"verified.json").exists():rec.verify(p,req);return
    rec.put(p/"request.json",req);info=[];traces=[];files=[p/"request.json"]
    for k in ["M0","K"]:
        t=timestamp();torch.cuda.reset_peak_memory_stats();s,c,m,tr,x=load(sc,k)
        info.append(x);traces.append(tr)
        files.append(p/(k+".csv"));rec.table(files[-1],tr)
        print("HEAD_PROBE",sc,N,k,len(m),x["zero"],x["adjoint"],round(timestamp()-t,3),torch.cuda.max_memory_allocated(),flush=True)
        del s,c,m;gc.collect();torch.cuda.empty_cache()
    for k in ("meta","mu","train","pin"):assert info[0][k]==info[1][k]
    for r,z in zip(*traces):
        for k in ("source","standard","height","width","image","intrinsics","weight"):assert r[k]==z[k]
    f=p/"info.json";rec.put(f,info);files.append(f)
    rec.seal(p,req,files);rec.verify(p,req)
    print("HEAD_LOCK",sc,N,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;T.setup()
    for scene in SCENES:proof(scene,"head2")
