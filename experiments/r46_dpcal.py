"""46P. Analytic checks of optical axes, plane depths, input calibration and gradients.
DPO exact author's interface. DPP off-centre interface. Each is loaded in a fresh process.
"""
from pathlib import Path
import argparse,sys,hashlib,os
import numpy as np
import torch
from . import r46_dpinputs as I
from .r46_dpinputs import rec,HOME,W,SRC,SIX,IDS
from . import r46_dppriors as P
PATCH="2a591cd903e829cb24c7bda2f0deca19d3dc20a4e868c095365ed23af8b351ac"
LIB={"DPO":"c653eaed3b9231dfc56155356eb78a161345d6d249ffaf8c980b9cfeeff3ad3b","DPP":"49b50b22aef43eb7f6fe926b086968148073cbdc257e7af55e1cf86ed8c86b65"}
def launch(arm,full=False):
    assert __debug__ and arm in LIB and torch.cuda.device_count()==1 and "diff_plane_rasterization" not in sys.modules
    plus=arm=="DPP"
    root=W/"external/dp-center1" if plus else SRC
    lib=W/"cache/46P"/("buildC" if plus else "buildA")/"diff-plane-rasterization"
    assert root.resolve()==root and lib.resolve()==lib
    if plus:
        d=HOME/"center1"
        rec.match(d/"verified.json",PATCH);rec.verify(d)
        for k,h in rec.read(d/"tree.json").items():rec.match(root/k,h)
    if full:I.external(True)
    mod=lib/"diff_plane_rasterization"
    rec.match(mod/"__init__.py",rec.sha(root/"submodules/diff-plane-rasterization/diff_plane_rasterization/__init__.py"))
    obj,=mod.glob("_C*.so");rec.match(obj,LIB[arm])
    sys.path[:0]=[str(lib),str(root)]
    import diff_plane_rasterization as dp
    import scene.cameras as cam
    import gaussian_renderer as ren
    assert Path(dp._C.__file__)==obj and Path(cam.__file__)==root/"scene/cameras.py" and Path(ren.__file__)==root/"gaussian_renderer/__init__.py"
    # The container enables TF32 even in 4x4 camera bmm (0.028 pixel error in the first camera).
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.get_float32_matmul_precision()=="highest"
    return root
def tensor(a,grad=False):
    return torch.tensor(a,dtype=torch.float32,device="cuda",requires_grad=grad)
def photo(i,E,K,w,h,plus=True,path=None):
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov
    extra={"principal":(float(K[0,2]),float(K[1,2]))} if plus else {}
    c=Camera(i,tensor(E[:3,:3].T),tensor(E[:3,3]),focal2fov(K[0,0],w),focal2fov(K[1,1],h),
        w,h,str(path),str(i),i,preload_img=False,normal=None,**extra)
    return c
def cpu(t):
    return t.detach().cpu().numpy()
def axis(c,K,E,plus):
    w,h=c.image_width,c.image_height
    assert np.allclose([c.Fx,c.Fy],[K[0,0],K[1,1]],atol=1e-4,rtol=1e-7)
    target=K[:2,2] if plus else np.array([w,h])/2
    assert abs(np.array([c.Cx,c.Cy])-target).max()<1.e-4
    err=float(abs(cpu(c.camera_center)-np.linalg.inv(E)[:3,3]).max());assert err<1.e-5,err
    rays=np.array([[-.25,.2,1],[.25,-.2,1],[.1,.11,1],[0,0,1]],float)
    points=np.c_[rays*2,np.ones(4)]@np.linalg.inv(E).T
    v=points@cpu(c.full_proj_transform)
    actual=(v[:,:2]/v[:,3:]+1.)*[w/2,h/2]-.5
    cal=rays@K.T
    if not plus:cal[:,:2]+=target-.5-K[:2,2]
    px=float(abs(actual-cal[:,:2]).max())
    assert px<.005,(px,actual,cal)
    return err,px,float(abs(actual[-1]-K[:2,2]).max())
def plane(arm,offset):
    from diff_plane_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    w,h=96,80;fx,fy=94.,99.
    cx,cy=(54.25,36.75) if offset else (w/2,h/2)
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
    c=photo(1,np.eye(4),K,w,h,offset)
    axis(c,K,np.eye(4),offset)
    options=dict(image_height=h,image_width=w,tanfovx=w/(2*fx),tanfovy=h/(2*fy),bg=tensor([0,0,0]),
        scale_modifier=1.,viewmatrix=c.world_view_transform,projmatrix=c.full_proj_transform,
        sh_degree=0,campos=c.camera_center,prefiltered=False,render_geo=True,debug=False)
    if arm=="DPP":options.update(cx=cx,cy=cy)
    raster=GaussianRasterizer(GaussianRasterizationSettings(**options))
    def call(a):
        return raster(means3D=tensor([[0,0,2]],True),means2D=tensor([[0,0,0]],True),
            means2D_abs=tensor([[0,0,0]],True),colors_precomp=tensor([[1,.75,.1]]),
            opacities=tensor([[.9]]),scales=tensor([[.22,.22,.01]]),rotations=tensor([[1,0,0,0]]),all_map=a)
    arr=np.array([[.18,-.16,-1.,1.,2.]],np.float64)
    a=tensor(arr,True);rgb,_,_,maps,z=call(a)
    assert tuple(maps.shape)==(5,h,w) and z.numel()==w*h
    zz=z.reshape(h,w);yy,xx=np.mgrid[:h,:w]
    den=1-.18*(xx-cx)/fx+.16*(yy-cy)/fy
    alpha=cpu(maps[3]);sel=alpha>.1
    assert sel.sum()>200 and np.isfinite(cpu(zz)).all()
    delta=float(abs(cpu(zz)-2/den)[sel].max());assert delta<4e-6,delta
    xpeak,ypeak=np.unravel_index(cpu(rgb[0]).argmax(),(h,w))[::-1]
    assert abs(xpeak-(cx if offset else cx-.5))<=.501 and abs(ypeak-(cy if offset else cy-.5))<=.501
    y,x=30,59;assert sel[y,x]
    zz[y,x].backward();d=den[y,x]
    expected=np.array([2*(x-cx)/fx/d**2,2*(y-cy)/fy/d**2,2/d**2,0,1/d])
    grad=cpu(a.grad).ravel()
    eps=1e-3
    def f(q):
        return call(tensor(q))[-1].reshape(h,w)[y,x].item()
    fd=np.array([(f(arr+b)-f(arr-b))/(2*eps) for b in np.eye(5)*eps])
    g=float(max(abs(grad-expected)));u=float(max(abs(grad-fd)))
    assert g<5.e-6 and u<.001,(g,u,grad,expected,fd)
    return dict(digest=hashlib.sha256(cpu(rgb).tobytes()+cpu(maps).tobytes()+cpu(zz).tobytes()).hexdigest(),
        peak=[int(xpeak),int(ypeak)],maxz=delta,grad=g,finite=u,pixels=int(sel.sum()))
def test(arm,tag):
    launch(arm,True);plus=arm=="DPP"
    d=HOME/"calcheck"/tag/arm
    centered=plane(arm,False);other=plane(arm,True) if plus else None
    if plus:
        a=d.parent/"DPO";rec.verify(a)
        one=rec.read(a/"checks.json")["centered"]
        assert one["digest"]==centered["digest"],(one,centered)
    err=[]
    for n in SIX:
        src,m,h=P.source(n)
        for i,E,K in zip(IDS,np.array(m["unitE"]),np.array(m["K"])):
            K[:2,2]+=.5;K[:2]/=2;K[:2,2]-=.5
            c=photo(i,E,K,800,600,plus,src/f"images/{i:06d}.png")
            err.append(axis(c,K,E,plus))
    assert len(err)==18
    q=dict(arm=arm,dll=LIB[arm],tag=tag,patch=PATCH if plus else None,code=rec.sha(Path(__file__)),source=P.SOURCES)
    rec.put(d/"checks.json",dict(centered=centered,offset=other,cameras=err))
    rec.seal(d,q,[d/"checks.json"]);rec.verify(d,q)
    print("DP_CAL",arm,rec.sha(d/"verified.json"),*np.max(err,axis=0),flush=True)
    print("DP_PLANE",*(other or centered).values(),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("arm",choices=LIB);a.add_argument("tag")
    q=a.parse_args();assert q.tag.isalnum()
    test(q.arm,q.tag)
