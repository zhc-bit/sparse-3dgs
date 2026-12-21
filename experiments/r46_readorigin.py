"""46S6A. Ray correspondence and aggregation at frozen K5. Predictions only."""
from pathlib import Path
from . import r46_support as T,r43_record as rec,r43_points as sh
from .r32_motion import precise
import numpy as np,torch,sys,cv2,os,time
A=T.A
ROOT=rec.checked(rec.base(46)/"results/46S6A-reads/v1")
PIN="bdea6ff6791087ff8372447f1fe60eb7b1e8299a3484da6296ea4bcb787eac84"
def folder(n=None,stage="pred"):
    assert stage in ("pred","lock","score") and ((n is None)==(stage=="lock"))
    return rec.checked(ROOT/stage if n is None else ROOT/stage/f"scan{n}")
def config():
    return dict(script=rec.sha(Path(__file__)),prior=PIN,model=A.PIN,center_tolerance=.005,angles=[22,25,28])
def sources(n,g):
    assert n in A.GP[g]
    book=rec.read(T.folder(None,"lock")/"verified.json",PIN)["request"]
    assert book==dict(pins=book["pins"],**T.config())
    d=T.folder(n);rec.match(d/"verified.json",book["pins"][str(n)]);rec.verify(d)
    req,z,k,e,t,_=T.data(n,g)
    with np.load(d/"steps.npz",allow_pickle=False) as r:m=r["region"]
    loc=A.L.OUT/f"fixed-{n}-c1"
    meta=rec.read(loc/"monitor.json",A.L.inspect(n)["monitor"])["receipts"]
    h=meta["cold/products/geometry.npz"];p=rec.match(loc/"cold/products/geometry.npz",h)
    q=dict(scan=n,gpu=g,mesh=req["old"],geometry=h,parent=book["pins"][str(n)],**config())
    return q,z,k,e,m,t,p
def render(a,k,e,h,w):
    from diff_surfel_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    import torch,math
    import torch.nn.functional as fn
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda').contiguous()
    K=np.array(k,dtype=float);E=np.array(e,dtype=float)
    assert K.shape==(3,3) and E.shape==(4,4) and min(h,w)>0
    assert np.allclose(E[3],[0,0,0,1]) and np.allclose(K[2],[0,0,1])
    p=np.zeros((4,4));p[0,:3]=2*K[0]/w;p[1,:3]=2*K[1]/h
    p[0,2]+=1/w-1;p[1,2]+=1/h-1;p[2,2]=100/99.99;p[2,3]=-1/99.99;p[3,2]=1.
    spec=GaussianRasterizationSettings(image_height=h,image_width=w,
        tanfovx=float(w/(2*K[0,0])),tanfovy=float(h/(2*K[1,1])),
        bg=T([0,0,0]),scale_modifier=1.,viewmatrix=T(E.T),projmatrix=T((p@E).T),
        sh_degree=0,campos=T(-E[:3,3]@E[:3,:3]),prefiltered=False,debug=False)
    X=a['xyz'];v=spec.viewmatrix
    f=math.sqrt(w*h/(4.*spec.tanfovx*spec.tanfovy))
    freq=f/(X@v[:3,2]+v[3,2]).clamp_min(.02)
    mix=(1.125*(freq/a['reference']).square()-.125).clamp(0.,1.)
    lo,hi=a['axis'].T.contiguous().unbind(0)
    alpha=torch.lerp(lo,hi,mix).clamp(0.,.86)
    direction=fn.normalize(spec.campos[None]-X,dim=1)
    c=torch.zeros_like(X)
    op=GaussianRasterizer(raster_settings=spec)
    rgb,_,m=op(means3D=X,means2D=torch.zeros_like(X),colors_precomp=c.clamp(0.,1.).contiguous(),
           opacities=alpha[:,None].contiguous(),scales=a['scale'],rotations=a['quat'])
    z=torch.where((m[5]>.01)&(m[1]>=.5),m[5],0.)
    return z,m[1],m[0]/m[1].clamp_min(1.e-6)


@torch.no_grad()
def predict(n,g):
    tic=time.monotonic();d=folder(n);q,z,k,e,m,t,p=sources(n,g)
    if (d/"verified.json").exists():rec.verify(d,q);return
    rec.put(d/"request.json",q);files=[d/"request.json"]
    with np.load(p,allow_pickle=False) as r:
        assert set(r.files)==set(sh.GEOMETRY);a=sh.tensors(dict(r))
    h,w=z.shape[1:];size=h*w
    assert all(len(v)==3*size for v in a.values())
    y,x=np.indices((h,w));out={key:[] for key in ("Own","Solo","Expect","Opacity","SingleOpacity")}
    rows=[]
    for i in range(3):
        s=slice(i*size,(i+1)*size)
        block={key:v[s].contiguous() for key,v in a.items()}
        cam=A.cpu(block["xyz"]).astype(float)@e[i,:3,:3].T+e[i,:3,3]
        assert (cam[:,2]>.01).all()
        uv=cam@k[i].T;uv=uv[:,:2]/uv[:,2:]
        err=np.linalg.norm(uv-np.column_stack([x.ravel(),y.ravel()]),axis=1)
        z0,op,mean=map(A.cpu,render(a,k[i],e[i],h,w))
        solo,opacity,_=map(A.cpu,render(block,k[i],e[i],h,w))
        print("S6A_RAYS",n,i,err.max(),int((z0!=z[i]).sum()),float(abs(z0-z[i]).max()),flush=True)
        assert np.array_equal(z0,z[i]) and err.max()<q["center_tolerance"]
        for key,val in zip(out,(cam[:,2].reshape(h,w),solo,mean,op,opacity)):
            assert val.shape==(h,w) and np.isfinite(val).all()
            out[key].append(val)
        rows.append(dict(scan=n,view=i,n=size,peak=err.max(),median=np.median(err),region=int(m[i].sum()),seed=int((t[i]!=0.).sum()),single=int((m[i]&(solo>.01)).sum())))
    path=d/"read.npz";assert not path.exists()
    np.savez_compressed(path,**out)
    with np.load(path,allow_pickle=False) as r:
        for key in out:assert np.array_equal(r[key],np.stack(out[key]))
    files.append(path);tbl=d/"rays.csv";rec.table(tbl,rows);files.append(tbl)
    rec.seal(d,q,files,seconds=time.monotonic()-tic);rec.verify(d,q)
    print("S6A_FROZEN",n,rec.sha(d/"verified.json"),flush=True)
def lock():
    pins={}
    for g,ns in A.GP.items():
        for n in ns:
            v=folder(n);rec.verify(v,sources(n,g)[0]);pins[str(n)]=rec.sha(v/"verified.json")
    d=folder(None,"lock");req=dict(pins=pins,**config())
    rec.put(d/"request.json",req);rec.seal(d,req,[d/"request.json"]);rec.verify(d,req)
    print("S6A_LOCK",rec.sha(d/"verified.json"),flush=True)
if __name__=="__main__":
    assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    if sys.argv[1]=="lock":lock()
    else:
        g=os.environ["CUDA_VISIBLE_DEVICES"];assert g in A.GP and sys.argv[1]=="pred"
        precise()
        for n in A.GP[g]:predict(n,g)
