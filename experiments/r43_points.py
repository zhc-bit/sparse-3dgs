"""Independent R43 view-dependent field reader. No optimization or training inputs.

Use a full R43 archive, an R34/R41 field, or an R43 appearance archive paired
with its exact geometry via --geometry. Colors use linear combinations of
real harmonics, evaluated before the rasterizer. Source RGB is in [0,1] in
the original image encoding, without gamma conversion. Real basis signs
and component orders are specified by band() and the SCHEMA identifier.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch

SCHEMA='R43-realSH-v1/world-X-to-camera/xyz-L1/L2-3-m-ascending-sin-negative-cos-positive-no-CS/unit-band-norm/centered/preclip'
GEOMETRY={'xyz':(3,),'quat':(4,),'scale':(2,),'reference':(),'axis':(2,)}
COLOR=('color','coeff','origin')

def width(L):
    if L not in (0,1,2,3):raise ValueError(L)
    return L*(L+2)
def band(d,l):
    # Real spherical harmonics normalized to the addition theorem P_l(d.e).
    x,y,z=d.unbind(-1)
    if l==0:return torch.ones_like(x)[...,None]
    if l==1:return d
    if l==2:
        b=math.sqrt(3.)
        vals=[b*x*y,b*y*z,0.5*(3*z*z-1),b*x*z,0.5*b*(x*x-y*y)]
    elif l==3:
        a,b,c=math.sqrt(.625),math.sqrt(.375),math.sqrt(15.)
        vals=[a*y*(3*x*x-y*y),c*x*y*z,b*y*(5*z*z-1),.5*z*(5*z*z-3),
              b*x*(5*z*z-1),.5*c*z*(x*x-y*y),a*x*(x*x-3*y*y)]
    else:raise ValueError(l)
    return torch.stack(vals,-1)
def design(d,L):
    if L==0:return d[...,:0]
    if L==1:return d
    return torch.cat([band(d,l) for l in range(1,L+1)],-1)
def degree(a):
    n=a['coeff'].shape[-2]
    if n not in (0,3,8,15):raise ValueError(n)
    return (0,3,8,15).index(n)
def raw(a,d):
    L=degree(a)
    if L==0:return a['color']
    return a['color']+(a['coeff']*(design(d,L)-a['origin'])[...,None]).sum(-2)
def fold(a):
    # Analytic re-centering, using the very same slopes and geometry.
    offset=(a['coeff']*a['origin'][...,None]).sum(-2)
    return dict(a,color=a['color']-offset,origin=torch.zeros_like(a['origin']))
def numpy(x):
    if torch.is_tensor(x):x=x.detach().cpu().numpy()
    return np.ascontiguousarray(x)
def tensors(a,device='cuda'):
    return {k:torch.as_tensor(x,device=device).contiguous() for k,x in a.items()}
def geo_digest(a):
    h=hashlib.sha256()
    for k in GEOMETRY:
        v=numpy(a[k]);h.update(k.encode());h.update(str((v.dtype.str,v.shape)).encode())
        h.update(memoryview(v).cast('B'))
    return h.hexdigest()
def inspect(a):
    n=len(a['xyz']);L=degree(a);D=width(L)
    keys=dict(GEOMETRY,color=(3,),coeff=(D,3),origin=(D,))
    if n<1 or set(a)!=set(keys):raise ValueError('unknown schema or empty archive')
    for k,tail in keys.items():
        x=a[k]
        if x.dtype!=np.float32 or x.shape!=(n,*tail) or not np.isfinite(x).all():raise ValueError((k,x.shape,x.dtype))
    if np.min(a['axis'])<0 or np.max(a['axis'])>np.float32(.86):raise ValueError('axis')
    if np.min(a['scale'])<=0 or np.min(a['reference'])<=0:raise ValueError('scale')
    if np.max(np.abs(np.linalg.norm(a['quat'],axis=1)-1.))>2.e-4:raise ValueError('rotation')
    return n,L
def encode(fileobj,a,split=False,geometry_sha=None):
    # Split storage keeps a single geometry and self-describing float32 coefficients.
    b={k:numpy(v) for k,v in a.items()}
    n,L=inspect(b);h=geo_digest(b)
    if geometry_sha is not None and h!=geometry_sha:raise ValueError('wrong geometry')
    meta=dict(schema=SCHEMA,degree=L,components=width(L),count=n,
        coeff_shape=list(b['coeff'].shape),geometry=h,separate=bool(split))
    fields={k:b[k] for k in COLOR} if split else b
    meta_bytes=np.frombuffer(json.dumps(meta,sort_keys=True).encode('utf8'),dtype=np.uint8)
    np.savez(fileobj,**fields,metadata_utf8=meta_bytes)
    return meta
def read(path,geometry=None):
    with np.load(path,allow_pickle=False) as f:
        if len(f.files)!=len(set(f.files)):raise ValueError('ambiguous field names')
        b={k:np.ascontiguousarray(f[k]) for k in f}
    meta=b.pop('metadata_utf8',None)
    if meta is None:
        if geometry is not None or inspect(b)[1]!=1:raise ValueError('expected a legacy R34 field')
        return b
    m=json.loads(meta.tobytes())
    if m['schema']!=SCHEMA or bool(m['separate'])!=(geometry is not None):raise ValueError('wrong file pairing')
    if geometry is not None:
        if set(b)!=set(COLOR):raise ValueError('unexpected geometry in split file')
        src=read(geometry) if isinstance(geometry,(Path,str)) else geometry
        b.update({k:numpy(src[k]) for k in GEOMETRY})
    n,L=inspect(b)
    if [n,L,width(L),list(b['coeff'].shape),geo_digest(b)]!=[m[k] for k in ('count','degree','components','coeff_shape','geometry')]:
        raise ValueError('field metadata mismatch')
    return b
def rays(a,k,e,h,w):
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
    c=raw(a,direction)
    op=GaussianRasterizer(raster_settings=spec)
    rgb,_,m=op(means3D=X,means2D=torch.zeros_like(X),colors_precomp=c.clamp(0.,1.).contiguous(),
           opacities=alpha[:,None].contiguous(),scales=a['scale'],rotations=a['quat'])
    z=torch.where((m[5]>.01)&(m[1]>=.5),m[5],0.)
    return {'rgb':rgb.permute(1,2,0),'z':z,'alpha':m[1]}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('model','camera','output'):p.add_argument(k,type=Path)
    p.add_argument('--geometry',type=Path)
    v=p.parse_args();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with torch.no_grad(),np.load(v.camera,allow_pickle=False) as f:
        h,w=map(int,f['hw'])
        obs=rays(tensors(read(v.model,v.geometry)),f['K'],f['w2c'],h,w)
        with v.output.open('xb') as dest:np.savez(dest,**{k:numpy(x) for k,x in obs.items()})
