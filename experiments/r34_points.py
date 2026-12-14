"""Independent calibrated renderer for the R34 float32 Gaussian archive.

Inputs are a single field.npz plus user-supplied K [3,3], world_to_camera [4,4]
in metres, and height/width (OpenCV, integer pixel centers). No fitting libraries,
source photographs, parent fields or labels required. Inference requires PyTorch,
NumPy and the same diff_surfel_rasterization operator as the experiment.
Example: python -B r34_points.py field.npz camera.npz output.npz
"""
import argparse
from pathlib import Path
import numpy as np

ITEMS={'xyz':(3,),'quat':(4,),'scale':(2,),'reference':(),'axis':(2,),'color':(3,),
       'coeff':(3,3),'origin':(3,)}
def inspect_arrays(a):
    if set(a)!=set(ITEMS):raise ValueError('Unexpected Gaussian field keys')
    n=len(a['xyz'])
    if n==0:raise ValueError('empty field')
    for k,tail in ITEMS.items():
        x=a[k]
        if x.dtype!=np.float32 or x.shape!=(n,*tail) or not np.isfinite(x).all():raise ValueError(k)
    if np.min(a['axis'])<0 or np.max(a['axis'])>np.float32(.86):raise ValueError('axis')
    if np.min(a['scale'])<=0 or np.min(a['reference'])<=0:raise ValueError('scale')
    if np.max(np.abs(np.linalg.norm(a['quat'],axis=1)-1.))>2.e-4:raise ValueError('rotation')
    assert sum(x.nbytes for x in a.values())==108*n
    return n
def read(path):
    with np.load(path,allow_pickle=False) as f:
        a={k:np.ascontiguousarray(f[k]) for k in f}
    inspect_arrays(a);return a
def cuda(a):
    import torch
    return {k:torch.as_tensor(x,device='cuda',dtype=torch.float32).contiguous() for k,x in a.items()}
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
    c=a['color']+(a['coeff']*(direction-a['origin'])[:,:,None]).sum(1)
    op=GaussianRasterizer(raster_settings=spec)
    rgb,_,m=op(means3D=X,means2D=torch.zeros_like(X),colors_precomp=c.clamp(0.,1.).contiguous(),
           opacities=alpha[:,None].contiguous(),scales=a['scale'],rotations=a['quat'])
    z=torch.where((m[5]>.01)&(m[1]>=.5),m[5],0.)
    return {'rgb':rgb.permute(1,2,0),'z':z,'alpha':m[1]}
if __name__=='__main__':
    import torch
    p=argparse.ArgumentParser()
    for arg in ['model','camera','output']:p.add_argument(arg,type=Path)
    v=p.parse_args();torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.no_grad(),np.load(v.camera,allow_pickle=False) as f:
        h,w=map(int,f['hw'])
        out=rays(cuda(read(v.model)),f['K'],f['w2c'],h,w)
        with v.output.open('xb') as dest:
            np.savez(dest,**{k:x.detach().cpu().numpy() for k,x in out.items()})
