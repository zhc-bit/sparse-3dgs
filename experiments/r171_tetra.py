"""R171C: adapt the pinned MAtCha tetrahedral extractor to a fixed K field.
Only the 3 source medians enter. No RGB, test poses, normals, masks or ground truth.
Use the upstream point generator, C++ Delaunay, TSDF integrator and binary search unmodified.
The number of input lattice sites is matched to three 672 x 504 grids, not to final faces.
"""
import os,sys,math,hashlib,importlib,random,contextlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch,numpy as np
from experiments import r43_record as R
from experiments.r43_record import match,sha
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
P=sha(Path(__file__))
BASE=R.checked(R.ROOT/'sparse-round2/job-911430/src/MAtCha-official')
SUB=R.checked(BASE/'2d-gaussian-splatting')
SHAS={
 '2d-gaussian-splatting/extract_mesh_adaptive_tsdf.py':'64878d5f2ec2b79fd9a744f5da1fda7d6a060258d9bb49d9bc5addae90de2dda',
 '2d-gaussian-splatting/scene/gaussian_model.py':'e30604ce884d9f887322e9f27c19b5634c933ec3e36f6a2d89096d8625d03d19',
 '2d-gaussian-splatting/utils/tetmesh.py':'d2aa2b6c7e289b206c32cdd48a7b1ba5bd7fb11ffda5ada4929e77678229fddf',
 'matcha/dm_extractors/adaptive_tsdf.py':'a55cd40da6aa9135df3336c4aeee7a48dc30a4db49e5983eeaae7c800942b61e'}
def library():
    for f,h in SHAS.items():match(BASE/f,h)
    if str(SUB) not in sys.path[:2]:sys.path[:0]=[str(SUB),str(BASE)]
    p=importlib.import_module('extract_mesh_adaptive_tsdf')
    import inspect
    for item,n in [(p,'extract_mesh_adaptive_tsdf.py'),(p.GaussianModel,'scene/gaussian_model.py'),(p.marching_tetrahedra,'utils/tetmesh.py'),(p.AdaptiveTSDF,'matcha/dm_extractors/adaptive_tsdf.py')]:
        assert Path(inspect.getfile(item)).resolve()==(BASE if n.startswith('matcha/') else SUB)/n
    print('TET_CODE171',P,str(p.cpp),flush=True)
    return p
def T(a):return torch.as_tensor(a,dtype=torch.float32,device='cuda').contiguous()
def cameras(s,p):
    vs=[]
    for j,(K,E,z) in enumerate(zip(s['k'],s['e'],s['z'])):
        H,W=z.shape
        proj=np.zeros((4,4),dtype='f8')
        # The pinned AdaptiveTSDF maps NDC with W/2, H/2, origin 0 (no subtract-0.5).
        proj[0,:3]=2*K[0]/W;proj[1,:3]=2*K[1]/H
        proj[0,2]-=1;proj[1,2]-=1;proj[2,2]=1;proj[3,2]=1.
        a=NS(uid=j,world_view_transform=T(E.T),projection_matrix=T(proj.T),image_height=H,
             image_width=W,camera_center=T(-E[:3,3]@E[:3,:3]),z=T(z[None]))
        color=a.z.new_zeros((3,H,W));a.rgb=color
        # Axis and projection audit at 16 off-axis source pixels and two metric depths.
        rows=np.array([[u,v,1.] for u in (.25,84,411,W-1.25) for v in (1.5,123,228,H-2.)])
        pts=rows@np.linalg.inv(K).T*np.linspace(.36,1.4,16)[:,None]
        x=(pts-E[:3,3])@E[:3,:3]
        from matcha.dm_extractors import adaptive_tsdf as integrator
        vp=integrator.transform_points_world_to_view(T(x[None]),[a])
        uv=integrator.transform_points_to_pixel_space(vp,[a],points_are_already_in_view_space=True,keep_float=True)[0]
        assert float((T(rows[:,:2])-uv).abs().max())<.002
        vs.append(a)
    return vs
@torch.no_grad()
def tetra(s,d,ratio=1./9.):
    p=library()
    from experiments import r46_rowengine as M
    from plyfile import PlyData
    geo,_=M.arrays(s['p'],s['field'])
    v=cameras(s,p)
    centers=torch.stack([a.camera_center for a in v])
    extent=1.1*torch.linalg.vector_norm(centers-centers.mean(0),dim=1).max().item()
    assert .01<extent<2.
    tag=NS(get_xyz=T(geo['xyz']),get_scaling=T(geo['scale']),_rotation=T(geo['quat']))
    log={};n=len(tag.get_xyz)
    def generator(**kw):
        x,scale,idx=p.GaussianModel.get_tetra_points(tag,return_idx=True,**kw)
        assert x.shape==(int(n*ratio)*9,3) and scale.shape==(len(x),1)
        assert scale.min()>0 and torch.isfinite(x).all()
        log.update(selection=hashlib.sha256(idx.contiguous().cpu().numpy().tobytes()).hexdigest(),
            lattice=len(x),centers=len(idx),ratio=ratio,seed=171)
        return x,scale
    tag.get_tetra_points=generator
    def render(cam,g,pipe,bg):
        assert g is tag and any(a is cam for a in v)
        return dict(surf_depth=cam.z,render=cam.rgb,surf_normal=None,rend_normal=None)
    d=R.checked(d);assert J/'tmp' in d.parents and not d.exists()
    random.seed(171);np.random.seed(171);torch.manual_seed(171)
    with patch.object(p,'render',render),patch.object(p,'get_cameras_spatial_extent',lambda views,device:extent):
        p.marching_tetrahedra_with_binary_search(model_path=str(d),name='Pile',iteration=0,views=v,
            gaussians=tag,pipeline=NS(depth_ratio=1.),background=T([0.,0.,0.]),filter_mesh=True,texture_mesh=False,
            downsample_ratio=ratio,gaussian_flatness=.0002,output_dir=str(d),truncation_margin=.005,
            interpolate_depth=True,interpolation_mode='bilinear',save_cells=False)
    f=R.checked(d/'tetra_mesh_binary_search_7.ply')
    assert f.stat().st_size<420000000
    g=PlyData.read(str(f))
    verts=g['vertex'].data;faces=g['face'].data['vertex_indices']
    x=np.stack([verts[key] for key in 'xyz'],axis=1).astype('f8')
    f0=np.stack(faces).astype('i4') if faces.dtype.hasobject else np.array(faces,dtype='i4')
    assert f0.shape==(len(f0),3) and f0.min()>=0 and f0.max()<len(x)
    meta=dict(program=P,code=SHAS,author='b119fd96e484fc81eb40623c1ea92ad3dbd3c21e',upstream=sha(f),extent=extent,
              margin=extent*.005,flatness=extent*.0002,steps=8,views=3,**log)
    print('TET171',s['n'],meta['lattice'],len(x),len(f0),flush=True)
    return (x,f0),meta
if __name__=='__main__':
    assert sys.argv[1]=='check'
    library()
