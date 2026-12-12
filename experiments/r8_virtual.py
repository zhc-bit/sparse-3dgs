"""8D2: interpolate only the three authorized inputs. Frozen Gaussian surfels, no held-out pose."""
from pathlib import Path
import sys,os,subprocess,time,argparse
from types import SimpleNamespace
import numpy as np
from . import real_anchor_surface as s
from .r4_c6_gaussian_readout import calibrated_camera,raster_self_check,PIN,model_config
from .r7_sweep import NS,IDS,scoped,rescale
from .r7_mesh import folder
def targets(views):
    from scipy.spatial.transform import Rotation,Slerp
    q={}
    for j,(a,b) in enumerate(zip(IDS,IDS[1:])):
        A,B=views[a],views[b]
        cams=np.stack((A['w2c'],B['w2c'])).astype('f8')
        ctr=np.linalg.inv(cams)[:,:3,3]
        f=Slerp([0.,1.],Rotation.from_matrix(cams[:,:3,:3]))
        for i in range(1,5):
            t=i/5.;R=f(t).as_matrix(); c=ctr[0]*(1-t)+ctr[1]*t
            E=np.eye(4);E[:3,:3]=R;E[:3,3]=-R@c
            K=A['K']*(1-t)+B['K']*t
            assert np.isclose(np.linalg.det(R),1) and np.linalg.norm(R@c+E[:3,3])<1.e-9
            q['s'+str(j)+str(i)]=dict(K=K,w2c=E)
    return q
def run(n):
    d=folder('R8')/'virtual'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src=folder('R4')/'replay-optimizer'/f'scan{n}'
    p=src/'point_cloud/iteration_7000/point_cloud.ply'
    repo=folder('R2')/'src/MAtCha-official'
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    import torch
    from gaussian_renderer import GaussianModel,render
    cfg=model_config(src/'cfg_args')
    key=f'scan{n}'
    _,cams,digest=s.load_input(folder('R6')/'6A'/key/'local/staging'/key/'derived-r3',n)
    meta=dict(scan=n,identity=s.sha(p),config=s.sha(src/'cfg_args'),calibration=digest,
        code=s.sha(Path(__file__)),renderer=PIN,device=torch.cuda.get_device_name(),outputs={})
    t=time.monotonic()
    with torch.no_grad():
        meta['probe']=raster_self_check(torch)
        pc=GaussianModel(cfg.sh_degree)
        pc.load_ply(str(p))
        pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=1.,debug=False)
        bg=torch.full((3,),float(cfg.white_background),dtype=torch.float32,device='cuda')
        cams=targets(cams)
        for size in (256,512,1024):
            for cid in cams:
                v=cams[cid];K=rescale(v['K'],size)
                c=calibrated_camera(dict(K=K,w2c=v['w2c']),torch,size,size)
                out=render(c,pc,pipe,bg)
                alpha=out['rend_alpha'][0].cpu().numpy()
                z=out['surf_depth'][0].cpu().numpy()
                assert (alpha.shape==z.shape==(size,size)) and np.isfinite(alpha).all()
                g=np.where((alpha>=.5)&np.isfinite(z)&(z>0),z,0.)
                f=d/f'{cid}_{size}.npz'
                assert g.shape==(size,size) and np.count_nonzero(g)>0
                s.npz_atomic(f,K=K,w2c=v['w2c'],g=g,alpha=alpha)
                info=dict(file=s.sha(f),hit=int((g>0).sum()),opaque=int((alpha>=.9).sum()))
                meta['outputs'][f.name]=info
                print(n,cid,size,info['hit'],info['opaque'],flush=True)
        meta.update(seconds=time.monotonic()-t,peak=int(torch.cuda.max_memory_allocated()))
        s.put(d/'sealed.json',meta)
        print('SEALED',n,meta['identity'],meta['seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,required=True,choices=NS)
    run(a.parse_args().scan)

