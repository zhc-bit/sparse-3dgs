"""R8A. Full-field calibrated renders of the immutable 7000-step A0.
Does not use the DTU scan or any withheld observation.
"""
from pathlib import Path
import sys,os,subprocess,time,argparse
from types import SimpleNamespace
import numpy as np
from . import real_anchor_surface as s
from .r4_c6_gaussian_readout import calibrated_camera,raster_self_check,PIN,model_config
from .r7_sweep import NS,IDS,scoped,rescale
from .r7_mesh import folder
def run(n):
    d=folder('R8')/'native'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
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
        for size in (256,512,1024):
            for cid in IDS:
                v=cams[cid];K=rescale(v['K'],size)
                c=calibrated_camera(dict(K=K,w2c=v['w2c']),torch,size,size)
                out=render(c,pc,pipe,bg)
                alpha=out['rend_alpha'][0].cpu().numpy()
                z=out['surf_depth'][0].cpu().numpy()
                assert (alpha.shape==z.shape==(size,size)) and np.isfinite(alpha).all()
                g=np.where((alpha>=.5)&np.isfinite(z)&(z>0),z,0.)
                wh=size//256
                old=v['median_m']
                valid=v['mapped_valid'].astype(bool)&(v['alpha']>=.5)&np.isfinite(old)&(old>0)
                prior=np.where(valid,old,0.).repeat(wh,0).repeat(wh,1)
                joint=(g>0)&(prior>0)
                f=d/f'v{cid}_{size}.npz'
                s.npz_atomic(f,K=K,w2c=v['w2c'],g=g,alpha=alpha,orig=prior,
                    normal=out['rend_normal'].cpu().numpy().astype('f2'),
                    rgb=out['render'].cpu().numpy().astype('f2'))
                info=dict(file=s.sha(f),prior=int((prior>0).sum()),hit=int((g>0).sum()),
                    filled=int(((prior==0)&(g>0)).sum()),lost=int(((prior>0)&(g==0)).sum()),
                    changed20=int((joint&(abs(prior-g)>.020)).sum()))
                meta['outputs'][f.name]=info
                print(n,cid,size,*[info[k] for k in ('prior','hit','filled','lost','changed20')],flush=True)
        meta.update(seconds=time.monotonic()-t,peak=int(torch.cuda.max_memory_allocated()))
        s.put(d/'sealed.json',meta)
        print('SEALED',n,meta['identity'],meta['seconds'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,required=True,choices=NS)
    run(a.parse_args().scan)

