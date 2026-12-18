"""M0 versus single-image DA3-Large with identical MAtCha SfM, tensors and chart alignment.
No DA3 camera tokens, pose decode, multi-view inference or confidence input. No GT.
"""
import os,sys,subprocess,argparse,random,time,hashlib,runpy,shutil,json
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np,torch
import torch.nn.functional as F
from . import matcha_stage as official
from .r32_sources import io, scoped,folder,table,DEV,SOURCES
from .r22_gauge import setup,base

def seed():
    random.seed(601);torch.manual_seed(601);np.random.seed(601)

def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def invert(z,size):
    assert z.ndim==2 and torch.isfinite(z).all() and (z>0).all()
    return F.interpolate(z.float().reciprocal()[None,None],size=size,mode='bilinear',align_corners=True)[0,0]

def test():
    y,x=torch.meshgrid(torch.linspace(-1,1,42),torch.linspace(-1,1,56),indexing='ij')
    z=1./(2+.25*x-.125*y)
    d=invert(z,(108,144));Y,X=torch.meshgrid(torch.linspace(-1,1,108),torch.linspace(-1,1,144),indexing='ij')
    truth=2+.25*X-.125*Y
    assert (d-truth).abs().max()<1e-6 and d[0,-1]>d[-1,0]
    for b in [0.,float('nan'),-1.]:
        v=z.clone();v[0,0]=b
        try:invert(v,(108,144))
        except AssertionError:continue
        raise AssertionError('invalid image accepted')
    print('SLANT_MAX',float((d-truth).abs().max()),flush=True)

def make_scene(n,arm,src,repo):
    assert n in DEV and arm in ('M0','M1')
    root=scoped(src/f'scan{n}');s=scoped(root/'shared');v=scoped(root/arm)
    rec=io.read(s/'round2-sfm.json')
    assert rec['fingerprint']['official']==official.OFFICIAL_SHA
    art=official.artifact_paths('sfm',s);assert art==rec['artifacts']
    assert sorted(int(p.stem) for p in (s/'images').glob('*.png'))==sorted(SOURCES)
    lines=[p.split() for p in (s/'sparse/0/images.txt').read_text().splitlines() if p.endswith('.png')]
    assert [(int(p[0]),int(p[8]),int(p[9][:-4])) for p in lines]==[(i+1,i+1,t) for i,t in enumerate(SOURCES)]
    v.mkdir(parents=True,exist_ok=True)
    for k in ['pointmaps','images','sparse']:
        if not (v/k).exists():shutil.copytree(s/k,v/k)
    for k in ['cameras.json','points.ply','round2-sfm.json']:
        if not (v/k).exists():shutil.copyfile(s/k,v/k)
    assert official.artifact_paths('sfm',v)==art
    assert io.sha(v/'round2-sfm.json')==io.sha(s/'round2-sfm.json')
    return v,dict(scan=n,arm=arm,sfm=io.sha(s/'round2-sfm.json'),code=io.sha(Path(__file__)),source=official.OFFICIAL_SHA,
        config=io.sha(repo/'configs/charts_alignment/default.yaml'),seed=601,
        weights=base.FILES if arm=='M1' else official.WEIGHTS['depth_anything_v2_vitl'])

def run(n,arm):
    repo=folder('R2')/'src/MAtCha-official'
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==official.OFFICIAL_SHA
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip()
    v,identity=make_scene(n,arm,folder('C'),repo)
    stamp=v/'alignment.json'
    if stamp.exists():
        q=io.read(stamp)
        assert identity==q['identity']
        for name,h in q['files'].items():io.verified(v/name,h)
        print('VERIFIED',arm,n,flush=True);return
    io.put(v/'request.json',identity)
    wd=v/'work';wd.mkdir(exist_ok=True)
    for k in ('configs','scripts','Depth-Anything-V2','matcha','2d-gaussian-splatting','mast3r'):
        if not (wd/k).exists():(wd/k).symlink_to(repo/k,target_is_directory=True)
        assert scoped(wd/k)==scoped(repo/k)
    os.chdir(wd)
    sys.path[:0]=[str(repo),str(repo/'2d-gaussian-splatting')]
    from matcha.pointmap import depthanythingv2 as module
    from matcha.dm_trainers import charts_alignment as ca
    original=module.apply_depthanything;fit=module.fit_depth_to_point_cloud
    load=module.load_model;train=ca.align_charts_in_parallel
    test();seed();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    report=[];info=[];timing={};tensors=[];anchors=[];source_depth=[];prior=[]
    def loader(**kwargs):
        assert kwargs['encoder']=='vitl'
        if arm=='M0':
            io.verified(repo/'Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth',identity['weights'])
            model=load(**kwargs)
        else:
            model=setup()[0]
            assert model.model.cam_dec is not None
        torch.cuda.synchronize();timing['load_at']=time.monotonic()-start;return model
    @torch.no_grad()
    def pred(model,image):
        src=(image.flip(dims=(-1,))*255).int().cpu().numpy().astype(np.uint8)
        x,hw=module.DepthAnythingV2.image2tensor(None,src,518)
        assert tuple(x.shape[:2])==(1,3)
        a=time.monotonic()
        if arm=='M0':
            # Unchanged official predictor (including its default interpolation).
            out=original(model,image)
            invalid=int((~torch.isfinite(out)|(out<=0)).sum())
        else:
            with patch.object(model.model,'_process_camera_estimation',lambda feats,h,w,out:out):
                output=model.forward(x[:,None],extrinsics=None,intrinsics=None,export_feat_layers=[],
                     infer_gs=False,use_ray_pose=False,ref_view_strategy='first')
            assert 'extrinsics' not in output and 'intrinsics' not in output
            z=output['depth'].squeeze().float()
            assert z.ndim==2 and tuple(z.shape)==tuple(x.shape[-2:])
            invalid=int((~torch.isfinite(z)|(z<=0)).sum())
            print('SINGLE_DA3',len(info),tuple(x.shape),invalid,flush=True)
            out=invert(z,hw).clone()
        assert tuple(out.shape)==tuple(hw) and torch.isfinite(out).all()
        torch.cuda.synchronize()
        info.append(dict(image_hash=digest(image),tensor=digest(x),H=int(hw[0]),W=int(hw[1]),
                    net_H=int(x.shape[2]),net_W=int(x.shape[3]),invalid_prior=invalid,forward_s=time.monotonic()-a))
        return out
    @torch.no_grad()
    def fit_hook(**kw):
        i=int(kw['camera_idx']);cams=kw['training_cameras']
        name=int(cams.gs_cameras[i].image_name.split('.')[0])
        assert name==SOURCES[len(report)] and len(info)==len(report)+1
        assert not kw.get('use_fov_mask',False) and not kw['return_alpha_beta'] and not kw['use_rasterizer']
        z=fit(**kw);a,b=fit(**{**kw,'return_alpha_beta':True})
        disp=kw['disp'];pts=kw['pts'];cam=cams.p3d_cameras[i]
        d,ok=module.get_points_depth_in_depthmap(pts,disp,cam)
        ref=cam.get_world_to_view_transform().transform_points(pts)[...,2]
        predz=1./(a+b*d)
        valid=ok&(ref>0)&torch.isfinite(predz)&(predz>0)
        scale=(ref[valid]*d[valid]).median()
        e=(predz[valid]-ref[valid]).abs()*1000.
        assert valid.any() and torch.isfinite(z).all()
        pre=(scale/d[valid]-ref[valid]).abs()*1000.
        m=dict(scan=n,arm=arm,view=name,anchor_hash=digest(pts),total=len(ref),used=int(valid.sum()),
            nonpositive_depth=int((z<=0).sum()),out_of_fov=int((~ok).sum()),offset=a,slope=b,
            raw_inv_mae=float((d[valid]-1/ref[valid]).abs().mean()),pre_scaled_mm=float(pre.mean()),
            post_mm=float(e.mean()),med_mm=float(e.median()),in5=float((e<=5).float().mean()),
            in20=float((e<=20).float().mean()),**info[-1])
        print('ANCHORFIT',name,m['used'],m['net_H'],m['net_W'],a,b,m['post_mm'],m['in5'],m['nonpositive_depth'],flush=True)
        report.append(m);table(v/'prior.csv',report)
        prior.append(disp.cpu().numpy());source_depth.append(z.cpu().numpy())
        return z
    def train_hook(*args,**kwargs):
        assert len(report)==len(info)==3
        seed()
        rng=torch.get_rng_state()
        timing['align_at']=time.monotonic()-start
        io.npz_atomic(v/'initial.npz',disp=np.stack(prior),z=np.stack(source_depth),
            xyz=args[0].points3d.detach().cpu().numpy())
        io.put(v/'rng.json',dict(cpu=digest(rng),cuda=digest(torch.cuda.get_rng_state())))
        print('ALIGN',n,arm,flush=True)
        return train(*args,**kwargs)
    command=[str(repo/'scripts/align_charts.py'),'--source_path',str(v),'--mast3r_scene',str(v),'--output_path',str(v)]
    with patch.object(sys,'argv',command),patch.object(module,'load_model',loader),patch.object(module,'apply_depthanything',pred),patch.object(module,'fit_depth_to_point_cloud',fit_hook),patch.object(ca,'align_charts_in_parallel',train_hook):
        runpy.run_path(command[0],run_name='__main__')
    torch.cuda.synchronize();timing['total_s']=time.monotonic()-start
    with np.load(v/'charts_data.npz',allow_pickle=False) as f:
        for key in ('pts','depths','prior_depths','confs'):assert np.isfinite(f[key]).all()
    files={name:io.sha(v/name) for name in ('prior.csv','initial.npz','rng.json','charts_data.npz','cameras.json')}
    out=dict(identity=identity,files=files,timing=timing,prior=report,peak=torch.cuda.max_memory_allocated(),command=command)
    if arm=='M1':
        baseline=io.read(v.parent/'M0/alignment.json')
        assert baseline['identity']['sfm']==identity['sfm'] and baseline['files']['rng.json']==files['rng.json']
        for x,y in zip(report,baseline['prior']):
            for key in ['view','anchor_hash','tensor','image_hash','net_W','net_H','W','H']:assert x[key]==y[key],key
    io.put(stamp,out)
    print('ALIGNED42',n,arm,timing,files['charts_data.npz'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scan',type=int,choices=DEV);p.add_argument('arm',choices=['M0','M1']);a=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    run(a.scan,a.arm)
