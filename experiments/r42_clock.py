"""Paired wall-clock R42. The first prediction in each process is cold. A second to
fourth prediction sees the same weights but has no access to previous scene assets.
Logs, source identifiers, timings and hashes are permanent. Outputs of duplicate
timing trials live only for a single trial, separate from the quality experiment.
"""
import time
_T0=time.monotonic()
import os,sys,gc,cv2,torch,numpy as np,subprocess,shlex,runpy,contextlib,shutil,argparse,tempfile
from pathlib import Path
from unittest.mock import patch
from .r32_sources import DEV,SOURCES,scoped,folder,io
from . import r41_triplet as k,r42_native as native,r42_prior as prior,matcha_stage as official

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
REPO=folder('R2')/'src/MAtCha-official'
LAB=folder('W')/'results/42D/paired'
SCRIPT=Path(__file__).resolve()
assert ROOT in LAB.resolve().parents and ROOT in SCRIPT.parents and ROOT in REPO.resolve().parents
def now():
    torch.cuda.synchronize()
    return time.monotonic()

def stamp(path,name,obj):
    io.put(path/(name+'.json'),obj)

def mark(start,events,d,stage,**extra):
    t=now();r=dict(stage=stage,elapsed=t-start,mono=t,alloc=torch.cuda.max_memory_allocated(),**extra)
    assert stage not in events
    events[stage]=r
    stamp(d,'events',events)
    print('STAGE42',stage,round(t-start,4),flush=True)

@contextlib.contextmanager
def working(wd):
    original=Path.cwd()
    assert folder('W') in wd.resolve(strict=True).parents
    try:
        os.chdir(wd);yield
    finally:os.chdir(original)

def ktime(a,m,d,b,start,events):
    n=a.scan
    manifest=folder('R41')/f'handoff/inputs/scan{n}.json'
    if not m:
        model,api,_=k.setup();m.update(model=model,api=api,net=k.getnet())
    mark(start,events,d,'weights')
    def wrap(group,name,label):
        fn=getattr(group,name)
        def run(*args,**kw):
            obj=fn(*args,**kw);mark(start,events,d,label);return obj
        return patch.object(group,name,run)
    group=k if a.arm=='K' else native
    with wrap(group,'estimate','depth_flow'),wrap(k,'movement','position'),wrap(k,'surface','field'),wrap(k,'export','common'):
        if a.arm=='K':
            k.run(manifest,b,m['api'],m['model'],m['net'],'K')
            target=b/f'scan{n}/K'
        else:
            native.run(n,'Native',m['api'],m['model'],m['net'],b)
            target=b/f'Native/scan{n}/K'
    mark(start,events,d,'receipts')
    result=io.read(target/'complete.json')
    assert result['field']['count']==1016064 and result['video']==0
    for path,h in result['files'].items():io.verified(target/path,h)
    stamp(d,'field-receipt',result)
    return dict(points=result['field']['count'],vertices=result['mesh']['vertices'],model=result['field']['sha'],
        mesh=result['mesh']['sha'],peak_b=result['peak'],grid_s=events['common']['elapsed'],method=a.arm)

def arguments(stage,src,out,model=None):
    return argparse.Namespace(root=ROOT,repo=REPO,scene=src,out=out,model=model,stage=stage,initial_count=None,resume_from=None)

def sfm(s,v,m,d):
    # Keep the official command, conversion and matcher; instantiate networks once per cold process.
    for q in [REPO/'2d-gaussian-splatting',REPO,REPO/'mast3r']:
        if str(q) not in sys.path:sys.path.insert(0,str(q))
    real=subprocess.run;seen=[];claims=[]
    def dispatch(argv,*args,**kwargs):
        if not (isinstance(argv,list) and len(argv)>1 and str(argv[1]).endswith('mast3r/run_mast3r.py')):
            return real(argv,*args,**kwargs)
        import mast3r.utils.path_to_dust3r
        from mast3r.model import AsymmetricMASt3R
        from mast3r.retrieval import processor
        base=AsymmetricMASt3R.from_pretrained;cls=processor.Retriever
        def model(path,*aa,**kk):
            assert Path(path).parent.resolve()==(REPO/'mast3r/checkpoints').resolve()
            if 'mast' not in m:m['mast']=base(path,*aa,**kk)
            claims.append('mast');return m['mast']
        def retrieval(path,*aa,**kk):
            assert kk['backbone'] is m['mast']
            if 'retrieval' not in m:m['retrieval']=cls(path,*aa,**kk)
            claims.append('ret');return m['retrieval']
        stamp(d,'sfm-command',dict(argv=argv,cwd=str(Path.cwd())))
        assert (Path.cwd()/'tmp').exists()==False
        prior.seed()
        with patch.object(AsymmetricMASt3R,'from_pretrained',side_effect=model),patch.object(processor,'Retriever',retrieval),patch.object(sys,'argv',argv[1:]):
            runpy.run_path(argv[1],run_name='__main__')
        seen.append(1)
        return subprocess.CompletedProcess(argv,0)
    with patch.object(subprocess,'run',dispatch):
        official.run(arguments('sfm',s,v))
    assert seen==[1] and claims==['mast','ret'],(seen,claims)
    assert sorted(int(p.stem) for p in (v/'images').glob('*.png'))==sorted(SOURCES)
    lines=[p.split() for p in (v/'sparse/0/images.txt').read_text().splitlines() if p.endswith('.png')]
    assert [(int(p[0]),int(p[8]),int(p[9][:-4])) for p in lines]==[(i+1,i+1,t) for i,t in enumerate(SOURCES)]
    stamp(d,'sfm-artifacts',io.read(v/'round2-sfm.json'))

def align(a,v,m,d,start,events):
    # Upstream appends a relative directory, but its module is imported before
    # switching to the per-trial chart working directory.
    path=str(REPO/'Depth-Anything-V2')
    if path not in sys.path:sys.path.insert(0,path)
    from matcha.pointmap import depthanythingv2 as module
    from matcha.dm_trainers import charts_alignment as ca
    original=module.apply_depthanything;load=module.load_model;train=ca.align_charts_in_parallel
    prior.seed();shapes=[];calls=[]
    def loader(**kw):
        assert kw['encoder']=='vitl'
        if 'single' not in m:
            if a.arm=='M0':
                io.verified(REPO/'Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth',official.WEIGHTS['depth_anything_v2_vitl'])
                m['single']=load(**kw)
            else:m['single']=prior.setup()[0]
        calls.append(1);mark(start,events,d,'depth_weights')
        return m['single']
    @torch.no_grad()
    def pred(model,image):
        if a.arm=='M0':out=original(model,image)
        else:
            src=(image.flip(dims=(-1,))*255).int().cpu().numpy().astype(np.uint8)
            x,hw=module.DepthAnythingV2.image2tensor(None,src,518)
            with patch.object(model.model,'_process_camera_estimation',lambda feats,h,w,out:out):
                output=model.forward(x[:,None],extrinsics=None,intrinsics=None,export_feat_layers=[],infer_gs=False,
                            use_ray_pose=False,ref_view_strategy='first')
            assert 'extrinsics' not in output and 'intrinsics' not in output
            z=output['depth'].squeeze().float();assert tuple(z.shape)==tuple(x.shape[-2:])
            out=prior.invert(z,hw).clone()
        assert torch.isfinite(out).all()
        shapes.append(list(out.shape))
        return out
    def begin(*args,**kwargs):
        assert len(shapes)==3 and calls==[1]
        prior.seed();mark(start,events,d,'priors',shapes=shapes)
        return train(*args,**kwargs)
    cmd=[str(REPO/'scripts/align_charts.py'),'--source_path',str(v),'--mast3r_scene',str(v),'--output_path',str(v)]
    wd=v/'chart-work';wd.mkdir()
    for name in ('configs','scripts','Depth-Anything-V2','matcha','2d-gaussian-splatting','mast3r'):
        (wd/name).symlink_to(REPO/name,target_is_directory=True)
    with working(wd),patch.object(sys,'argv',cmd),patch.object(module,'load_model',loader),patch.object(module,'apply_depthanything',pred),patch.object(ca,'align_charts_in_parallel',begin):
        runpy.run_path(cmd[0],run_name='__main__')
    assert len(shapes)==3 and calls==[1]
    stamp(d,'chart-artifacts',dict(sha=io.sha(v/'charts_data.npz'),command=cmd))

def child(stage,v,out,model,d):
    # Exact upstream subprocess, retain only final model. Record torch allocator peaks within each subprocess.
    real=subprocess.run;seen=[]
    def dispatch(argv,*args,**kwargs):
        if not (isinstance(argv,list) and len(argv)>1 and str(argv[1]).endswith('.py')):
            return real(argv,*args,**kwargs)
        if stage=='refine':
            i=argv.index('--checkpoint_iterations');assert list(map(int,argv[i+1:]))==list(range(1000,7000,1000))
            argv=argv[:i];assert argv[argv.index('--iterations')+1]=='7000' and '--use_mip_filter' in argv
        seen.append(1);stamp(d,stage+'-command',dict(argv=argv))
        code="""import sys,torch,runpy,os
sys.argv=sys.argv[1:]
sys.path[0]=os.path.dirname(os.path.realpath(sys.argv[0]))
try:runpy.run_path(sys.argv[0],run_name='__main__')
finally:
    torch.cuda.synchronize()
    open(%r,'x').write(str(torch.cuda.max_memory_allocated()))
""" % str(d/(stage+'-peak.txt'))
        return real([argv[0],'-B','-u','-c',code,*argv[1:]],*args,**kwargs)
    torch.cuda.synchronize();torch.cuda.empty_cache()
    with patch.object(subprocess,'run',dispatch):official.run(arguments(stage,v,out,model))
    assert seen==[1],stage
    receipt=io.read(out/('round2-'+stage+'.json'));stamp(d,stage+'-artifacts',receipt)
    return int((d/(stage+'-peak.txt')).read_text()),receipt['artifacts']


def count(p):
    with p.open('rb') as f:
        assert f.readline().strip()==b'ply'
        return int(next(s for s in f if s.startswith(b'element vertex ')).split()[-1])

@torch.no_grad()
def mesh_common(n,arm,model_dir,model_path,b):
    from . import r42_serve as serve
    from gaussian_renderer import GaussianModel
    cloud=GaussianModel(3);cloud.load_ply(str(model_path))
    assert cloud.active_sh_degree==3 and len(cloud.get_xyz)==count(model_path)
    g=(cloud.get_xyz,cloud.get_rotation,cloud.get_scaling,cloud.get_xyz*0.+.5,cloud.get_opacity)
    # Intrinsics and poses only. No previous prediction or field is read.
    K=[];E=[]
    for i in range(3):
        with np.load(folder('W')/f'results/42A/independent/scan{n}/K/camera{i}.npz') as f:
            assert set(f.files)=={'K','w2c','hw'} and list(f['hw'])==[504,672]
            K.append(f['K']);E.append(f['w2c'])
    w=dict(K=np.stack(K),E=np.stack(E))
    cameras=[serve.calibration(k0,e,504,672) for k0,e in zip(K,E)]
    z,stats=serve.resample(n,arm,g,cameras,'depth')
    item=serve.r7_mesh.write_mesh(b/'common.ply',serve.grid(w,z))
    assert item['vertices']>0
    return item,stats

def mtime(a,m,d,b,start,events):
    from . import r34_matcha
    n=a.scan
    r34_matcha.prepare(n,b)
    mark(start,events,d,'input')
    v=b/'native';sfm(b/'input',v,m,d)
    mark(start,events,d,'sfm')
    gc.collect();torch.cuda.empty_cache()
    align(a,v,m,d,start,events);mark(start,events,d,'charts')
    if a.front:
        return dict(method=a.arm,front=True,sfm=io.read(d/'sfm-artifacts.json')['artifacts'],
            charts=io.sha(v/'charts_data.npz'),peak_b=torch.cuda.max_memory_allocated())
    model=b/'model';gc.collect();torch.cuda.empty_cache()
    peak,art=child('refine',v,model,None,d);mark(start,events,d,'field',child_peak=peak)
    path,h=next(iter(art.items()));path=model/path
    assert count(path)>0
    item,stats=mesh_common(n,a.arm,model,path,b)
    mark(start,events,d,'common')
    gc.collect();torch.cuda.empty_cache()
    peak2,art2=child('mesh',v,b/'official',model,d)
    mark(start,events,d,'official',child_peak=peak2)
    path2,h2=next(iter(art2.items()))
    vertex=count(b/'official'/path2);assert vertex>0
    return dict(method=a.arm,points=count(path),vertices=item['vertices'],model=h,mesh=item['sha'],native_mesh=h2,
       native_vertices=vertex,grid_s=events['common']['elapsed'],stats=stats,
       official_s=events['field']['elapsed']+events['official']['elapsed']-events['common']['elapsed'],
       peak_b=max(peak,peak2,torch.cuda.max_memory_allocated()))

def run(a):
    assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert a.tag.replace('-','').isalnum() and a.scan in DEV
    env=os.environ
    env.update(GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False',PYTHONHASHSEED='601',
        PYTHONPATH=os.pathsep.join([str(SCRIPT.parents[1]),str(REPO),str(REPO/'2d-gaussian-splatting'),env.get('PYTHONPATH','')]),
        PATH=str(Path(sys.executable).parent)+os.pathsep+env['PATH'])
    assert Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT)
    dest=LAB/a.tag;dest.mkdir(parents=True,exist_ok=True)
    assert dest.resolve()==dest and len(os.environ['CUDA_VISIBLE_DEVICES'])==1
    torch.set_num_threads(2);cv2.setNumThreads(1);m={}
    for rep in range(a.warm+1):
        gc.collect();torch.cuda.empty_cache()
        t=now() if rep else (a.start or _T0)
        torch.cuda.reset_peak_memory_stats()
        d=dest/('warm'+str(rep) if rep else 'cold');d.mkdir()
        ident=dict(scan=a.scan,arm=a.arm,front=a.front,repeat=rep,device=env['CUDA_VISIBLE_DEVICES'],gpu=torch.cuda.get_device_name(),
            module=io.sha(SCRIPT),input=io.sha(folder('R41')/f'handoff/inputs/scan{a.scan}.json'),weights=k.base.FILES,
            official=official.OFFICIAL_SHA,seed=601,source=(SCRIPT.parents[1]/'source-commit.txt').read_text().strip())
        stamp(d,'request',ident)
        events={};mark(t,events,d,'runtime')
        with tempfile.TemporaryDirectory(dir=d,prefix='replicate-') as temp:
            b=Path(temp);assert not any(b.iterdir())
            if a.arm in ('K','Native'):value=ktime(a,m,d,b,t,events)
            else:value=mtime(a,m,d,b,t,events)
            duration=now()-t
            assert value['peak_b']>0
            stamp(d,'verified',dict(request=ident,mono_start=t,elapsed=duration,events=events,result=value))
            print('CLOCK42',a.tag,rep,a.arm,a.scan,round(duration,4),value.get('points'),value.get('grid_s'),value.get('official_s'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['K','Native','M0','M1']);p.add_argument('scan',type=int,choices=DEV)
    p.add_argument('tag');p.add_argument('--warm',type=int,choices=[0,1,3],default=0);p.add_argument('--start',type=float)
    p.add_argument('--front',action='store_true')
    run(p.parse_args())
