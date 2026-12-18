"""R42E, fit 6 native K and paired MAtCha single-depth predictions.
No evaluation library or held-out data are called here. The two transfer cards
are disjoint. All new files are in the new round tree and the historical
sources are used read-only. The actual implementations remain pinned to R42.
"""
import time,os,sys,tempfile,hashlib,zipfile,argparse,platform,subprocess,json,gc,shutil
from pathlib import Path
from unittest.mock import patch
import cv2,torch,numpy as np
from . import r42_sixinputs as S,r42_native as NK,r42_camera as cal,r42_prior as prior
from . import r42_clock as wall,r42_common as common,r42_serve as serve
from .r42_sixinputs import SIX,SOURCES,E,W,ROOT,REPO,io,verified,scoped,save,folder
from .r32_motion import precise
LOCK='092cd7ccee54d68fa8f878f88f18205eae13bef80b1d0a9f3b33fa9fc8155cf8'
PLACEMENT={'0':[55,65,83],'1':[63,69,97]}
assert sorted(sum(PLACEMENT.values(),[]))==list(SIX)
def configure():
    env=os.environ
    env.update(GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False',PYTHONHASHSEED='601',
        PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),str(REPO),str(REPO/'2d-gaussian-splatting'),env.get('PYTHONPATH','')]),
        PATH=str(Path(sys.executable).parent)+os.pathsep+env['PATH'])
    assert ROOT in Path(tempfile.gettempdir()).resolve().parents and env['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1)
def metadata():
    return dict(code=io.sha(Path(__file__)),original=S.ORIGINAL,inputs=LOCK,
        algorithms={m.__name__:io.sha(Path(m.__file__)) for m in (NK,cal,prior,wall,common,serve,S,S.off)},
        assignment=PLACEMENT,paired='keep historical native separately, rerun paired DA2 if chart tensors differ',
        order=['Native','M0-align','M1-align','same-anchor','M1-full','M0-if-needed','mesh'],
        cameras=list(SOURCES),data=list(SIX),steps=7000,seed=601,intermediate_checkpoints=False,
        measured='quality runs, shared SfM excluded, cold and resident timings belong only to R42D',
        no_synthesis=True,final_export='official and median grid',retry='stage-local, failed attempts retained')
def plan(n,check=True):
    req=io.read(verified(E/'transfer-inputs.json',LOCK))['request']
    assert req['source']['r42_prior.py']==io.sha(Path(prior.__file__))
    assert req['source']['r42_native.py']==io.sha(Path(NK.__file__))
    if check:
        seal=io.read(E/'fit-protocol.json')
        assert seal['protocol']==metadata() and n in PLACEMENT[os.environ['CUDA_VISIBLE_DEVICES']]
    t=S.locked(n);p=S.path(n)
    s=io.read(p/'shared-check.json')
    assert s['sfm']==t['sfm'] and len(s['files'])==16
    if check:assert io.sha(p/'shared-check.json')==seal['copies'][str(n)]
    assert s['files']['round2-sfm.json']==t['sfm']
    return t,p,s
def register():
    S.git_preflight();configure()
    copies={};preview=[]
    for n in SIX:
        t,p,s=plan(n,False)
        copies[str(n)]=io.sha(p/'shared-check.json')
        for f,h in s['files'].items():verified(p/'shared'/f,h)
        a=S.historical_m(n)/'native'
        h=io.read(verified(a/'round2-sfm.json',t['sfm']))
        assert S.off.artifact_paths('sfm',p/'shared')==h['artifacts']
        assert not (p/'shared/charts_data.npz').exists()
        with np.load(verified(a/'charts_data.npz',t['prior']),allow_pickle=False) as f:
            sizes={k:list(f[k].shape) for k in ('pts','depths','confs','prior_depths','scale_factor')}
        with np.load(S.independent(n)/'median.npz',allow_pickle=False) as f:
            K=f['K'];x=f['E']
            assert K.shape==(3,3,3) and x.shape==(3,4,4)
        with np.load(S.config(n)/'aperture.npz',allow_pickle=False) as f:
            np.testing.assert_allclose(x,f['E'],atol=1.e-6,rtol=0.)
            # The historical K working camera has its original resize convention.
            assert np.isfinite(K).all() and abs(K[:,0,2]-336).max()<1.
            assert np.all(f['K'][:,0,0]>0)
        preview.append(dict(scan=n,chart=sizes,matchedK=K.tolist(),source=t['triplet']))
        print('READY42E',n,sizes['pts'],len(s['files']),flush=True)
    seal=save(E/'fit-protocol.json',dict(protocol=metadata(),copies=copies,commit=S.revision(),schema=preview))
    print('REGISTER42E',len(copies),seal,flush=True)

def fit_native(scans):
    global_api=None
    with patch.object(cal,'DEV',SIX),patch.object(NK,'DEV',SIX):
        for n in scans:
            q,p,s=plan(n)
            if global_api is None:
                model,api,_=S.k.setup();global_api=api,model,S.k.getnet()
            NK.run(n,'Native',*global_api,E/'42B/main')
            d=S.native(n);v=S.verify_files(d)
            ident=v['identity'];assert ident['inputs']['parent']==q['triplet']
            assert ident['arm']=='Native' and ident['steps']==[180,49,48,24]
            assert v['video']==0 and v['field']['count']==1016064 and v['mesh']['vertices']>0
            with np.load(d/'source.npz',allow_pickle=False) as f:
                assert f['full'].shape==(3,1200,1600) and f['full'].all() and f['valid'].all() and f['fine'].all()
            print('NATIVE42E',n,v['field']['count'],v['mesh']['vertices'],round(v['field_s'],4),
                round(v['total_s'],4),int(v['peak']),v['field']['sha'][:12],flush=True)

def member_hashes(f):
    def digest(stream):
        h=hashlib.sha256()
        for part in iter(lambda:stream.read(2**20),b''):h.update(part)
        return h.hexdigest()
    with zipfile.ZipFile(f) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        return {k:digest(z.open(k)) for k in sorted(z.namelist())}

def align(n,arm):
    q,p,s=plan(n)
    for f,h in s['files'].items():verified(p/'shared'/f,h)
    with patch.object(prior,'DEV',SIX):prior.run(n,arm)
    v=S.verify_files(p/arm,'alignment.json')
    assert len(v['prior'])==3 and [w['view'] for w in v['prior']]==list(SOURCES)
    assert v['identity']['sfm']==q['sfm'] and v['identity']['arm']==arm
    if arm=='M0':
        old=verified(S.historical_m(n)/'native/charts_data.npz',q['prior'])
        a,b=member_hashes(old),member_hashes(p/arm/'charts_data.npz')
        common_keys=set(a)&set(b);assert 'pts.npy' in common_keys and 'depths.npy' in common_keys
        diff=sorted(k0 for k0 in set(a)|set(b) if a.get(k0)!=b.get(k0))
        diag={}
        with np.load(old,allow_pickle=False) as x,np.load(p/arm/'charts_data.npz',allow_pickle=False) as y:
            for k0 in ['pts','depths','prior_depths','confs','scale_factor']:
                assert x[k0].shape==y[k0].shape
                u=np.abs(x[k0].astype('f8')-y[k0].astype('f8'))
                assert np.isfinite(u).all()
                diag[k0]=dict(mean=float(u.mean()),maximum=float(u.max()))
        save(p/'historical.json',dict(old=a,current=b,changed=diff,diagnostic=diag,retrain=bool(diff)))
        print('RERUN42E',n,bool(diff),','.join(diff),diag['pts']['mean'],flush=True)
    print('PRIOR42E',n,arm,round(v['timing']['total_s'],4),v['peak'],v['files']['charts_data.npz'][:12],flush=True)
def replay(n):
    q,p,s=plan(n);pair=[S.verify_files(p/a,'alignment.json') for a in ('M0','M1')]
    assert pair[0]['files']['rng.json']==pair[1]['files']['rng.json']
    assert all(x['identity']['sfm']==q['sfm'] for x in pair)
    for a,b in zip(pair[0]['prior'],pair[1]['prior']):
        assert all(a[k0]==b[k0] for k0 in ('view','image_hash','tensor','anchor_hash','net_W','net_H','W','H'))
    return q,p,pair
def compare(n):
    q,p,pair=replay(n);d=p/'audit'
    if not (d/'source-mesh.json').exists():
        with patch.object(common,'DEV',SIX):common.compare(n)
    z=io.read(d/'source-mesh.json')
    for key,r in z['meshes'].items():verified(d/(key+'.ply'),r['sha'])
    assert len(z['meshes'])==4
    for k0,h in z['source'].items():verified(p/k0/'alignment.json',h)
    verified(d/'common.csv',z['common']);verified(d/'depth-closure.csv',z['closure'])
    print('PAIR_OK42E',n,io.sha(d/'source-mesh.json')[:12],flush=True)

def use_old(n):
    r=io.read(S.path(n)/'historical.json')
    assert r['retrain']==(r['old']!=r['current'])
    return not r['retrain']
def train(n,arm):
    t,p,pair=replay(n)
    if arm=='M0' and use_old(n):
        print('ALIAS42E',n,'original M0 equal charts',flush=True);return
    assert arm in ('M0','M1') and (p/'audit/source-mesh.json').is_file()
    target=p/'models'/arm;src=p/arm
    for stage,where,previous in [('refine',target,None),('mesh',p/'final_meshes'/arm,target)]:
        where.mkdir(exist_ok=True,parents=True)
        done=where/'r42-done.json'
        request=dict(scan=n,arm=arm,sfm=t['sfm'],stage=stage,chart=io.sha(src/'charts_data.npz'),
          align=io.sha(src/'alignment.json'),pair=[io.sha(p/a/'alignment.json') for a in ('M0','M1')],
          protocol=io.sha(E/'fit-protocol.json'),code=io.sha(Path(__file__)),config=metadata()['algorithms'],
          device=os.environ['CUDA_VISIBLE_DEVICES'],model=None if previous is None else io.sha(previous/'r42-done.json'))
        save(where/'fit.json',request)
        if done.exists():
            r=io.read(done);assert r['inputs']==request and r['artifacts']==S.off.artifact_paths(stage,where)
            print('REUSE42E',n,arm,stage,r['vertices'],flush=True);continue
        evidence=where/('attempt-'+str(time.time_ns()));evidence.mkdir()
        meta=where/('round2-'+stage+'.json')
        if meta.exists():
            proof=io.read(meta);fp=proof['fingerprint']
            assert fp['official']==S.off.OFFICIAL_SHA
            assert fp['scene']==str(src) and fp['initial_count'] is None
            if stage=='refine':assert fp['charts']==request['chart']
            else:assert fp['cloud']==next(iter(io.read(previous/'r42-done.json')['artifacts'].values()))
            peak=None;elapsed=None;out=proof['artifacts']
        else:
            start=time.monotonic()
            peak,out=wall.child(stage,src,where,previous,evidence)
            elapsed=time.monotonic()-start
        assert len(out)==1 and out==S.off.artifact_paths(stage,where)
        if stage=='refine':
            cfg=(where/'cfg_args').read_text()
            assert 'sh_degree=3' in cfg and 'white_background=False' in cfg
            if peak is not None:
                argv=io.read(evidence/'refine-command.json')['argv']
                assert '--dense_data_path' not in argv and '--checkpoint_iterations' not in argv and '--use_mip_filter' in argv
                assert argv[argv.index('--iterations')+1]=='7000'
        vertices=wall.count(where/next(iter(out)));assert vertices>0
        save(done,dict(scan=n,arm=arm,stage=stage,inputs=request,vertices=vertices,artifacts=out,
           wall_s=elapsed,peak=peak,evidence=str(evidence),receipt=io.sha(meta)))
        print('TRAIN42E',n,arm,stage,vertices,round(elapsed or 0,4),peak,next(iter(out.values()))[:12],flush=True)

def load_original(n):
    t=S.locked(n);d=S.historical_m(n)/'models/native'
    if str(REPO/'2d-gaussian-splatting') not in sys.path:sys.path.insert(0,str(REPO/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    cfg=serve.ma.model_config(verified(d/'cfg_args',t['M0cfg']))
    assert cfg.sh_degree==3 and not cfg.white_background
    pc=GaussianModel(3)
    f=verified(d/'point_cloud/iteration_7000/point_cloud.ply',t['M0']);pc.load_ply(str(f))
    assert len(pc.get_xyz)==wall.count(f) and pc.active_sh_degree==3
    return 'M0',pc,t['M0'],len(pc.get_xyz)
def load_cloud(n,key):
    assert key in ('M1','M0','Historical')
    if key=='Historical' or (key=='M0' and use_old(n)):return load_original(n)
    with patch.object(serve,'DEV',SIX):return serve.load(n,key)
def grid_path(n,key):
    if key=='Historical' and use_old(n):key='M0'
    return S.path(n)/'common_grid'/key
def official_file(n,key):
    assert key in ('M1','M0','Historical')
    if key=='Historical' or (key=='M0' and use_old(n)):
        return verified(S.historical_m(n)/'final_meshes/native/tetra_mesh_binary_search_7.ply',S.locked(n)['M0mesh'])
    root=S.path(n)/'final_meshes'/key
    v=io.read(root/'r42-done.json')
    assert v['stage']=='mesh' and v['arm']==key and v['scan']==n
    f,h=next(iter(v['artifacts'].items()))
    return verified(root/f,h)
@torch.no_grad()
def grid(n):
    # Same three cameras, extraction and mesh implementation as R42. Only K
    # and poses are used from the independent export. No archived depth.
    t,p,s=plan(n);precise()
    base=S.independent(n)
    z=io.read(verified(base/'complete.json',t['independent']))
    with np.load(verified(base/'median.npz',z['files']['median.npz']),allow_pickle=False) as f:
        w=dict(K=f['K'],E=f['E'])
    cams=[serve.calibration(k,e,504,672) for k,e in zip(w['K'],w['E'])]
    keys=['M0','M1']+([] if use_old(n) else ['Historical'])
    for key in keys:
        d=grid_path(n,key);d.mkdir(exist_ok=True,parents=True)
        t0=wall.now();name,pc,h,c=load_cloud(n,key)
        out=official_file(n,key)
        if not (d/'mesh.json').exists():
            g=(pc.get_xyz,pc.get_rotation,pc.get_scaling,pc.get_xyz*0.+.5,pc.get_opacity)
            depth,counts=serve.resample(n,key,g,cams,'depth')
            assert depth.shape==(3,504,672)
            serve.table(d/'counts.csv',counts)
            io.npz_atomic(d/'median.npz',z=depth,**w)
            m=serve.r7_mesh.write_mesh(d/'surface.ply',serve.grid(w,depth))
            save(d/'mesh.json',dict(**m,model=h,coordinates=z['files']['median.npz'],depth=io.sha(d/'median.npz'),
                code=io.sha(Path(__file__)),count=c,official=io.sha(out),elapsed=wall.now()-t0))
            del g
        r=io.read(d/'mesh.json')
        assert r['model']==h and c==r['count'] and r['official']==io.sha(out) and r['vertices']>0
        verified(d/'surface.ply',r['sha']);verified(d/'median.npz',r['depth'])
        print('GRID42E',n,key,c,r['vertices'],round(r['elapsed'],4),h[:12],r['sha'][:12],flush=True)
        del pc;gc.collect();torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['register','native','prior','compare','train','grid'])
    parser.add_argument('--arm',choices=['M0','M1'])
    parser.add_argument('--scan',type=int,nargs='+',choices=SIX)
    a=parser.parse_args();configure()
    if a.action=='register':register();return
    assert a.scan and len(set(a.scan))==len(a.scan)
    for n in a.scan:plan(n)
    print('PROCESS42E',S.revision(),a.action,a.scan,os.environ['CUDA_VISIBLE_DEVICES'],
          torch.cuda.get_device_name(),io.sha(E/'fit-protocol.json'),flush=True)
    if a.action=='native':fit_native(a.scan);return
    assert len(a.scan)==1;n=a.scan[0]
    if a.action=='prior':align(n,a.arm)
    elif a.action=='compare':compare(n)
    elif a.action=='train':train(n,a.arm)
    else:grid(n)
if __name__=='__main__':main()
