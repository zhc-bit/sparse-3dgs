"""R52 independent MAtCha builds. Clock42 official stages, fresh scene and process per build."""
import time,sys,os,subprocess,json,tempfile,argparse
from pathlib import Path
from unittest.mock import patch
from experiments import r46_fifteen as K
from experiments.r46_fifteen import sha,read,W
J=Path(os.environ['J']);D=J/'results/52';L=D/'selection/protocol.json'
PIN='e20c43bc0bec4a02624940d0c03f585ea11679219b88e58c259e6ef0977e37ab'
script=Path(__file__).resolve()
assert __debug__ and J.resolve()==J and K.ROOT in J.parents and J in script.parents and K.GPU=='0'
assert sha(L)==PIN and read(L)['model']['files']==W.code()
n,rep,arm=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
assert n in K.ALL and 1<=rep<=(3 if n in K.SIX else 1) and arm in ('M0','M1')
method={'M0':'MAtCha','M1':'MAtChaDA3'}[arm]
root=D/'build'/method/f'r{rep}/scan{n}'
f=K.SRC/f'scan{n}.json'
assert root.resolve()==root and sha(f)==read(L)['manifest'][str(n)]
def dump(p,x):
    with p.open('x') as fo:json.dump(x,fo,indent=1,sort_keys=True,allow_nan=False)
def child(d,start):
    import numpy as np,torch,cv2,gc
    from experiments import r42_clock as C,r34_matcha as ma,r42_camera as cal
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert d.parent==root and d.resolve()==d and C.ROOT in Path(tempfile.gettempdir()).resolve().parents
    env=os.environ
    env.update(GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',GRADIO_ANALYTICS_ENABLED='False',PYTHONHASHSEED='601',
        PYTHONPATH=os.pathsep.join([str(C.SCRIPT.parents[1]),str(C.REPO),str(C.REPO/'2d-gaussian-splatting'),env.get('PYTHONPATH','')]),
        PATH=str(Path(sys.executable).parent)+os.pathsep+env['PATH'])
    torch.set_num_threads(2);cv2.setNumThreads(1)
    def sensor(i,views):
        assert i==n and tuple(views)==K.VIEWS
        src=read(f);q=src['photos']
        assert src['units']=='m' and len(q)==3
        for v,p in zip(views,q):
            x=Path(p['file']);assert x.resolve()==x and K.ROOT in x.parents and x.name==f'{v:06d}.png'
        return (np.stack([p['K'] for p in q]),np.stack([p['w2c'] for p in q]),
                [p['file'] for p in q],[sha(f),*[p['sha256'] for p in q]])
    @torch.no_grad()
    def mesh(i,ar,model,path,b):
        from experiments import r42_serve as serve
        from gaussian_renderer import GaussianModel
        cloud=GaussianModel(3);cloud.load_ply(str(path))
        assert cloud.active_sh_degree==3 and len(cloud.get_xyz)==C.count(path)
        g=(cloud.get_xyz,cloud.get_rotation,cloud.get_scaling,cloud.get_xyz*0.+.5,cloud.get_opacity)
        k,e,_,_=sensor(i,K.VIEWS)
        k=cal.resize(k,(1200,1600),(504,672))
        w=dict(K=k,E=e)
        cams=[serve.calibration(x,y,504,672) for x,y in zip(k,e)]
        z,stats=serve.resample(i,ar,g,cams,'depth')
        item=serve.r7_mesh.write_mesh(b/'common.ply',serve.grid(w,z))
        assert item['vertices']>0
        np.savez(b/'median.npz',K=k,E=e,z=z)
        return item,stats
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    ident=dict(scan=n,arm=arm,repeat=rep,device=env['CUDA_VISIBLE_DEVICES'],gpu=torch.cuda.get_device_name(),
        module=sha(script),clock=sha(C.SCRIPT),input=sha(f),weights=C.k.base.FILES,plan=PIN,
        official=C.official.OFFICIAL_SHA,seed=601,source=(C.SCRIPT.parents[1]/'source-commit.txt').read_text().strip())
    C.stamp(d,'request',ident)
    b=d/'run';b.mkdir()
    events={};C.mark(start,events,d,'runtime')
    a=argparse.Namespace(arm=arm,scan=n,front=False)
    with patch.object(ma,'sensor',sensor),patch.object(C,'mesh_common',mesh),patch.object(C,'folder',lambda key:J if key=='W' else ma.folder(key)):
        value=C.mtime(a,{},d,b,start,events)
    duration=C.now()-start
    assert value['peak_b']>0 and sha(b/'common.ply')==value['mesh']
    for stage,sub in [('refine','model'),('mesh','official')]:
        for rel,h in read(d/(stage+'-artifacts.json'))['artifacts'].items():
            assert sha(b/sub/rel)==h
    C.stamp(d,'verified',dict(request=ident,mono_start=start,elapsed=duration,events=events,result=value,median=sha(b/'median.npz')))
    print('VERIFIED_MA',n,rep,arm,duration,value,flush=True)
def parent():
    root.mkdir(parents=True,exist_ok=True)
    done=root/'complete.json'
    if done.is_file():
        prev=read(done);assert sha(root/prev['path']/'verified.json')==prev['verified']
        print('MA_PRESENT',method,n,rep);return
    d=root/f"attempt{1+len(list(root.glob('attempt*')))}";d.mkdir()
    for _ in range(60):
        if not W.pids():break
        time.sleep(1)
    assert not W.pids()
    print('MA_BEGIN',n,rep,arm,d,flush=True)
    with (d/'train.log').open('x') as log,(d/'gpu.csv').open('x') as samples:
        start=time.monotonic()
        p=subprocess.Popen([sys.executable,'-Bu',str(script),str(n),str(rep),arm,'child',str(d),str(start)],cwd=d,stdout=log,stderr=subprocess.STDOUT)
        while p.poll() is None:
            try:
                q=W.query('gpu','memory.used,utilization.gpu,power.draw')
                print(time.monotonic()-start,q,W.pids(),sep=',',file=samples,flush=True)
            except Exception as ex:print('gpu query',repr(ex),flush=True)
            try:p.wait(timeout=1.5)
            except subprocess.TimeoutExpired:pass
    dump(d/'exit.json',dict(code=p.returncode,total=time.monotonic()-start))
    if p.returncode:
        with (d/'train.log').open('rb') as g:
            g.seek(max(g.seek(0,2)-1100,0));print(g.read().decode(errors='replace'))
        raise SystemExit(p.returncode)
    v=read(d/'verified.json');assert v['request']['plan']==PIN
    dump(done,dict(path=d.name,verified=sha(d/'verified.json'),log=sha(d/'train.log'),monitor=sha(d/'gpu.csv'),summary=v['result']))
    print('MA_DONE',n,rep,arm,v['elapsed'],v['result']['points'],v['result']['native_vertices'],flush=True)
if __name__=='__main__':
    if len(sys.argv)==4:parent()
    else:child(Path(sys.argv[5]),float(sys.argv[6]))
