"""Frozen R177 Gaussian field replay on V100. No estimation, mesh score or media.

python -Bu "$R/r181_v100.py" GPU SCAN [--arms 3 5 10n 10]
Export V,J,R,READOUT178,R177_ROOT. Use the verified sm70 torch installation.
3,5,10 are primary, 10n is the joint nearest control. Jobs never modify J.
"""
import argparse
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS

HERE = Path(__file__).absolute()
BASE = Path('/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab')
READER = '49d21f52ce31123b03b2776fda639cc021a5beebfde5d3ed377a2d1f755f0074'
POINTS = '88028e979ed5b89b6126e73ee7bc2326165314804508bc4589b37f75818d5fc7'
ARMS = {'3':(3,'primary'), '5':(5,'primary'), '10n':(10,'nearest'), '10':(10,'primary')}


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p,p)
    return p


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def setup(a):
    v,j,r = [Path(os.environ[k]) for k in ('V','J','R')]
    need(__debug__ and v==BASE==v.resolve() and safe(v,j)==v/'r173-2915348'
         and safe(v,r)==v/'final-31184735' and safe(r,HERE)==HERE,'workspace')
    slot = str(a.gpu)
    need(os.environ.get('CUDA_VISIBLE_DEVICES',slot) in (slot,'0,1,2,3'),'one assigned card')
    work = safe(r,r/f'worker{slot}')
    work.mkdir(exist_ok=True)
    lock = safe(work,work/'replay.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for key in ('HOME','TMPDIR','TMP','TEMP','CUDA_CACHE_PATH','TORCH_EXTENSIONS_DIR',
                'XDG_CACHE_HOME','XDG_CONFIG_HOME','TORCH_HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR'):
        p = safe(work,work/key)
        p.mkdir(exist_ok=True)
        os.environ[key] = str(p)
    tempfile.tempdir = os.environ['TMPDIR']
    os.environ.update(CUDA_VISIBLE_DEVICES=slot,CUBLAS_WORKSPACE_CONFIG=':4096:8',
                      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1',OPENCV_OPENCL_RUNTIME='disabled')
    os.chdir(work)
    import torch as t
    import numpy as np
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    need(t.cuda.device_count()==1 and t.cuda.get_device_capability()==(7,0) and
         'V100' in t.cuda.get_device_name() and 'sm_70' in t.cuda.get_arch_list(),'sm70 torch required')
    print('DEVICE',slot,t.cuda.get_device_name(),t.__version__,flush=True)
    path=safe(j,Path(os.environ['READOUT178']))
    need(sha(path)==READER,'reader version')
    spec=importlib.util.spec_from_file_location('r178_readout',path)
    D=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    H=D.load_module(j,path.parent/'r178_held.py',D.HELD,'r178_held')
    M=D.load_module(j,path.parent/'r178_metrics.py',D.METRICS,'r178_metrics')
    H.cv2.setNumThreads(1)
    H.cv2.ocl.setUseOpenCL(False)
    pc=j/'pile'
    build=safe(j,pc/'v100/gpu0/5fee2ce7875ce5d9')
    if not (build/'surfel.json').is_file():
        build=safe(j,pc/'v100/gpu1/5fee2ce7875ce5d9')
    surf=build/'surfel'
    proof=D.read(build/'surfel.json')
    binary,=list((surf/'diff_surfel_rasterization').glob('_C*.so'))
    need(sha(safe(build,binary))==proof['binary'] and proof['recipe']['arch']=='7.0'
         and proof['recipe']['gpu']['torch']==str(t.__version__),'sm70 receipt')
    port=safe(j,pc/('port-'+D.PORT[:12]))
    root=port/'engine'
    sys.path[:0]=[str(surf),str(root)]
    from diff_surfel_rasterization import _C
    need(Path(_C.__file__).resolve()==binary,'rasterizer')
    from experiments import r43_points as sh
    point_file=safe(root,Path(sh.__file__))
    need(sha(point_file)==POINTS,'SH basis or rays changed')
    code=safe(j,Path(os.environ.get('R177_ROOT',Path(os.environ.get('RUN177',path)).parent)))
    for name,pin in D.PINS.items():
        D.load_module(j,code/(name+'.py'),pin,name)
    A=sys.modules['r177_appearance']
    def match(p,h):
        need(sha(safe(j,p))==h,p)
        return p
    C=NS(R=NS(read=D.read,match=match),A=NS(D=NS(sh=sh)))
    version=dict(script=sha(HERE),reader=READER,points=POINTS,appearance=D.PINS,
                 runtime='V100 frozen Gaussian only',gpu=t.cuda.get_device_name(),torch=str(t.__version__),
                 cuda=t.version.cuda,surfel=proof['binary'],source_plan=sha(port/'config.json'),
                 protocol=M.protocol(),lpips=os.environ.get('R178_LPIPS_SHA256'))
    return NS(j=j,r=r,lock=lock,D=D,H=H,M=M,C=C,A=A,t=t,np=np,version=version)


def load(b,n,arm):
    N,key=ARMS[arm]
    folder=safe(b.j,b.j/f'out/R177/scan{n}-n{N}'/key)
    files=sorted(folder.glob('attempt-*/complete.json'))
    need(len(files)==1,('require one sealed run',folder,len(files)))
    pin=sha(safe(folder,files[0]))
    q=b.D.model(b.j,files[0].parent,pin,b.H)
    need(q.q['engine']==b.version['source_plan'] and q.s==N and q.n==n and
         q.cfg['variant']==key,'wrong frozen joint field')
    cams,cam=b.D.sources(b.j,b.H,q)
    return q,cam


def replay(b,n,arm,q,ref,bank,held,metric):
    D,A,t,np=b.D,b.A,b.t,b.np
    D.pair(q,ref)
    ident=dict(version=b.version,field=q.stamp,reference=None if ref is None else ref.stamp,
               held=held,lpips=metric.status,scope='cross-device replay, camera means, no mesh metrics')
    token=D.signature(ident)
    out=safe(b.r,b.r/'replay181'/f'scan{n}-{arm}'/token[:16])
    out.mkdir(parents=True,exist_ok=True)
    lock=safe(out,out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('FIELD181',n,arm,out,q.stamp['complete'],flush=True)
    D.publish(out/'manifest.json',ident)
    t.cuda.reset_peak_memory_stats()
    geo,reader,_=A.restore(b.C,q.f,q.stamp['field'])
    def draw(k,e,h,w):
        a=A.render(b.C,geo,reader.color(A.pose_center(e)),k,e,h,w)
        arrays={key:x.detach().cpu().numpy() for key,x in a.items()}
        need(all(np.isfinite(x).all() for x in arrays.values()),'nonfinite render')
        return arrays
    drift=[]
    with np.load(q.f/'median.npz',allow_pickle=False) as src:
        for old,k,e,z in zip(q.mesh['projections'],src['K'],src['E'],src['z']):
            image=draw(k,e,504,672)
            got={k:D.raw(x) for k,x in image.items()}
            err=np.abs(z.astype('f8')-image['z'])*1000
            drift.append(dict(camera=old['id'],expected=old['sha'],observed=got,
                         identical={k:got[k]==old['sha'][k] for k in got},
                         z_changed=int((err>0).sum()),over1mm=int((err>1).sum()),
                         max_mm=float(err.max()),mean_mm=float(err.mean()),
                         coverage_flips=int(((image['z']>.01)!=(z>.01)).sum())))
    need(len(drift)==q.s,'source count')
    D.publish(out/'drift.json',drift)
    exact=all(all(x['identical'].values()) for x in drift)
    print('SOURCE181',n,arm,'exact',exact,'changed_z',sum(x['z_changed'] for x in drift),
          'over1mm',sum(x['over1mm'] for x in drift),flush=True)
    records,checks={},{}
    flat=[]
    for i,v in enumerate(b.H.TEST):
        path=out/f'cam-{v:02d}.json'
        K,E=bank.camera(n,v)
        camera=dict(scan=n,view=v,K=D.raw(K),E=D.raw(E),token=token)
        if not path.exists():
            t.cuda.synchronize()
            tic=time.monotonic()
            image=draw(K,E,1200,1600)
            seconds=time.monotonic()-tic
            view=bank.read(n,v)
            need(np.array_equal(view.K,K) and np.array_equal(view.E,E),'camera drift')
            score=b.M.gaussian_score(view,**image,lpips=metric)
            data=dict(camera=camera,score=score,render_d2h_seconds=seconds,
                      sha={k:D.raw(x) for k,x in image.items()})
            D.publish(path,dict(data=data,sha=D.signature(data)))
            del view,image
        record=D.read(path)
        need(D.signature(record['data'])==record['sha'] and record['data']['camera']==camera,'camera checkpoint')
        records[v]=record['data']['score']
        checks[str(v)]=sha(path)
        for region,score in records[v].items():
            flat.append(dict(scan=n,arm=arm,camera=v,region=region,**{
                k:score[k] for k in ('n','psnr','ssim','lpips','hit1','hit5','miss_rate','L20','mean_alpha')}))
        if i%5==4:
            print('CAM181',n,arm,i+1,flush=True)
    summary=b.M.summarize(records)
    D.publish(out/'metrics.csv',D.table(flat))
    D.publish(out/'summary.json',summary)
    need(sha(q.d/'complete.json')==q.stamp['complete'] and sha(bank.d/'verified.json')==held['receipt'],
         'input changed')
    done=dict(token=token,views=25,cameras=checks,exact_source=exact,files={
        p:sha(out/p) for p in ('summary.json','manifest.json','metrics.csv','drift.json')})
    D.publish(out/'complete.json',done)
    x,y=summary['camera']['whole'],summary['camera']['fg']
    print('DONE181',n,arm,'wholePSNR',x['psnr'],'fgPSNR',y['psnr'],'wholeH1',x['hit1'],
          'wholeH5',x['hit5'],'wholeL20',x['L20'],'peak',t.cuda.max_memory_allocated(),
          'receipt',sha(out/'complete.json'),flush=True)
    lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpu',type=int,choices=range(4))
    p.add_argument('scan',type=int,choices=(24,37,40,106))
    p.add_argument('--arms',nargs='+',choices=tuple(ARMS),default=list(ARMS))
    a=p.parse_args()
    b=setup(a)
    n=a.scan
    base,cam=load(b,n,'3')
    bank,held=b.D.held(b.j,b.H,n,cam)
    metric=b.M.LPIPS()
    with b.t.no_grad():
        for arm in a.arms:
            q,c=load(b,n,arm) if arm!='3' else (base,cam)
            need(c==cam,'camera archive')
            replay(b,n,arm,q,base if arm!='3' else None,bank,held,metric)
            gc.collect()
            b.t.cuda.empty_cache()


if __name__=='__main__':
    main()
