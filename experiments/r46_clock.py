"""Six seen scenes. R42D cold and resident stages, clean per-trial output, no prediction reuse."""
import time
_T=time.monotonic()
import os,sys,subprocess,contextlib,argparse,torch,numpy as np,gc,hashlib
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack,contextmanager
from . import r42_clock as C,r46_phase as P,r42_camera as cal,r42_serve as serve,r42_prior as prior
from . import r39_field as F
from .r42_clock import k,native,io
SIX=(55,63,65,69,83,97)
HERE=Path(__file__).resolve()
LAB=Path(os.environ['W46'])/'results/46D-clock'
assert LAB.resolve()==LAB and C.ROOT in LAB.parents and LAB.parent.parent==HERE.parents[3]
@contextmanager
def work(wd):
    old=Path.cwd()
    assert LAB in wd.resolve(strict=True).parents and wd==wd.resolve()
    try:os.chdir(wd);yield
    finally:os.chdir(old)
@torch.no_grad()
def mesh_common(n,arm,model_dir,model_path,b):
    from . import r42_serve as serve
    from gaussian_renderer import GaussianModel
    cloud=GaussianModel(3);cloud.load_ply(str(model_path))
    assert cloud.active_sh_degree==3 and len(cloud.get_xyz)==C.count(model_path)
    g=(cloud.get_xyz,cloud.get_rotation,cloud.get_scaling,cloud.get_xyz*0.+.5,cloud.get_opacity)
    # Intrinsics and poses only. No previous prediction or field is read.
    K=[];E=[]
    for i in range(3):
        with np.load(C.folder('R41')/f'handoff/exports/scan{n}/K/camera{i}.npz') as f:
            assert set(f.files)=={'K','w2c','hw'} and list(f['hw'])==[504,672]
            K.append(f['K']);E.append(f['w2c'])
    w=dict(K=np.stack(K),E=np.stack(E))
    cameras=[serve.calibration(k0,e,504,672) for k0,e in zip(K,E)]
    z,stats=serve.resample(n,arm,g,cameras,'depth')
    item=serve.r7_mesh.write_mesh(b/'common.ply',serve.grid(w,z))
    assert item['vertices']>0
    return item,stats


def record_processes():
    # Capture all child PIDs without inspecting the host process table.
    real=subprocess.Popen
    class Proc(real):
        def __init__(self,*a,**kw):
            requested=a[0] if a else kw.get('args')
            self.external=bool(isinstance(requested,list) and len(requested)>=6 and requested[2:4]==['-u','-c'] and 'torch.cuda.max_memory_allocated' in requested[4])
            self.written=False
            t=time.monotonic()
            super().__init__(*a,**kw)
            self.launch=t
            with open(LOG/'child-pids.txt','a') as f:f.write(str(self.pid)+' '+str(time.monotonic())+'\n')
        def wait(self,*a,**kw):
            result=super().wait(*a,**kw)
            if self.external and not self.written:
                with open(LOG/'gpu-intervals.txt','a') as f:f.write(f'{self.pid} {self.launch} {time.monotonic()} {result}\n')
                self.written=True
            return result
    return patch.object(subprocess,'Popen',Proc)
def measured_k(a,m,d,b,start,ev):
    from . import r46_timecast as ext
    base=C.ktime_original
    peaks=[];cache={}
    def note(label):
        peaks.append(torch.cuda.max_memory_allocated())
        C.mark(start,ev,d,label)
    def hook(mod,name,label=None,cache_input=False):
        orig=getattr(mod,name)
        def f(*args,**kwargs):
            ans=orig(*args,**kwargs)
            if cache_input:cache['rgb']=ans[0]['rgb']
            if label:note(label)
            return ans
        return patch.object(mod,name,f)
    p=k if a.arm=='K' else native
    with ExitStack() as stack:
        stack.enter_context(hook(p,'estimate',None,True))
        stack.enter_context(hook(k,'read_inputs','load_matched') if a.arm=='K' else hook(cal,'input42','load_native'))
        for obj,name,label in [(k,'measure39','measure'),(k,'refine39','remeasure'),(F,'mix_mats','graph'),
            (F,'fit_w','extinction'),(F,'prepare_light','appearance_input'),(F,'radiance','colour'),(F,'verify_export','field_verify')]:
            stack.enter_context(hook(obj,name,label))
        value=base(a,m,d,b,start,ev)
    target=b/f'scan{a.scan}/K' if a.arm=='K' else b/f'Native/scan{a.scan}/K'
    fld=target/'field.npz'
    value.update(model_bytes=fld.stat().st_size,mesh_bytes=(target/'surface.ply').stat().st_size)
    assert len(cache)==1
    mode='Krebuild' if a.arm=='K' else 'Native'
    value['base_complete']=io.sha(target/'complete.json')
    value['extension']=ext.run(a.scan,mode,target,cache['rgb'],note)
    v=value['extension']
    value.update(extended_bytes=v['bytes']+value['model_bytes'],peak_b=max(peaks+[value['peak_b']]),
        extension_field_s=ev['extension_check']['elapsed'],extension_s=ev['extension_cloud']['elapsed'])
    return value
def measured_m(a,m,d,b,start,ev):
    sizes={}
    original=C.child
    def child(stage,v,out,model,folder):
        peak,art=original(stage,v,out,model,folder)
        p=next(iter(art))
        sizes['model_bytes' if stage=='refine' else 'native_mesh_bytes']=(out/p).stat().st_size
        return peak,art
    with patch.object(C,'child',child):
        result=C.mtime_original(a,m,d,b,start,ev)
    if not a.front:
        result.update(sizes,mesh_bytes=(b/'common.ply').stat().st_size)
    return result
def driver_identity():
    # Post-measurement challenge: map this local PID to the driver's namespace on the assigned device.
    dev=os.environ['CUDA_VISIBLE_DEVICES']
    def report():
        value=subprocess.check_output(['nvidia-smi','-i',dev,'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
        return {int(line.split(',')[0]):int(line.split(',')[1]) for line in value.splitlines() if line}
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    a=report()
    block=torch.empty(259*1048576,device='cuda',dtype=torch.uint8).fill_(1);torch.cuda.synchronize()
    b=report();del block;torch.cuda.empty_cache();torch.cuda.synchronize();c=report()
    assert set(a)==set(b)==set(c) and len(a)==1,(a,b,c)
    index=next(iter(a))
    assert 252<=b[index]-a[index]<=268 and abs(a[index]-c[index])<=2,(a,b,c)
    (LOG/'driver-check.txt').write_text(' '.join(map(str,[os.getpid(),index,a[index],b[index],c[index]]))+'\n')
def execute(a):
    global LOG
    LOG=LAB/a.tag
    assert a.tag.replace('-','').isalnum() and LOG.resolve()==LOG and LOG.is_dir()
    assert not any(LOG.glob('warm*')) and not (LOG/'cold').exists()
    assert os.environ['CUDA_VISIBLE_DEVICES']==('0' if a.scan in (55,65,83) else '1')
    (LOG/'worker-pid.txt').write_text(str(os.getpid()))
    with ExitStack() as stack:
        stack.enter_context(record_processes())
        for mod in (C,P,cal,native,serve,prior):
            stack.enter_context(patch.object(mod,'DEV',SIX))
        C.ktime_original=C.ktime;C.mtime_original=C.mtime
        for m,n,v in [(C,'LAB',LAB),(C,'SCRIPT',HERE),(P,'SCRIPT',HERE),(C,'working',work),
            (C,'mesh_common',mesh_common),(C,'ktime',measured_k),(C,'mtime',measured_m)]:
            stack.enter_context(patch.object(m,n,v))
        if a.arm in ('M0','M1'):P.controlled(a)
        else:
            assert not a.front
            C.run(a)
    driver_identity()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['K','Native','M0','M1']);p.add_argument('scan',type=int,choices=SIX)
    p.add_argument('tag');p.add_argument('--warm',type=int,choices=[0,1,3],default=0)
    p.add_argument('--start',type=float,default=_T);p.add_argument('--front',action='store_true')
    p.add_argument('--variant',default='quality',choices=['quality']);execute(p.parse_args())
