"""R42D, fixed math modes. Everything else is the original M timing worker.

A resident run starts with the previous mesh import in sys.modules. Always set
the policy again at the stage boundary. Never read quality predictions here.
Numerical comparisons run in a separate CPU-only program after each trial.
"""
import time
_START=time.monotonic()
import os,sys,hashlib,argparse,runpy
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from . import r42_clock as C
from .r32_sources import io,DEV,SOURCES
SCRIPT=Path(__file__).resolve()
ORIGINAL=Path(C.__file__).resolve()
POLICY=dict(sfm=True,align=True,grid=False)
def state():
    return dict(matmul=bool(torch.backends.cuda.matmul.allow_tf32),
        precision=torch.get_float32_matmul_precision(),conv=bool(torch.backends.cudnn.allow_tf32),
        threads=torch.get_num_threads(),deterministic=torch.are_deterministic_algorithms_enabled(),
        anomaly=torch.is_anomaly_enabled(),dtype=str(torch.get_default_dtype()))
def choose(active):
    torch.backends.cuda.matmul.allow_tf32=active
    torch.backends.cudnn.allow_tf32=active
    assert state()['matmul']==active
def check(active):
    s=state()
    assert s['matmul']==active and s['threads']==2 and s['dtype']=='torch.float32',s
    assert not s['anomaly'] and s['conv']==active and s['precision']==('high' if active else 'highest')
    return s
def digest(A):return hashlib.sha256(np.ascontiguousarray(A).tobytes()).hexdigest()
def controlled(a):
    assert a.arm in ('M0','M1') and a.scan in DEV
    assert os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1'
    assert os.environ.get('NVIDIA_TF32_OVERRIDE') is None
    assert a.variant=='quality' or a.front
    if a.front:assert a.warm<=1
    plan=dict(POLICY)
    if a.variant=='alignOff':plan['align']=False
    if a.variant=='sfmOff':plan['sfm']=False
    base=C.mtime;sfm0=C.sfm;align0=C.align;mesh0=C.mesh_common;mark0=C.mark
    def trial(a,m,d,b,start,events):
        assert not any(b.iterdir())
        logs={};depth=[];anchors=[];images=[];tensors=[]
        def sfm(src,v,m,d):
            logs['incoming']=state();choose(plan['sfm'])
            logs['sfm']=check(plan['sfm'])
            # Cold MASt3R imports enable TF32. Reset after the imports too
            # when exercising the explicit negative control.
            original=runpy.run_path
            def script(path,*args,**kw):
                current=Path(path).resolve(strict=True)
                if current==(C.REPO/'scripts/run_sfm.py').resolve(strict=True):
                    assert 'sfm_wrapper' not in logs and 'sfm_call' not in logs
                    logs['sfm_wrapper']=check(plan['sfm'])
                    return original(path,*args,**kw)
                assert current==(C.REPO/'mast3r/run_mast3r.py').resolve(strict=True),str(current)
                assert 'sfm_wrapper' in logs and 'sfm_call' not in logs
                choose(plan['sfm']);logs['sfm_call']=check(plan['sfm'])
                return original(path,*args,**kw)
            with patch.object(runpy,'run_path',script):sfm0(src,v,m,d)
            assert 'sfm_wrapper' in logs and 'sfm_call' in logs
            logs['sfm_end']=check(plan['sfm'])
        def align(a,v,m,d,start,events):
            choose(plan['align']);logs['align']=check(plan['align'])
            original=runpy.run_path
            def script(path,*args,**kw):
                assert str(path).endswith('scripts/align_charts.py')
                from matcha.pointmap import depthanythingv2 as mod
                fit=mod.fit_depth_to_point_cloud
                choose(plan['align']);logs['align_call']=check(plan['align'])
                def observed(**opts):
                    view=SOURCES[len(depth)]
                    i=int(opts['camera_idx']);cams=opts['training_cameras']
                    assert int(cams.gs_cameras[i].image_name.split('.')[0])==view
                    logs['fit'+str(view)]=check(plan['align'])
                    z=fit(**opts)
                    depth.append((opts['disp'].detach().clone(),z.detach().clone()))
                    anchors.append(opts['pts'].detach().clone())
                    return z
                transform=mod.DepthAnythingV2.image2tensor
                predict=mod.apply_depthanything
                def tensor_call(self,*xs,**ys):
                    x,hw=transform(self,*xs,**ys)
                    # Keep references only until the wall time stamps are complete.
                    tensors.append(x.detach())
                    return x,hw
                def capture(m,x):
                    images.append(x.detach())
                    return predict(m,x)
                with patch.object(mod,'fit_depth_to_point_cloud',observed),patch.object(mod.DepthAnythingV2,'image2tensor',tensor_call),patch.object(mod,'apply_depthanything',capture):
                    return original(path,*args,**kw)
            with patch.object(runpy,'run_path',script):align0(a,v,m,d,start,events)
            assert len(depth)==len(anchors)==len(images)==len(tensors)==3
            logs['align_end']=check(plan['align'])
        def mark(start,events,d,stage,**extra):
            if stage in ('depth_weights','priors','charts'):
                logs[stage]=check(plan['align'])
            mark0(start,events,d,stage,**extra)
        def grid(*args,**kw):
            # Import only here just as in C.mesh_common. Use true sensor
            # calibration and the same mesher in all cold and resident cases.
            from . import r42_serve
            choose(plan['grid']);logs['grid']=check(plan['grid'])
            result=mesh0(*args,**kw);logs['grid_end']=check(plan['grid'])
            return result
        with patch.object(C,'sfm',sfm),patch.object(C,'align',align),patch.object(C,'mesh_common',grid),patch.object(C,'mark',mark):
            result=base(a,m,d,b,start,events)
        # Hash-only audit after the final official export time stamp.
        arrays={k:torch.stack([r[i] for r in depth]).cpu().numpy() for i,k in enumerate(('disp','z'))}
        points=[digest(x.cpu().numpy()) for x in anchors]
        frozen=dict(phase=plan,state=logs,variant=a.variant,base=io.sha(ORIGINAL),
            image=[digest(x.cpu().numpy()) for x in images],
            tensor=[digest(x.cpu().numpy()) for x in tensors],
            anchor=points,inputs={k:digest(x) for k,x in arrays.items()},
            sfm=io.sha(d/'sfm-artifacts.json'),charts=io.sha(d/'chart-artifacts.json'))
        if a.front or a.arm=='M1':
            io.npz_atomic(d/'diagnostic.npz',**arrays)
            frozen['diagnostic']=io.sha(d/'diagnostic.npz')
        result['phase_audit']=frozen
        print('PHASE42',a.scan,a.arm,plan,logs['incoming']['matmul'],
            frozen['inputs']['disp'][:12],frozen['inputs']['z'][:12],flush=True)
        return result
    with patch.object(C,'mtime',trial),patch.object(C,'SCRIPT',SCRIPT):C.run(a)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['M0','M1']);p.add_argument('scan',type=int,choices=DEV)
    p.add_argument('tag');p.add_argument('--warm',type=int,choices=[0,1,3],default=0)
    p.add_argument('--start',type=float,default=_START);p.add_argument('--front',action='store_true')
    p.add_argument('--variant',choices=['quality','alignOff','sfmOff'],default='quality')
    a=p.parse_args();controlled(a)
if __name__=='__main__':main()
