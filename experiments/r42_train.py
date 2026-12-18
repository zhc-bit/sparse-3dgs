"""Run the pinned MAtCha trainer on a matched pair. Source and chart checkpoints are read-only.
Only checkpoint *write frequency* differs from the historical adapter. Training is unaltered.
"""
from pathlib import Path
import os,time,subprocess,sys,json,threading,shlex,traceback
from argparse import ArgumentParser,Namespace
from unittest.mock import patch
from .r32_sources import io,DEV,folder,scoped
from . import matcha_stage as main
from .r42_prior import make_scene

def fit(n,arm,stages):
    repo=folder('R2')/'src/MAtCha-official'
    v,identity=make_scene(n,arm,folder('C'),repo)
    pair=[]
    for k in ('M0','M1'):
        f=v.parent/k
        rec=io.read(f/'alignment.json')
        assert rec['identity']['sfm']==identity['sfm']
        for name,h in rec['files'].items():io.verified(f/name,h)
        pair.append(rec)
    assert pair[0]['files']['rng.json']==pair[1]['files']['rng.json']
    for x,y in zip(pair[0]['prior'],pair[1]['prior']):
        for key in ['view','image_hash','tensor','anchor_hash']:assert x[key]==y[key]
    assert len(pair[1]['prior'])==len(pair[0]['prior'])==3
    assert io.read(v/'alignment.json')['identity']==identity
    env=os.environ
    env.update(GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',PYTHONHASHSEED='601',
        PYTHONPATH=os.pathsep.join([str(Path.cwd()),str(repo),str(repo/'2d-gaussian-splatting')]),
        PATH=str(Path(sys.executable).parent)+os.pathsep+env['PATH'])
    dest=scoped(v.parent/'models'/arm)
    inputs=dict(chart=io.sha(v/'charts_data.npz'),source=io.sha(v/'alignment.json'),pair=[q['identity'] for q in pair],
                cfg=io.sha(repo/'configs/free_gaussians_refinement/default.yaml'),adapter=io.sha(Path(__file__)),
                gpu=env['CUDA_VISIBLE_DEVICES'],checkpoints=[3500,6000],steps=7000,seed='upstream safe_state')
    for stage in stages:
        out=dest if stage=='refine' else scoped(v.parent/'final_meshes'/arm)
        out.mkdir(parents=True,exist_ok=True)
        seal=out/'r42-done.json'
        if seal.exists():
            old=io.read(seal)
            assert old['inputs']==inputs and old['artifacts']==main.artifact_paths(stage,out)
            print('REUSE',n,arm,stage,flush=True);continue
        request=out/'r42-request.json'
        if request.exists():assert io.read(request)==inputs
        else:io.put(request,inputs)
        real=subprocess.run;cost=out/'gpu.csv'
        def monitor(stop):
            gpu=env['CUDA_VISIBLE_DEVICES']
            with cost.open('a') as f:
                while not stop.is_set():
                    z=real(['nvidia-smi','-i',gpu,'--query-gpu=timestamp,memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                    print(z.stdout.strip(),file=f,flush=True)
                    stop.wait(2)
        def logged(args,*a,**kw):
            if isinstance(args,list) and len(args)>1 and str(args[1]).endswith('train_with_charts.py'):
                pos=args.index('--checkpoint_iterations')
                assert list(map(int,args[pos+1:]))==list(range(1000,7000,1000))
                args=args[:pos+1]+['3500','6000']
                assert args[args.index('--iterations')+1]=='7000' and '--use_mip_filter' in args and '--dense_data_path' not in args
                io.put(out/'executed.json',dict(argv=args,training=io.sha(repo/'2d-gaussian-splatting/train_with_charts.py')))
                print('REAL_COMMAND',shlex.join(args),flush=True)
            return real(args,*a,**kw)
        cmd=Namespace(root=folder('C').parents[3],repo=repo,scene=v,out=out,
                      model=None if stage=='refine' else dest,stage=stage,initial_count=None,resume_from=None)
        # C = VRLab/sparse-round42/job-*/results/42C
        assert str(cmd.root)=='/UNICOMFS/sysu_xdliang_5/VRLab'
        print('BEGIN42',n,arm,stage,time.time(),flush=True)
        stop=threading.Event();worker=threading.Thread(target=monitor,args=(stop,),daemon=True)
        worker.start();t=time.monotonic()
        try:
            with patch.object(subprocess,'run',side_effect=logged):main.run(cmd)
        finally:
            stop.set();worker.join(timeout=15)
        seconds=time.monotonic()-t
        meta=io.read(out/f'round2-{stage}.json')
        assert meta['artifacts']==main.artifact_paths(stage,out)
        if stage=='refine':
            assert meta['fingerprint']['charts']==inputs['chart']
            assert 'sh_degree=3' in (dest/'cfg_args').read_text()
            assert 'white_background=False' in (dest/'cfg_args').read_text()
            for i in (3500,6000):assert (dest/f'chkpnt{i}.pth').stat().st_size>0
        with (out/next(iter(meta['artifacts']))).open('rb') as f:
            count=int(next(z for z in f if z.startswith(b'element vertex ')).split()[-1])
        assert count>0
        peaks=[int(z.split(',')[1]) for z in cost.read_text().splitlines() if len(z.split(','))==4 and z.split(',')[1].strip().isdigit()]
        io.put(seal,dict(inputs=inputs,artifacts=meta['artifacts'],scan=n,arm=arm,stage=stage,wall_s=seconds,
            vertices=count,device_peak_2s_MiB=max(peaks) if peaks else None,trace=io.sha(cost)))
        print('DONE42',n,arm,stage,count,seconds,flush=True)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('scan',type=int,choices=DEV);p.add_argument('arm',choices=['M0','M1'])
    p.add_argument('stages',nargs='+',choices=['mesh','refine'])
    a=p.parse_args();fit(a.scan,a.arm,a.stages)
