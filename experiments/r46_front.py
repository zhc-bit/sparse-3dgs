"""Seen DTU mechanisms experiment. Fresh paired front end, no evaluation image imports."""
import os,argparse,time
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np,torch
from . import r41_triplet as k,r32_sources as src,r43_record as rec,r41_basis as basis

SIX=(55,63,65,69,83,97)
PIN='092cd7ccee54d68fa8f878f88f18205eae13bef80b1d0a9f3b33fa9fc8155cf8'
MOVES=('Atlas','Fixed','Magnitude','ShiftSign')
def meta(*scripts):
    here=Path(__file__).resolve()
    h=rec.checked(here.parents[1]/'source-commit.txt').read_text().strip()
    assert len(h)==40 and here.parents[1]==rec.base(46)/'src'/h[:9] and __debug__
    return dict(commit=h,code={Path(p).name:rec.sha(Path(p).resolve()) for p in [__file__,k.__file__,basis.__file__,rec.__file__,*scripts]})
def path(n,tag,group):
    assert n in SIX and tag.isalnum() and group.replace('-','').isalnum()
    return rec.checked(rec.base(46)/'results'/group/f'scan{n}'/tag)
def read(n):
    assert n in SIX
    e=rec.base(42)/'results/42E'
    h=rec.read(e/'transfer-inputs.json',PIN)['scenes'][str(n)]
    chk=rec.read(e/f'42B/calibration/scan{n}/check.json',h)
    name,t,s=k.read_inputs(src.folder('R41')/f'handoff/inputs/scan{n}.json')
    assert s['manifest']==chk['triplet'] and s['rgb']==chk['sources'][1:] and s['aperture']=='matched'
    return name,t,s
def run(n,model,api,net,tag):
    k.reset39();k.precise();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    name,trip,signals=read(n)
    d=path(n,tag,'46B-front')
    req=dict(scan=n,name=name,signals=signals,pin=PIN,seed=601,mode='K',**meta())
    rec.put(d/'request.json',req)
    if (d/'verified.json').exists():
        rec.verify(d,req)
        with np.load(d/'front.npz',allow_pickle=False) as f:w=dict(f)
    else:
        w,stats,peak=k.estimate(trip,api,model,net,'K',d)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-t
        k.io.npz_atomic(d/'front.npz',**w);k.io.put(d/'summary.json',stats)
        rec.seal(d,req,[d/q for q in ('request.json','sensors.csv','matches.csv','front.npz','summary.json')],
            inputs={a:k.rawsha(w[a]) for a in w},seconds=elapsed,peak=int(max(peak,torch.cuda.max_memory_allocated())))
        rec.verify(d,req)
    print('FRONT46',n,trip[2][0].shape,rec.sha(d/'verified.json'),list(w),flush=True)
    a=path(n,tag,'46B-motion')
    request=dict(front=rec.sha(d/'verified.json'),steps=180,arms=list(MOVES),seed=601,**meta())
    rec.put(a/'request.json',request)
    if (a/'verified.json').exists():rec.verify(a,request);return
    orig=basis.transformed
    def transform(m,key,z,c):
        if key=='Fixed':return torch.zeros_like(m)
        if key=='Atlas':return m
        return orig(m,key,z,c)
    files={};k.reset39()
    with patch.object(basis,'transformed',transform):
        states=basis.movement(n,w,w,a,files,request,MOVES,steps=180)
    np.testing.assert_array_equal(states['Fixed']['z'],w['center'])
    rec.seal(a,request,[a/x for x in [*files,'request.json','motion.csv']],
        initial={key:{q:k.rawsha(b) for q,b in s.items()} for key,s in states.items()})
    rec.verify(a,request)
    print('MOTION46',n,rec.sha(a/'verified.json'),round(time.monotonic()-t,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SIX,required=True)
    p.add_argument('--tag',required=True);a=p.parse_args()
    assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1);k.precise()
    model,api,_=k.setup();net=k.getnet()
    for n in a.scan:run(n,model,api,net,a.tag)
