"""Only enter the 25-view scorer after validating all three registered selections."""
import argparse,gc
from types import SimpleNamespace
import torch
from . import r44_marginrun as run
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=run.rec.DEV,required=True)
    p.add_argument('--name',default='compare2');p.add_argument('--pin',required=True)
    p.add_argument('--out',default='reach2')
    a=p.parse_args();books=run.validate(a.name,a.pin)
    from . import r44_ceiling as score
    score.cv2.setNumThreads(1);run.R.setup();score.renderer.check_id()
    for n in a.scan:
        for tag in run.ARMS:
            print('PROBE44',n,tag,flush=True)
            score.run(n,books[tag],SimpleNamespace(tag=tag,pin=a.pin,out=a.out+tag))
            gc.collect();torch.cuda.empty_cache()
