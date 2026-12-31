"""One new Python process per view count. One excluded warm-up, four complete independent scenes."""
import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch
import joint39 as J

def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('views',type=int,choices=(3,5))
    a=arg.parse_args()
    a.strategy='nearest'
    a.device_gib=16.
    a.host_gib=40.
    start=time.monotonic()
    C=J.engine()
    R=C.R
    cu=C.torch.cuda
    base=J.safe(C.J/'out/R186-resident'/('n%d'%a.views)/('session-%d'%time.time_ns()),C.J)
    base.mkdir(exist_ok=False,parents=True)
    print('RESIDENT_SESSION',base,flush=True)
    held=C.k.setup()
    net=C.k.getnet()
    cu.synchronize()
    series=[]
    R.put(base/'start.json',dict(init_s=time.monotonic()-start,held_bytes=cu.memory_allocated(),
        runner=R.sha(Path(__file__).absolute()),engine=R.sha(J.HERE),order=[40,24,37,40,106],
        gpu=cu.get_device_name(),warmup=1))
    with patch.object(C.k,'setup',return_value=held),patch.object(C.k,'getnet',return_value=net):
        for idx,n in enumerate((40,24,37,40,106)):
            a.scan=n
            gc.collect()
            C.k.reset39()
            C.k.precise()
            cu.synchronize()
            cu.reset_peak_memory_stats()
            t=time.monotonic()
            d=J.safe(base/('%d-scan%d'%(idx,n)),base)
            d.mkdir()
            with (d/'events.jsonl').open('x') as log:
                def event(name,detail=None):
                    cu.synchronize()
                    print(json.dumps(dict(stage=name,elapsed=time.monotonic()-t,allocated=cu.memory_allocated(),
                                    detail=detail),allow_nan=False),file=log,flush=True)
                event('setup')
                result=J.run(C,d,a,event)
                event('finish')
            files={f.relative_to(d).as_posix():R.sha(f) for f in sorted(d.rglob('*')) if f.is_file()}
            cu.synchronize()
            result.update(files=files,seconds=time.monotonic()-t,resident=True,warmup=(idx==0),
                          peaks=dict(allocated=cu.max_memory_allocated(),reserved=cu.max_memory_reserved()),
                          release=C.release181,engine=C.A.PIN)
            R.put(d/'complete.json',result)
            sec=time.monotonic()-t
            oldlog=(C.J/'r186'/('pa%d-%d.log'%(n,a.views))).read_text()
            match=re.search(r'DONE181 (/\S+) ([a-f0-9]{64}) ',oldlog)
            prev=R.read(J.safe(Path(match[1])/'complete.json',C.J),match[2])
            J.need(prev['config']==result['config'],'different settings')
            check={key:files[key]==prev['files'][key] for key in files
                   if key in ('Pile/surface.ply','Pile/surface_all.ply','Pile/median.npz','targets.npz')}
            row=dict(run=idx,scan=n,views=a.views,seconds=sec,compare=check,prior=match[2],
                     sha=R.sha(d/'complete.json'),folder=str(d),allocated=result['peaks']['allocated'])
            R.put(d/'timing.json',row)
            print('WARM186',idx,n,a.views,sec,check,row['allocated'],flush=True)
            if idx:series.append(row)
            del result
    avg=sum(x['seconds'] for x in series)/len(series)
    R.put(base/'summary.json',dict(runs=series,mean=avg))
    print('RESIDENT186',a.views,avg,base,flush=True)
if __name__=='__main__':
    main()

