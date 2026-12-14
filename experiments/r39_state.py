"""R39. No experimental training receipts are needed to construct the Gaussian field."""
from .r32_sources import *
from .r32_motion import T,precise,arr
from .r22_surfel import render,calibration,digest,form,fuse
from .r32_paired import depth32
from .r7_sweep import scoped
import csv,math


def room39(n,tag):
    assert n in SPLIT and tag.startswith('39') and tag.replace('_','').isalnum()
    d=folder('R39')/tag/f'scan{n}'
    assert scoped(d)==d
    return d

def out39(n,tag):
    d=room39(n,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d

def receipt39(n,tag):
    assert tag.startswith('39')
    d=room39(n,tag);p=scoped(d/'sealed.json');q=io.read(p)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(p)

def sealed39(n,tag,name):
    d,q,_=receipt39(n,tag)
    return io.verified(scoped(d/name),q['files'][name])

def get39(n,tag,name):
    with np.load(sealed39(n,tag,name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f}

def freeze39(tags,ns):
    return {s:{str(n):receipt39(n,s)[2] for n in ns} for s in tags}

def saved39(n,tag,lock,arms):
    for s,z in lock.items():assert receipt39(n,s)[2]==z[str(n)]
    if not (room39(n,tag)/'sealed.json').exists():return False
    d,q,_=receipt39(n,tag)
    assert q['lock']==lock and q['arms']==arms
    for f,h in q['files'].items():io.verified(scoped(d/f),h)
    return True

def finish39(n,tag,d,files,code,start,**meta):
    assert d==room39(n,tag) and not (d/'sealed.json').exists()
    for glob in ['*.csv','ptx/*.ptx']:
        for p in d.glob(glob):files[str(p.relative_to(d))]=io.sha(scoped(p))
    q=dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),support=io.sha(Path(__file__)),
           seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**meta)
    io.put(d/'sealed.json',q)
    print('DONE',n,tag,len(files),round(q['seconds'],1),round(q['peak']/2**30,2),flush=True)


def args39(settings=[]):
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    for x in settings:p.add_argument('--'+x,required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns)
    return a,ns
