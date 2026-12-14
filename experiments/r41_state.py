"""R41. Stage-local certificates and locked predecessor states."""
from .r32_sources import *
from .r39_state import receipt39, sealed39, get39
from .r32_motion import T,precise,arr
from .r22_surfel import render,calibration,digest,form,fuse
from .r32_paired import depth32
from .r7_sweep import scoped
import csv,math


def room41(n,tag):
    assert n in SPLIT and tag.startswith('41') and tag.replace('_','').isalnum()
    d=folder('R41')/tag/f'scan{n}'
    assert scoped(d)==d
    return d

def out41(n,tag):
    d=room41(n,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d

def receipt41(n,tag):
    if tag.startswith('39'):return receipt39(n,tag)
    assert tag.startswith('41')
    d=room41(n,tag);p=scoped(d/'sealed.json');q=io.read(p)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(p)

def sealed41(n,tag,name):
    d,q,_=receipt41(n,tag)
    return io.verified(scoped(d/name),q['files'][name])

def get41(n,tag,name):
    with np.load(sealed41(n,tag,name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f}

def freeze41(tags,ns):
    return {s:{str(n):receipt41(n,s)[2] for n in ns} for s in tags}

def saved41(n,tag,lock,arms):
    for s,z in lock.items():assert receipt41(n,s)[2]==z[str(n)]
    if not (room41(n,tag)/'sealed.json').exists():return False
    d,q,_=receipt41(n,tag)
    assert q['lock']==lock and q['arms']==arms
    for f,h in q['files'].items():io.verified(scoped(d/f),h)
    return True

def finish41(n,tag,d,files,code,start,**meta):
    assert d==room41(n,tag) and not (d/'sealed.json').exists()
    for glob in ['*.csv','ptx/*.ptx']:
        for p in d.glob(glob):files[str(p.relative_to(d))]=io.sha(scoped(p))
    q=dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),support=io.sha(Path(__file__)),
           seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**meta)
    io.put(d/'sealed.json',q)
    print('DONE',n,tag,len(files),round(q['seconds'],1),round(q['peak']/2**30,2),flush=True)


def args41(settings=[]):
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    for x in settings:p.add_argument('--'+x,required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns)
    return a,ns

def suffix41(n):
    assert n in SPLIT
    return '' if n in DEV else 'T'
def root39(n,key):
    return '39'+key+suffix41(n)
def branch41(k):
    assert k in ('K','L','N')
    return 'Cross' if k=='N' else 'Atlas'
def trip41(n,arms):
    return [root39(n,k) for k in arms]+[root39(n,k+'E') for k in arms]
