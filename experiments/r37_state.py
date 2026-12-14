"""R37: immutable per-scene ledgers, three-view visibility pool and stage locks."""
from .r36_state import *
from .r33_order import incidence,Device,KERNEL
from .r36_parallax import origin36,proxy36,curve36
import argparse

def room37(n,tag):
    assert n in SPLIT and tag.startswith('37') and tag.replace('_','').isalnum()
    d=folder('R37')/tag/f'scan{n}'
    assert scoped(d)==d
    return d

def out37(n,tag):
    d=room37(n,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d

def receipt37(n,tag):
    if not tag.startswith('37'):return receipt36(n,tag)
    d=room37(n,tag);p=scoped(d/'sealed.json');q=io.read(p)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(p)

def sealed37(n,tag,name):
    d,q,_=receipt37(n,tag)
    return io.verified(scoped(d/name),q['files'][name])

def get37(n,tag,name):
    with np.load(sealed37(n,tag,name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f}

def freeze37(tags,ns):
    return {s:{str(n):receipt37(n,s)[2] for n in ns} for s in tags}

def saved37(n,tag,lock,arms):
    for s,z in lock.items():assert receipt37(n,s)[2]==z[str(n)]
    if not (room37(n,tag)/'sealed.json').exists():return False
    d,q,_=receipt37(n,tag)
    assert q['lock']==lock and q['arms']==arms
    for f,h in q['files'].items():io.verified(scoped(d/f),h)
    return True

def finish37(n,tag,d,files,code,start,**meta):
    assert d==room37(n,tag) and not (d/'sealed.json').exists()
    for glob in ['*.csv','ptx/*.ptx']:
        for p in d.glob(glob):files[str(p.relative_to(d))]=io.sha(scoped(p))
    q=dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),support=io.sha(Path(__file__)),
           seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**meta)
    io.put(d/'sealed.json',q)
    print('DONE',n,tag,len(files),round(q['seconds'],1),round(q['peak']/2**30,2),flush=True)


def pool37(ns):return '36F4' if ns==DEV else '36F4T'
def candidates37(n,ns):
    d,q,h=receipt36(n,pool37(ns))
    assert q['trunk']==trunk36(ns) and q['type']=='extension' and not q['violations']
    assert q['stats']['picked']==q['stats']['behind']
    assert q['variant']=='all' and q['basis']=='Risk4'
    assert q['lock']==freeze36(list(q['lock']),ns)
    b=readbank36(d,q['files']['bank.npz'],q['mode'])
    assert identity36(b)==q['id_hash']
    w,M,_=base36(n,ns)
    return w,M,b['layers']['N'],b['anno']
def args37(settings=[]):
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    for x in settings:p.add_argument('--'+x,required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns)
    return a,ns
