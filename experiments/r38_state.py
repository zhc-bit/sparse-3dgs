"""Frozen stage interface for R38. Older fields are read only."""
from .r37_state import *
from .r37_commit import restore37,live37
from .r33_light import direction,basis_color,prepare_light,light,radiance,set_rgb,adjoint,cameras


def room38(n,tag):
    assert n in SPLIT and tag.startswith('38') and tag.replace('_','').isalnum()
    d=folder('R38')/tag/f'scan{n}'
    assert scoped(d)==d
    return d

def out38(n,tag):
    d=room38(n,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d

def receipt38(n,tag):
    if not tag.startswith('38'):return receipt37(n,tag)
    d=room38(n,tag);p=scoped(d/'sealed.json');q=io.read(p)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(p)

def sealed38(n,tag,name):
    d,q,_=receipt38(n,tag)
    return io.verified(scoped(d/name),q['files'][name])

def get38(n,tag,name):
    with np.load(sealed38(n,tag,name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f}

def freeze38(tags,ns):
    return {s:{str(n):receipt38(n,s)[2] for n in ns} for s in tags}

def saved38(n,tag,lock,arms):
    for s,z in lock.items():assert receipt38(n,s)[2]==z[str(n)]
    if not (room38(n,tag)/'sealed.json').exists():return False
    d,q,_=receipt38(n,tag)
    assert q['lock']==lock and q['arms']==arms
    for f,h in q['files'].items():io.verified(scoped(d/f),h)
    return True

def finish38(n,tag,d,files,code,start,**meta):
    assert d==room38(n,tag) and not (d/'sealed.json').exists()
    for glob in ['*.csv','ptx/*.ptx']:
        for p in d.glob(glob):files[str(p.relative_to(d))]=io.sha(scoped(p))
    q=dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),support=io.sha(Path(__file__)),
           seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**meta)
    io.put(d/'sealed.json',q)
    print('DONE',n,tag,len(files),round(q['seconds'],1),round(q['peak']/2**30,2),flush=True)



def views38(n,w):
    K,im,hs=past.photos(n,w)
    full=[(calibration(k,e,1164,1552),i) for k,e,i in zip(cpu35(K),w['E'],im)]
    return dict(full=full,std=cameras(w)),hs
def held38(ns):return '37HB' if ns==DEV else '37HBT'
def ps38(rgb,y):
    return -10.*torch.log10((rgb.clamp(0.,1.)-y).square().double().mean().clamp_min(1.e-16))
