"""R35. Keep R34 parents read only. Hash each new stage, its inputs, and frozen outputs."""
from .r34_risk import *
from . import r34_photo as past
from .r34_atlas import restore,unpack
from .r7_sweep import scoped

def room35(n,tag):
    assert n in SPLIT and tag.startswith('35') and tag.replace('_','').isalnum()
    d=folder('R35')/tag/f'scan{n}'
    assert scoped(d)==d
    return d

def out35(n,tag):
    d=room35(n,tag)
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d

def receipt35(n,tag):
    if not tag.startswith('35'):return past.receipt(n,tag)
    d=room35(n,tag);p=scoped(d/'sealed.json');q=io.read(p)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(p)

def sealed35(n,tag,name):
    d,q,_=receipt35(n,tag)
    return io.verified(scoped(d/name),q['files'][name])

def get35(n,tag,name):
    with np.load(sealed35(n,tag,name+'.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f}

def freeze35(tags,ns):
    return {s:{str(n):receipt35(n,s)[2] for n in ns} for s in tags}

def saved35(n,tag,lock,arms):
    for s,z in lock.items():assert receipt35(n,s)[2]==z[str(n)]
    if not (room35(n,tag)/'sealed.json').exists():return False
    d,q,_=receipt35(n,tag)
    assert q['lock']==lock and q['arms']==arms
    for f,h in q['files'].items():io.verified(scoped(d/f),h)
    return True

def finish35(n,tag,d,files,code,start,**meta):
    assert d==room35(n,tag) and not (d/'sealed.json').exists()
    for glob in ['*.csv','ptx/*.ptx']:
        for p in d.glob(glob):files[str(p.relative_to(d))]=io.sha(scoped(p))
    q=dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),support=io.sha(Path(__file__)),
           seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**meta)
    io.put(d/'sealed.json',q)
    print('DONE',n,tag,len(files),round(q['seconds'],1),round(q['peak']/2**30,2),flush=True)

def endpoints(n,alt):
    base=parents34(DEV)
    _,w,m,G,p,r,goals,counts=construct(n,base[3],None)
    field=restore(n,'34WF','Risk4')[1]['parent']
    A=field['base'];coef=field['a']
    if alt=='Band':B=restore(n,'34Gr','Band')[1]['parent']['base']
    elif alt=='Mid':
        B=A;A=restore(n,'34PA','MidFit')[1]['parent']['base']
        assert digest(A[:3])==digest(G[:3])
    else:raise ValueError(alt)
    assert all(x.ndim==2 and x.shape==y.shape for x,y in zip(A,B))
    assert len(A[0])==w['z'].size==3*504*672
    Y,mask=goals['combined']
    assert Y.shape==mask.shape==w['z'].shape and mask.dtype==torch.bool
    assert Y[mask].min()>0 and torch.isfinite(Y[mask]).all()
    return w,Y,mask,A,B,coef,counts

def hybrid35(A,B,idx):
    return tuple(torch.where(idx[:,None],y,x).contiguous() for x,y in zip(A,B))

def restore35(n,tag,k):
    if not tag.startswith('35'):return restore(n,tag,k)[1]
    _,q,_=receipt35(n,tag)
    assert q['type']=='packed'
    a=pts.read(sealed35(n,tag,k+'.npz'))
    assert len(a['xyz'])==q['states'][k]['count']
    return unpack(pts.cuda(a))
