"""R44 ray protection. No GT or marks from a scoring pass.
One edit may own several operations and one operation may own several children.
An exclusion is always a whole task in the current edit, never a physical index.
"""
import numpy as np
from . import r44_layer as L,r44_probe as P

def mask(a,b,s,u,stable,full):
    """Return exactly the union of criterion violations on the locked domain."""
    old=P.physical(a,s);new=P.physical(b,u)
    assert stable.dtype==bool and stable.shape==s.ids['uid'].shape
    h=a['id']>=0
    lock=np.zeros_like(h);lock[h]=stable[a['id'][h]]
    assert lock.any(), 'empty protection domain'
    assert old.shape==new.shape==h.shape and a['z'].dtype==b['z'].dtype
    z,w=[np.ascontiguousarray(t['z']) for t in (a,b)]
    assert z.dtype in (np.dtype('float32'),np.dtype('float64'))
    different=(z.view('u1')!=w.view('u1')).reshape(*z.shape,z.itemsize).any(-1)
    dr=np.abs(a['rgb'].astype('f8')-b['rgb'].astype('f8')).max(-1)
    da=np.abs(a['alpha'].astype('f8')-b['alpha'].astype('f8'))
    assert np.isfinite(dr).all() and np.isfinite(da).all()
    assert np.isfinite(z).all() and np.isfinite(w).all()
    change=(different|(h!=(new>=0))|(dr>.01)|(da>.01))
    identity=(old!=new)&lock
    bad=(change if full else (change&lock))|identity
    # Independent check from the original ray evaluator before an exclusion.
    report=P.compare(a,b,s,u,stable,bool(full))
    assert report['passed']==(not bad.any())
    return bad,report

def active(s,e,drop):
    """Build the participant table for the concatenated old + proposed footprints."""
    assert e.source==s.fingerprint and len(e.tasks)>0
    drop=np.asarray(sorted(set(map(int,drop))),dtype='i8')
    assert np.isin(drop,e.tasks).all()
    mult=2 if e.kind==L.REPLACE else 1
    keep=~np.isin(e.tasks,drop)
    tasks,index=np.unique(e.tasks[keep],return_inverse=True)
    assert len(tasks)<2**30
    n=len(s.ids['uid'])
    childsel=np.flatnonzero(np.repeat(keep,mult))
    owner=np.full(n+len(childsel),-1,dtype='i4')
    owner[n:]=np.repeat(index,mult)
    if e.kind==L.REPLACE:
        assert len(np.unique(e.rows))==len(e.rows) and e.rows.min()>=0
        owner[e.rows[keep]]=index
    else:
        assert e.kind in (L.HIDDEN,L.GROW)
        # An appended copy does not remove its parent.
        assert (owner[:n]==-1).all()
    assert (owner[n:]>=0).all() and len(e.content['xyz'])==len(e.tasks)*mult
    return tasks,owner,childsel

def decide(touched,total,unexplained,iteration,limit):
    """Never return an unverified partial edit, including on exhausted retries."""
    assert touched.dtype==bool and touched.ndim==1 and len(touched)==total and total>0
    assert 0<=iteration<limit and unexplained>=0
    if unexplained:return np.ones_like(touched),'unattributed'
    if not touched.any():return np.zeros_like(touched),'pass'
    if touched.all():return touched,'all-implicated'
    if iteration+1==limit:return np.ones_like(touched),'limit'
    return touched,'remove'
