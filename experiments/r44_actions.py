"""Round 44 real edits: source-only decisions, durable parent IDs and accounting.
No CUDA or validation images are required by this module.
"""
from dataclasses import dataclass
import numpy as np
from . import r44_layer as L,r44_target as T,r44_place as A
from .r44_place import P

POOL=(*A.NAMES,'PositiveOnly','Edge')
SHAPES=tuple('Signed'+k for k in L.MODES if k!='Area')
EXTRA=('SignedGrow',)
NAMES=POOL+SHAPES+EXTRA
assert len(set(NAMES))==len(NAMES)
def parts(key):
    assert key in NAMES
    if key in POOL:return key,'Area',False
    if key in EXTRA:return 'Signed','Area',True
    return 'Signed',key[len('Signed'):],False

def edge(X,part,rows):
    """Three equal cameras. Evaluate source luma central differences at each centre."""
    a=np.zeros(len(rows))
    for j,(v,rgb) in enumerate(zip(X.work,X.rgb)):
        assert rgb.shape==(v.height,v.width,3) and rgb.dtype==np.uint8
        y=rgb.astype('f8')@np.array([.299,.587,.114])/255.
        uv,z=P.project(X.s.field['xyz'][rows],v.k,v.e)
        u,b=np.floor(uv+.5).astype('i8').T
        ok=(part['kind'][j,rows]==P.SAME)
        i=np.flatnonzero(ok);b=b[i];u=u[i]
        assert ((z[i]>.01)&(u>0)&(b>0)&(u<v.width-1)&(b<v.height-1)).all()
        mag=.5*np.hypot(y[b,u+1]-y[b,u-1],y[b+1,u]-y[b-1,u])
        a[i]+=mag*part['error'][j,rows[i]]
    assert np.isfinite(a).all() and a.min()>=0
    return a

@dataclass
class Proposal:
    parents:np.ndarray
    sign:np.ndarray
    valid:np.ndarray
    credit:np.ndarray
    mode:str
    grow:bool
    budget:int
    def batch(self,j):
        k,l=T.budgets(self.budget);assert j in (0,1)
        s=slice(0,k) if j==0 else slice(k,k+l)
        return Proposal(*[x[s] for x in (self.parents,self.sign,self.valid,self.credit)],
                        self.mode,self.grow,self.budget)
    def items(self):
        return dict(parents=self.parents,sign=self.sign,valid=self.valid,credit=self.credit)
    def digest(self):return L.digest(self.items())

def propose(X,part,values,log,key,cap):
    name,mode,grow=parts(key)
    assert cap in T.BUDGETS and cap==int(cap)
    if name=='Edge':
        e=edge(X,part,values['parent'])
        idx=A.sort(values['tie'],e)
    else:idx=log[name]
    sel=A.prefix(idx,cap)
    assert name=='PositiveOnly' or len(sel)==cap
    rows=values['parent'][sel].astype('i8')
    assert np.array_equal(X.s.ids['uid'][rows],rows)
    assert not part['stable2'][rows].any() and part['eligible'][rows].all()
    mask=np.ones(len(rows),bool)
    if len(rows):
        r=A.support(X,part,rows,.45 if mode in L.optical.TRANSFERRED else .5)
        mask=r['keep']
        if mode not in L.optical.TRANSFERRED:assert mask.all()
    return Proposal(rows,(values['tie'][sel]%2).astype('i8'),mask,values['Signed'][sel],mode,grow,cap)

def construct(s,proposal):
    q=proposal
    keep=q.valid
    if not keep.any():return None
    targets=q.parents[keep];indices=T.lookup(s,targets)
    assert np.all(s.ids['layer'][indices]==0) and len(np.unique(indices))==len(targets)
    e=L.split(s,indices,targets,q.mode)
    if not q.grow:return e
    side=q.sign[keep];assert np.all((side==0)|(side==1))
    ix=np.arange(len(side))*2+side
    single={k:a[ix] for k,a in e.content.items()}
    return L.append(s,single,targets,indices)

def multiplicity(e):
    assert e.kind in (L.REPLACE,L.GROW)
    return 2 if e.kind==L.REPLACE else 1

def keep(e,drop):
    d=np.asarray(sorted(set(map(int,drop))),dtype='i8')
    assert len(np.unique(e.tasks))==len(e.tasks) and np.all(np.isin(d,e.tasks))
    return ~np.isin(e.tasks,d)

def children(prior,e,drop):
    assert prior.fingerprint==e.source
    m=multiplicity(e)
    i=keep(e,drop)
    return prior.next_id+np.flatnonzero(np.repeat(i,m)),e.tasks[i]

def invisible(e,drop,w):
    m=multiplicity(e);tasks=e.tasks[keep(e,drop)]
    assert w.ndim==2 and len(w)>0 and w.shape[1]==m*len(tasks)
    assert np.isfinite(w).all() and (w>=-1.e-6).all()
    return tasks[~(w.max(0)>0).reshape(-1,m).all(1)]

def edits(s,e,drop):
    if e is None:
        assert not drop
        return s,dict(proposed=0,created=0,excluded=0,replaced=0,
          before=len(s.ids['uid']),after=len(s.ids['uid']),net=0,pruned=0,
          operations=0,accepted=0,kind=0)
    return L.apply(s,e,drop)

def account(base,final):
    """Reconcile by physical ID. All surviving parent values must be bitwise unchanged."""
    idx=np.flatnonzero(final.ids['layer']==0)
    uid=final.ids['uid'][idx]
    assert np.all(np.diff(uid)>0)
    original=base.ids['uid']
    assert np.array_equal(original,np.arange(len(original)))
    assert np.all((uid>=0)&(uid<len(original)))
    for f,g in [(final.field,base.field),(final.ids,base.ids)]:
        for k,a in f.items():assert a[idx].tobytes()==g[k][uid].tobytes(),k
    old=len(original);now=len(final.ids['uid']);created=now-len(uid)
    r=final.ids['layer']==L.REPLACE;g=final.ids['layer']==L.GROW
    assert int(r.sum()+g.sum())==created
    lost=np.setdiff1d(original,uid,assume_unique=True)
    reps=final.ids['parent'][r];add=final.ids['parent'][g]
    assert np.array_equal(np.sort(reps),np.repeat(lost,2))
    assert np.isin(add,uid).all() and len(add)==len(np.unique(add))
    assert np.array_equal(final.ids['task'][r|g],final.ids['parent'][r|g])
    assert now==old+created-len(lost) and now-old==len(lost)+len(add)
    return dict(before=old,after=now,created=created,removed=len(lost),pruned=0,
                grow=int(g.sum()),net=now-old,unique_parents=len(lost)+len(add))

def resolve(folder,base,reports):
    state=base
    for j,q in enumerate(reports):
        assert q['before']==state.fingerprint and q['batch']==j
        e=L.read_edit(folder/f'batch{j}'/'edit.npz',q['edit']) if q['edit'] else None
        state,stats=edits(state,e,q['dropped'])
        assert q['stats']==stats and q['after']==state.fingerprint
    return state
