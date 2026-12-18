"""Ordered, reversible surfel deltas. Units m and WXYZ. No camera selection or labels.
Input fields are immutable. Removing an edit and replaying the prior log restores
the previous field. Reversing a replacement restores the entire parent surfel.
A hidden update only appends unrelated new points with a task identity.
"""
from pathlib import Path
from dataclasses import dataclass
import hashlib,math,json
import numpy as np
from . import r43_points as sh
from . import r44_split as optical
SCHEMA='K44/ordered-add-replace/1'
MODES=optical.MODES+optical.TRANSFERRED
FIELDS=tuple(sh.GEOMETRY)+sh.COLOR
IDS=('uid','parent','layer','task')
REPLACE=1
GROW=2
HIDDEN=3

def digest(arrays):
    h=hashlib.sha256()
    for key in sorted(arrays):
        a=np.ascontiguousarray(arrays[key])
        assert not a.dtype.hasobject
        h.update(json.dumps([key,a.shape,a.dtype.str],separators=(',',':')).encode()+b'\n')
        if a.size:h.update(memoryview(a).cast('B'))
    return h.hexdigest()

def safe(p,exists=None):
    p=Path(p)
    assert __debug__ and p.is_absolute() and p.resolve()==p
    if p.drive:assert p.drive.upper()=='D:'
    else:assert Path('/UNICOMFS/sysu_xdliang_5/VRLab') in p.parents
    if exists is not None:assert p.exists()==exists
    return p

def sha(p):
    h=hashlib.sha256()
    with safe(p,True).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def seal(a):
    for v in a.values():v.flags.writeable=False
    return a

def asints(x):
    y=np.asarray(x)
    if y.ndim!=1 or y.dtype.kind not in 'iu' or y.size<1 or y.max()>np.iinfo('i8').max:raise ValueError('ids')
    return np.asarray(y,dtype='i8').copy()

@dataclass(frozen=True)
class State:
    field:dict
    ids:dict
    next_id:int
    fingerprint:str

def state(field,ids,available):
    n,L=sh.inspect(field);assert set(ids)==set(IDS)
    assert all(x.dtype==np.int64 and x.shape==(n,) for x in ids.values())
    uid,parent,layer,task=(ids[k] for k in IDS)
    assert 0<=uid.min()<=uid.max()<available and len(np.unique(uid))==n
    assert np.all((layer>=0)&(layer<=3)) and np.all((parent>=-1)&(parent<uid))
    assert np.array_equal(layer==0,task==-1) and np.min(task)>=-1
    assert np.all(parent[(layer==0)|(layer==HIDDEN)]==-1) and np.all(parent[layer==REPLACE]>=0)
    fp=digest(dict(**field,**ids,next_id=np.asarray([available],dtype='i8')))
    return State(seal(field),seal(ids),int(available),fp)

def start(field):
    n,_=sh.inspect(field)
    return state(dict(field),dict(uid=np.arange(n,dtype='i8'),parent=np.full(n,-1,'i8'),
        layer=np.zeros(n,'i8'),task=np.full(n,-1,'i8')),n)
def load(p,geo=None):
    return start(sh.read(safe(p,True),safe(geo,True) if geo is not None else None))

def frames(q):
    q=np.asarray(q,dtype='f8');assert q.ndim==2 and q.shape[1]==4
    w,x,y,z=(q/np.linalg.norm(q,axis=1,keepdims=True)).T
    ex=np.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],1)
    ey=np.stack([2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)],1)
    return np.stack([ex,ey,np.cross(ex,ey)],-1)

def geometry(axis,mode):
    assert mode in MODES and axis.ndim==2 and axis.shape[1]==2
    alpha=np.minimum(.86,axis.astype(float));assert np.min(alpha)>=0 and np.max(axis)<=np.float32(.86)
    r=.45 if mode in optical.TRANSFERRED else .5
    d=np.ones(len(axis));c=d*math.sqrt(1-r*r)
    if mode in optical.TRANSFERRED:c[:]=1-r;d[:]=math.sqrt(1-r*r)
    if mode=='Moments':
        # A surfel has a single geometry. Match moments at its midpoint exposure only.
        a=alpha.mean(1);lo=d*0;hi=d*.30
        def step(v):
            u=1./np.sqrt(1+.5*v);t=u*np.sqrt(1.-(1+v)*r*r)
            e=np.exp(-(r/t)**2);h=a/(u*t);b=2*h/(2+np.sqrt(4-2*e*h))
            return v-b*e/(4-b*e),t,u
        assert np.all(step(lo)[0]<=0) and np.all(step(hi)[0]>=0)
        for _ in range(53):
            mid=.5*(lo+hi);choose=step(mid)[0]<0
            lo=np.where(choose,mid,lo);hi=np.where(choose,hi,mid)
        diff,c,d=step(.5*(lo+hi));assert abs(diff).max()<2.e-13
    if mode=='Half':b=alpha/2
    elif mode=='Coincident':b=1.-np.sqrt(1.-alpha)
    elif mode in ('Ratio60','LAS'):b=alpha*.6
    else:
        v=alpha/(c*d)[:,None];e=np.exp(-(r/c)**2)[:,None]
        assert np.all(4-2*e*v>0)
        b=2*v/(2+np.sqrt(4-2*e*v))
    clipped=b>.86
    return r,c,d,np.minimum(.86,b).astype('f4'),clipped

def daughters(field,rows,mode):
    rows=asints(rows);n=len(rows)
    assert np.unique(rows).size==n and rows.min()>=0 and rows.max()<len(field['xyz'])
    size=field['scale'][rows].astype(float);major=np.argmax(size,axis=1);a=np.arange(n)
    rot=frames(field['quat'][rows]);u=rot[a,:,major]
    r,c,d,alpha,clipped=geometry(field['axis'][rows],mode)
    displacement=u*(r*size[a,major])[:,None]
    pos=field['xyz'][rows].astype(float)
    children={k:v[np.repeat(rows,2)] for k,v in field.items()}
    children['xyz'][0::2]=pos-displacement;children['xyz'][1::2]=pos+displacement
    size[a,major]*=c;size[a,1-major]*=d
    children['scale'][:]=np.repeat(size,2,axis=0)
    children['axis'][:]=np.repeat(alpha,2,axis=0)
    assert np.all((children['xyz'][::2]!=children['xyz'][1::2]).any(1))
    return children,dict(mode=mode,offset=r,clip_directions=int(clipped.sum()),second_axis=int(major.sum()))

@dataclass(frozen=True)
class Edit:
    source:str
    kind:int
    rows:np.ndarray
    tasks:np.ndarray
    content:dict
    note:dict

def split(current,rows,tasks,mode):
    rows=asints(rows);tasks=asints(tasks);assert len(tasks)==len(rows) and np.all(tasks>=0)
    assert np.all(current.ids['layer']!=HIDDEN)
    children,note=daughters(current.field,rows,mode)
    return Edit(current.fingerprint,REPLACE,rows,tasks,seal(children),note)

def append(current,new,tasks,rows=None,hidden=False):
    n,L=sh.inspect(new);tasks=asints(tasks)
    assert L==sh.degree(current.field) and len(tasks)==n and np.all(tasks>=0)
    src=np.full(n,-1,'i8') if rows is None else asints(rows)
    assert len(src)==n and np.all((src>=-1)&(src<len(current.ids['uid'])))
    if hidden:assert np.all(src==-1)
    else:assert not (current.ids['layer']==HIDDEN).any()
    return Edit(current.fingerprint,HIDDEN if hidden else GROW,src,tasks,seal(dict(new)),{})

def updated(edit,new):
    # Only the new rows are adjustable. Source is not a mutable argument.
    assert sh.inspect(new)==sh.inspect(edit.content)
    return Edit(edit.source,edit.kind,edit.rows,edit.tasks,seal(dict(new)),edit.note)

def apply(s,e,exclude=()):
    assert e.kind in (REPLACE,GROW,HIDDEN) and s.fingerprint==e.source
    rows=asints(e.rows);t=asints(e.tasks);n=len(s.ids['uid']);b=len(t);r=e.kind==REPLACE
    assert len(rows)==b and t.min()>=0 and rows.min()>=-1 and rows.max()<n
    assert sh.inspect(e.content)==(b*(2 if r else 1),sh.degree(s.field))
    if e.kind==HIDDEN:assert np.all(rows==-1)
    else:assert not (s.ids['layer']==HIDDEN).any()
    if r:assert rows.min()>=0 and len(np.unique(rows))==b
    drop=sorted(set(exclude))
    if drop:assert np.all(np.isin(asints(drop),t))
    keep=~np.isin(t,drop);eligible=rows[keep];m=len(eligible)
    mult=2 if r else 1
    stats=dict(proposed=b*mult,created=m*mult,excluded=(b-m)*mult,replaced=m if r else 0,
        before=n,after=n+m,net=m,pruned=0,operations=b,accepted=m,kind=e.kind)
    if not m:return s,stats
    chosen=np.flatnonzero(np.repeat(keep,mult))
    if r:
        count=np.ones(n,'i8');count[eligible]+=1
        src=np.repeat(np.arange(n),count)
        end=np.cumsum(count)[eligible]-1
        ind=np.stack([end-1,end],axis=1).reshape(-1)
    else:
        src=np.r_[np.arange(n),np.zeros(m,dtype='i8')];ind=np.arange(n,n+m)
    data={k:v[src] for k,v in s.field.items()};ids={k:v[src] for k,v in s.ids.items()}
    for k in data:data[k][ind]=e.content[k][chosen]
    base=np.full(m,-1,'i8');p=eligible>=0;base[p]=s.ids['uid'][eligible[p]]
    ids['uid'][ind]=s.next_id+chosen;ids['layer'][ind]=e.kind
    ids['task'][ind]=np.repeat(t[keep],mult);ids['parent'][ind]=np.repeat(base,mult)
    assert n+m==stats['before']+stats['created']-stats['replaced']-stats['pruned']
    return state(data,ids,s.next_id+mult*b),stats

def save_edit(path,e):
    spec=dict(schema=SCHEMA,source=e.source,kind=e.kind,note=e.note,rows_digest=digest(e.content))
    meta=np.frombuffer(json.dumps(spec,sort_keys=True,allow_nan=False).encode(),dtype='u1')
    with safe(path,False).open('xb') as f:np.savez_compressed(f,meta=meta,rows=e.rows,tasks=e.tasks,**e.content)
    return sha(path)

def read_edit(path,h):
    assert h==sha(path)
    with np.load(path,allow_pickle=False) as z:
        assert len(z.files)==len(FIELDS)+3 and set(z)==set(FIELDS)|{'meta','rows','tasks'}
        spec=json.loads(z['meta'].tobytes());data={k:np.ascontiguousarray(z[k]) for k in FIELDS}
        assert spec['schema']==SCHEMA and digest(data)==spec['rows_digest']
        return Edit(spec['source'],spec['kind'],asints(z['rows']),asints(z['tasks']),seal(data),spec['note'])

def export(dest,s,mask=None):
    # A materialized field is readable by r43_points without an edit interpreter.
    dest=safe(dest,False);dest.mkdir(parents=True)
    if mask is None:mask=slice(None)
    elif mask.dtype!=np.bool_ or mask.shape!=s.ids['uid'].shape or not mask.any():raise ValueError('selection')
    data={k:v[mask] for k,v in s.field.items()};ident={k:v[mask] for k,v in s.ids.items()}
    out=state(data,ident,s.next_id)
    with (dest/'field.npz').open('xb') as f:meta=sh.encode(f,data)
    with (dest/'ids.npz').open('xb') as f:np.savez_compressed(f,**ident)
    entry=dict(schema=SCHEMA,source=s.fingerprint,field=sha(dest/'field.npz'),ids=sha(dest/'ids.npz'),
               next_id=s.next_id,exported=out.fingerprint,meta=meta)
    with (dest/'receipt.json').open('x',encoding='utf8') as f:json.dump(entry,f,indent=2,sort_keys=True)
    return sha(dest/'receipt.json')
def reload(dest,h):
    dest=safe(dest,True);r=dest/'receipt.json';assert sha(r)==h
    q=json.loads(r.read_bytes())
    assert q['schema']==SCHEMA and q['field']==sha(dest/'field.npz') and q['ids']==sha(dest/'ids.npz')
    field=sh.read(dest/'field.npz')
    with np.load(dest/'ids.npz',allow_pickle=False) as z:ids={k:z[k] for k in z}
    res=state(field,ids,q['next_id']);assert res.fingerprint==q['exported']
    return res

def certify(before,after,id_before=None,id_after=None,mask=None,tol=.01):
    # Full per-pixel depth, hit, optional physical identities and appearance bounds.
    assert 0<=tol<=.01
    z,w=before['z'],after['z'];assert z.shape==w.shape and z.dtype==w.dtype and z.ndim==2
    m=np.ones(z.shape,bool) if mask is None else mask
    assert m.dtype==np.bool_ and m.shape==z.shape and m.any()
    for v in [before,after]:
        assert v['alpha'].shape==z.shape and v['rgb'].shape==z.shape+(3,)
        for k in ('z','alpha','rgb'):assert np.isfinite(v[k]).all()
    def hit(v):return (v['z']>.01)&(v['alpha']>=.5)
    changed_hits=int(np.count_nonzero((hit(before)!=hit(after))&m))
    dif=np.any(z[m].copy().view('u1').reshape(-1,z.itemsize)!=w[m].copy().view('u1').reshape(-1,z.itemsize),axis=1)
    assert (id_before is None)==(id_after is None)
    id_changes=None
    if id_before is not None:
        assert id_before.shape==id_after.shape==z.shape
        id_changes=int(np.count_nonzero((id_before!=id_after)&m))
    delta={k:float(np.max(np.abs(before[k][m].astype('f8')-after[k][m].astype('f8')))) for k in ('alpha','rgb')}
    return dict(pixels=int(m.sum()),hit_flips=changed_hits,z_changes=int(dif.sum()),identity_changes=id_changes,
          maxima=delta,passed=not (changed_hits or dif.any() or id_changes or max(delta.values())>tol))
