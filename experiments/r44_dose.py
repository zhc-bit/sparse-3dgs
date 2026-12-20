"""44G7 and 46K3. Orders at budgets fixed BEFORE access to any reference data."""
from . import r44_rayorder as T
from .r44_rayorder import G,R,A,rec,np,torch,sh,Path,csv,SUBSETS,DEV,argparse,gc
CASES={'dev':('choose1','d04b1d846fd1fe35555a399b9722358a6d994fc0a6c1fcd92e229c59c3579b6d'),
       'prior':('chooseT1','007552264af0ef6eb1e78e956b3b4ee1f8abc4494e6c95339a0194e8d408e213')}
RATES=(10,25,50,100)
ARMS=('TopA','Entry','Count','Foot','Joint','EntryJoint','Smooth','Continuation','EntryContinuation')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-dose'/t)
def authenticated(group):
    t,h=CASES[group];p=T.root(t)/'frozen';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request']
    assert q['tag']==t and q['group']==group and q['arms']==list(T.ARMS)
    assert set(q['pins'])==set(map(str,SUBSETS[group]))
    for k,v in q['code'].items():rec.match(Path(__file__).parent/k,v)
    return q
def original(group,n):
    r=authenticated(group);src=T.root(r['tag'])/'rank'/f'scan{n}'
    rec.match(src/'verified.json',r['pins'][str(n)])
    q=rec.verify(src)['request'];assert q['group']==group and q['scan']==n and q['seal']==T.CASES[group][1]
    table={int(v['camera']):v for v in A.table(src/'freeze.csv')};assert len(table)==25
    return src,table
def continuous(idx,d,h=1200,w=1600):
    idx=idx.astype('i8');d=d.astype('f8')
    assert np.all(idx[1:]>idx[:-1]) and np.all(d>.01) and idx.min()>=0 and idx.max()<h*w
    y,x=np.divmod(idx,w);row=y+2;col=x+2
    field=np.zeros((h+4,w+4),'f8');field[row,col]=d
    score=np.zeros_like(d)
    for step in (1,2):
        for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
            a=field[row+dy*step,col+dx*step];b=field[row-dy*step,col-dx*step]
            same=(abs(a-d)<=.020)&(abs(b-d)<=.020)&(a>.01)&(b>.01)
            m=2*a*b/np.maximum(1.e-12,a+b)
            score+=same*np.maximum(0.,1.-abs(m-d)/.005)
    return score/8.
def order(n,i,a,ref):
    assert R.L.digest(a)==ref['inputs']
    seen=T.rank(n,i,a);assert R.L.digest(seen)==ref['order']
    out={k:seen[k] for k in ARMS[:5]}
    extra=continuous(a['index'],a['z']);alpha=a['alpha'].astype('f8')
    joint=alpha*(a['mass'].astype('f8')*a['plane'].astype('f8'))*a['soft'].astype('f8')
    enter=a['entry'].astype('i4');ix=np.arange(len(enter),dtype='i4')
    def rank(key,keep):
        fields=(ix,-alpha,-key)
        return np.lexsort((*fields,-enter) if keep else fields).astype('i4')
    assert np.array_equal(rank(joint,False),seen['Joint'])
    out.update(EntryJoint=rank(joint,True),Smooth=rank(alpha*(1.+extra),False),
               Continuation=rank(joint*(1.+extra),False),EntryContinuation=rank(joint*(1.+extra),True))
    assert tuple(out)==ARMS and int(enter.sum())==int(ref['quota'])
    for k,q in out.items():
        assert len(q)==len(ix) and np.all(np.bincount(q,minlength=len(ix))==1)
        if k.startswith('Entry'):assert np.array_equal(np.sort(q[:int(enter.sum())]),np.flatnonzero(enter))
    return out,extra
def limit(m,r):return (int(m)*r+99)//100
def sealrow(n,i,a,q,score):
    m=int(a['entry'].sum())
    z=dict(scan=n,camera=i,quota=m,num=len(score),pairs=int((score>0.).sum()),inputs=R.L.digest(a),
           confidence=R.L.digest(dict(score=score)),permutation=R.L.digest(q))
    for rate in RATES:
        k=limit(m,rate)
        z['order'+str(rate)]=R.L.digest({name:a['index'][v[:k]] for name,v in q.items()})
    return z
def test():
    y,x=np.indices((7,7));z=1./(1.+.002*x-.003*y)
    a=continuous(np.arange(z.size),z.ravel(),*z.shape)
    assert np.allclose(a.reshape(z.shape)[2:-2,2:-2],1.,atol=1.e-11)
    assert a[0]==0.
    z[3,3]+=.04
    assert continuous(np.arange(z.size),z.ravel(),*z.shape).reshape(z.shape)[3,3]==0.
    b=continuous(np.array([7,8,13]),np.ones(3),7,7);assert not b.any()
def freeze(group,t):
    d=root(t)/'sealed';stage=CASES[group][1]
    meta=dict(tag=t,group=group,origin=stage,arms=list(ARMS),rates=list(RATES),
              **R.meta(__file__,T.__file__,G.__file__))
    if not (d/'verified.json').exists():
        rows=[]
        for n in SUBSETS[group]:
            src,refs=original(group,n)
            for i,r in refs.items():
                a=T.load(src/f'v{i:02d}.npz');q,e=order(n,i,a,r)
                rows.append(sealrow(n,i,a,q,e))
            print('DOSE_LOCK_SCENE',n,len(rows),flush=True)
        assert len(rows)==25*len(SUBSETS[group])
        rec.table(d/'orders.csv',rows);rec.seal(d,meta,[d/'orders.csv'])
    rec.verify(d,meta);print('DOSE_FROZEN',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=list(CASES));p.add_argument('tag')
    a=p.parse_args();assert __debug__;test();freeze(a.group,a.tag)
