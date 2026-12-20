"""45C11. Map ranks to the chord of a prior sphere. Training-only file.
Read only the sealed full-ray predictions (no F2 tags, no reference depths).
"""
from . import r45_relative as B
from .r45_relative import S,C,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc
SEAL='a2545cc80a9c6b7bc3d640a2afa9e2ecf07306f695fdc7e6935e63260e528ca2'
BASIC=('Closest','Plane')
SINGLE=('DecLayer','ReplayLayer','ShiftLayer','DA3Local','DA3Layer')
PAIR=('Pair','NoGuide','Offset','Reverse','Shuffled','FullAmp')
RANK=SINGLE+PAIR
ARMS=BASIC+RANK
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C11-order'/t)
def previous(n):
    f=B.root('relative1')/'sealed'
    rec.match(f/'verified.json',SEAL);q=rec.verify(f)['request']
    assert q['fit']==B.LOCK and q['balls']==S.Z.REACH
    p=B.root('relative1')/f'scan{n}'
    rec.match(p/'verified.json',q['pins'][str(n)])
    v=rec.verify(p);a=rk.arr(p/'predicted.npz')
    assert L.digest(a)==v['identity'] and set(a)==set(['id','task',*B.ARMS]+[p+m for m in SINGLE for p in ('valid','full','source')])
    return a,v['identity']
def rank(x,ok):
    assert x.shape==ok.shape and ok.dtype==bool and np.isfinite(x).all()
    v=x[ok];u=np.zeros_like(x,dtype='f8')
    if len(v):
        _,inv,cnt=np.unique(v,return_inverse=True,return_counts=True)
        mid=cnt.cumsum()-.5*cnt
        u[ok]=mid[inv.reshape(-1)]*2./len(v)-1.
    assert abs(u.sum())<1.e-6 and (np.abs(u)<1.).all()
    return u
def agree(x,y):
    return np.where(x*y>0,np.sign(x)*np.minimum(np.abs(x),np.abs(y)),0.)
def estimate(n,a):
    assert np.all(a['id']>=0)
    t=a['task'].astype('i4')*2+a['id']//1920000
    out={m:np.zeros(len(t),dtype='f4') for m in RANK}
    part=[]
    for grp in np.unique(t):
        tx,cam=divmod(int(grp),2);assert 0<=tx<24 and cam in (0,1)
        ix=np.flatnonzero(t==grp)
        ix=ix[np.argsort(a['id'][ix])]
        valid={m:a['full'+m][ix] for m in SINGLE}
        q={m:rank(a['source'+m][ix],valid[m]) for m in SINGLE}
        da=q['DA3Layer'];p=agree(q['DecLayer'],da)
        active=valid['DecLayer']&valid['DA3Layer']
        mix=p.copy();rng=np.random.default_rng(114507+n*100+int(grp))
        mix[active]=rng.permutation(p[active])
        assert np.array_equal(np.sort(p),np.sort(mix))
        q.update(Pair=p,NoGuide=agree(q['ReplayLayer'],da),Offset=agree(q['ShiftLayer'],da),
            Reverse=-p,Shuffled=mix,FullAmp=p)
        for m,u in q.items():out[m][ix]=(u if m=='FullAmp' else u*.5).astype('f4')
        part.append(dict(scan=n,task=tx,camera=CAM[cam],count=len(ix),valid=int(active.sum()),
            action=int((p!=0.).sum()),intensity=float(np.abs(p).mean())))
    assert np.array_equal(out['Reverse'],-out['Pair']) and np.array_equal(out['FullAmp'],out['Pair']*2.)
    assert np.max(np.abs(out['Pair']))<=.5
    return out,part
def depth(a,w,key):
    if key in BASIC:return a[key]
    assert key in RANK and a['Closest'].shape==w[key].shape
    h=.5*(a['Back']-a['Front'])
    v=a['Closest']+w[key].astype('f8')*h
    assert np.isfinite(v).all() and np.all((v>=a['Front']-1.e-6)&(v<=a['Back']+1.e-6))
    return np.clip(v,a['Front'],a['Back'])
def run(n,t):
    start=time.monotonic();a,h=previous(n)
    p=root(t)/f'scan{n}'
    req=dict(scan=n,tag=t,prior=SEAL,identity=h,arms=list(ARMS),scale=.5,
          **S.meta(__file__,B.__file__,S.__file__))
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req)
    w,rows=estimate(n,a)
    for m in ARMS:depth(a,w,m)
    rec.table(p/'groups.csv',rows);f=p/'ranks.npz'
    rk.pack(f,**w);assert L.digest(w)==L.digest(rk.arr(f))
    rec.seal(p,req,[p/'request.json',p/'groups.csv',f],digest=L.digest(w),groups=len(rows),
       rows=len(a['id']),action=sum(x['action'] for x in rows),seconds=time.monotonic()-start)
    rec.verify(p,req)
    print('C11_ORDER',n,len(rows),len(a['id']),sum(x['action'] for x in rows),flush=True)
def seal(t):
    pins={};cnt=0
    for n in rec.DEV:
        d=root(t)/f'scan{n}';r=rec.verify(d)
        assert r['request']['prior']==SEAL and r['request']['scan']==n and r['request']['arms']==list(ARMS)
        assert r['digest']==L.digest(rk.arr(d/'ranks.npz'))
        pins[str(n)]=rec.sha(d/'verified.json');cnt+=r['rows']
    assert cnt==1663297
    p=root(t)/'sealed';req=dict(tag=t,source=SEAL,pins=pins,**S.meta(__file__,B.__file__))
    rec.put(p/'request.json',req);rec.seal(p,req,[p/'request.json']);rec.verify(p,req)
    print('ORDINAL_LOCK',rec.sha(p/'verified.json'),flush=True)
def test():
    x=np.array([0.,2.,2.,5.,6.,-100.]);keep=np.array([1,1,1,1,1,0],bool)
    r=rank(x,keep);np.testing.assert_allclose(r,[-.8,-.2,-.2,.4,.8,0.],atol=1.e-10)
    np.testing.assert_array_equal(r,rank(np.exp(x*.1),keep))
    assert np.max(np.abs(agree(r,-r)))==0. and np.all(agree(r,r)==r)
    assert np.max(np.abs(rank(x,np.zeros_like(keep))))==0.
    print('ORDINAL_TEST',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','seal'])
    p.add_argument('--tag',default='rank1');q=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if q.action=='seal':seal(q.tag)
    else:
        test()
        for n in rec.DEV:run(n,q.tag);gc.collect()
