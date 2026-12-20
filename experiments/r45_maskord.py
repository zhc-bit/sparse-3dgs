"""45C12. Freeze the K-only rank domain before any counterfactual reference audit."""
from . import r45_ordinal as O
from .r45_ordinal import B,S,C,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc
BASE='ebc7e831ab0306f33d51bcd8056ff8ca4fde1e8846855fae3c63cf9940759326'
MASKS=('All','KFront','KRange')
ARMS=('Pair','Reverse','Shuffled','NoGuide','Offset','DA3Layer')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C12-mask'/t)
def frozen(n):
    p=O.root('rank1');u=p/'sealed'
    rec.match(u/'verified.json',BASE);req=rec.verify(u)['request']
    assert req['source']==O.SEAL
    for k,h in req['code'].items():rec.match(Path(__file__).parent/k,h)
    d=p/f'scan{n}';rec.match(d/'verified.json',req['pins'][str(n)])
    v=rec.verify(d);w=rk.arr(d/'ranks.npz');assert v['digest']==L.digest(w)
    a,h=O.previous(n);assert v['request']['identity']==h
    return a,w,h
def masked(n,a,keep):
    assert keep.shape==a['task'].shape and keep.dtype==bool
    b=dict(a)
    for m in O.SINGLE:b['full'+m]=a['full'+m]&keep
    w,_=O.estimate(n,b)
    assert all(not w[k][~keep].any() for k in ARMS)
    return {k:w[k] for k in ARMS}
def masks(n,a):
    fields,h=S.loadfields(n,B.OLD)
    assert h==S.link(n,B.OLD,'depth')['request']['fields']
    z=np.stack([C.full(fields[v]['original']) for v in CAM]).reshape(-1)[a['id']].astype('f8')*1.e3
    assert np.isfinite(z).all()
    hit=z>10.;near=hit&(z<a['Front']-5.)
    far=hit&(z>a['Back']+5.)
    assert not (near&far).any()
    return dict(All=np.ones_like(near),KFront=~near,KRange=~(near|far)),h
def run(n,t):
    start=time.monotonic();a,w,h=frozen(n);k,src=masks(n,a)
    req=dict(scan=n,tag=t,base=BASE,original=h,fields=src,masks=list(MASKS),arms=list(ARMS),slack=5.,
        **S.meta(__file__,O.__file__,C.__file__,B.__file__,S.__file__))
    d=root(t)/f'scan{n}'
    if (d/'verified.json').is_file():rec.verify(d,req);return
    rec.put(d/'request.json',req);y={};rows=[]
    for name,z in k.items():
        out=masked(n,a,z)
        if name=='All':assert all(np.array_equal(out[m],w[m]) for m in ARMS)
        for m,u in out.items():y[name+m]=u
        y[name+'Mask']=z
        rows.append(dict(scan=n,mode=name,count=len(z),keep=int(z.sum()),action=int((out['Pair']!=0.).sum())))
    rec.table(d/'counts.csv',rows);p=d/'frozen.npz';rk.pack(p,**y)
    assert L.digest(y)==L.digest(rk.arr(p))
    rec.seal(d,req,[d/'request.json',d/'counts.csv',p],digest=L.digest(y),rows=len(a['id']),seconds=time.monotonic()-start)
    rec.verify(d,req)
    print('C12_MASKS',n,*[r['keep'] for r in rows],flush=True)
def seal(t):
    pins={};count=0
    for n in rec.DEV:
        d=root(t)/f'scan{n}';v=rec.verify(d);q=v['request']
        assert q['scan']==n and q['base']==BASE and q['masks']==list(MASKS) and q['tag']==t
        assert v['digest']==L.digest(rk.arr(d/'frozen.npz'))
        pins[str(n)]=rec.sha(d/'verified.json');count+=v['rows']
    assert count==1663297
    d=root(t)/'sealed';req=dict(tag=t,base=BASE,pins=pins,**S.meta(__file__,C.__file__,O.__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json'],count=count);rec.verify(d,req)
    print('MASK_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','seal'));p.add_argument('--tag',default='mask1')
    q=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if q.action=='seal':seal(q.tag)
    else:
        for n in rec.DEV:run(n,q.tag);gc.collect()
