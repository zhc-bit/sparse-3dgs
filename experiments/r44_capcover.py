"""44F9. Collect surface coverage for the two sealed real-image additions."""
from . import r44_realcap as D
PIN="9e831957a78106f04b4ed4e8225b6b1d5568036694f821d438ab3998ec9b56b2"
from . import r44_nativeadd as X,r44_holdarea as A,r44_scanbank as F
from .r44_nativeadd import rec,R,B,L,rk,sh,torch,np,DEV,gc,Path,argparse
from scipy.spatial import cKDTree
def coverage(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-fullCoverage'/t)
def meters(n):
    gt,raw,w=A.A.inputs(n)
    place=F.area_dir(n,'pairB1');pin=A.C.VIRTUAL[str(n)]
    rec.match(place/'verified.json',pin);rec.verify(place)
    d=rk.arr(place/'membership.npz')
    for k in ('source_K','virtual_K','Null_5','zone','stlIndex'):assert np.array_equal(raw[k],d[k])
    historical=(raw['source_K']<=5.)|raw['Null_5']|d[('Low' if n==37 else 'Mid')+'_5']
    return gt,raw,w,historical
def spec(t,n,key):
    return dict(budget=key,seal=PIN,tag=t,scan=n,origin=X.NATIVE,reference=A.A.LOCKS[str(n)],prior=A.C.VIRTUAL[str(n)],views=84,
                **R.meta(__file__,D.__file__,X.__file__,F.__file__,A.__file__,A.A.__file__))
@torch.no_grad()
def compute(t,n,key):
    d=coverage(t)/key/f'scan{n}';q=spec(t,n,key)
    if (d/'verified.json').exists():rec.verify(d,q);return
    st=R.now();torch.cuda.reset_peak_memory_stats();rec.put(d/'request.json',q)
    gt,raw,w,past=meters(n)
    ctx=D.context(n,t+key);base=ctx.X;b=D.load(n,key,D.book('fullcap1',PIN),ctx)
    eng=F.Engine('cuda',d).device
    views=base.actual+base.virtual;assert len(views)==84
    arr={'source':np.full(len(gt),6.,'f8'),'virtual':np.full(len(gt),6.,'f8')}
    group=[];table=[]
    for j,v in enumerate(views):
        cam,g=R.forward(base.obj,v)
        wgt=B.weights(b,v,('Local',))['Local']
        r=B.render(v,cam,B.combine(g,b,wgt));y=sh.numpy(r['z']);ok=sh.numpy(r['id'])>=0
        assert np.array_equal(ok,y>.01)
        if v.key.startswith('work-'):assert np.array_equal(y,base.Z[list(rec.INPUTS).index(v.source)])
        p=np.flatnonzero(ok)
        if len(p):
            xyz=F.points(dict(z=y,K=v.k,E=v.e),p,y.ravel()[p])
            assert np.isfinite(xyz).all()
            group.append(xyz)
        table.append(dict(view=j,key=v.key,hits=len(p),ref=L.digest(R.cpu(r)),z=R.digest(r['z'])))
        if j in (2,5,11) or (j>=12 and (j+1-12)%12==0):
            kind='source' if j<12 else 'virtual'
            train=np.concatenate(group);group=[];assert len(train)
            ds=F.distance(eng,train,gt);arr[kind]=np.minimum(arr[kind],ds)
            for pt in range(0,len(gt),max(len(gt)//3,1)):
                a=gt[pt];best=6.
                for i in range(0,len(train),500000):
                    diff=train[i:i+500000]-a;best=min(best,float(np.sqrt(np.min((diff*diff).sum(1)))))
                assert abs(best-ds[pt])<1.e-8
            print('CAP_EXCLUDE',n,j,len(train),int((arr[kind]<=5.).sum()),flush=True)
            del train
    assert not group
    s=arr['source']<=5.;v=arr['virtual']<=5.
    m=dict(source=s,virtual=v,prior=past,union=s|v|past)
    assert len(s)==len(v)==len(w['strict'])==len(gt)
    rec.table(d/'views.csv',table);rk.pack(d/'found.npz',**m)
    assert L.digest(m)==L.digest(rk.arr(d/'found.npz'))
    rec.seal(d,q,[d/'views.csv',d/'found.npz',d/'request.json'],digest=L.digest(m),kernel=eng.key,
             elapsed=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,q)
def lock(t):
    pins={}
    for n in DEV:
      for key in D.BUDGET:
        d=coverage(t)/key/f'scan{n}';rec.verify(d,spec(t,n,key))
        pins[f'{n}-{key}']=rec.sha(d/'verified.json')
    d=coverage(t)/'sealed';q=dict(tag=t,pins=pins,origin=X.NATIVE,**R.meta(__file__,X.__file__))
    rec.put(d/'request.json',q);rec.seal(d,q,[d/'request.json']);rec.verify(d,q)
    print('COVERAGE_F9',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='capA1')
    a=p.parse_args();assert __debug__;R.setup();R.renderer.check_id()
    for key in D.BUDGET:
        for n in DEV:compute(a.tag,n,key);gc.collect();torch.cuda.empty_cache()
    lock(a.tag)
