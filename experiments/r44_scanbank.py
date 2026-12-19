"""Score-side DTU surface quadrature with fixed 3-view labels and raw virtual K coverage."""
import argparse,time,gc
import numpy as np
import torch
from scipy.io import loadmat
from scipy.spatial import cKDTree
from . import r44_surfacebank as S,r42_cache as cache,r42_geo as geo,dtu_knn_cuda as gpu
from .r44_surfacebank import W,R,rec,rk,L,N
from .r6_dtu_nvrtc import Engine
PINS={"24":["59552e81907dd49c5e5cb17d011e7f51151c8c8a9b4e0ea00fe217f60af6f057","df0e84b88b2ba3d1687d579b991562b1ca77f77d4ded88e47a1068f68ed8a8b8"],"37":["130e6de4b2f5c904603e217574c657c9e4d8fc91bfeeae68a42552ed230ac618","7a73700d98834ada5487d6a398d61fbfea0adf72ac90cb52c5a1af6b4e589416"],"40":["f8d637e31ed9ad7966d6be259fbbe25c34b4deae9aafa81ca54b8176ef287c86","29ff33fb523d02a248bb376df9c5d143ff119afde5d417184048e2809186c621"],"106":["56fffb269a7b96521243f85b3e24c9f314f668720f11b8817344d85333172ad9","19acda188f53cb0ce312640fa92ca7a084b09d5d0b78642f7a3988246eaf710f"]}
def area_dir(n,tag='scan1'):
    return R.location(n,tag,'44C-scanner')
def banks(n):
    details=[]
    for j,h in enumerate(PINS[str(n)]):
        d=S.dest(n,'bankD'+str(j+1))
        rec.match(d/'verified.json',h)
        q=rec.verify(d);assert q['request']['scan']==n and q['request']['m']==1016064
        details.append((d,q))
    a,b=[q['request'] for _,q in details]
    assert a['field']==b['field'] and not set(a['order'])&set(b['order'])
    return details
def read(n):
    d,mesh,out,stl,trace=cache.verify(n,'K')
    base=geo.formal.dataset(n)
    m=rec.checked(base/f'ObsMask/ObsMask{n}_10.mat');p=rec.checked(base/f'ObsMask/Plane{n}.mat')
    proof=trace['inputs']['truth']
    for f in (stl,p,m):rec.match(f,proof[f.name])
    obs=loadmat(m);plane=loadmat(p)['P'].reshape(1,4)
    a=np.asarray(cache.o.io.read_point_cloud(str(stl)).points).copy()
    assert np.isfinite(a).all() and a.dtype==np.float64 and len(a)>1000
    keep=(a[:,0]*plane[0,0]+a[:,1]*plane[0,1]+a[:,2]*plane[0,2]+plane[0,3])>0
    rows=rec.read(d/'region.json')['rows']
    total,=[r['s_n'] for r in rows if r['zone']=='all']
    assert int(keep.sum())==int(total)
    return a,keep,obs,dict(truth=proof,mesh=rec.sha(mesh),parent=rec.sha(d/'region.json'))
def points(q,px,z):
    u=np.column_stack((px%q['z'].shape[1],px//q['z'].shape[1]))
    return R.P.unproject(u,z.astype('f8'),q['K'],q['E'])*1000.
def load_view(books,j):
    x,y=[rk.arr(d/f'f{j:02d}.npz') for d,r in books]
    for k in ('z','id','E','K'):assert np.array_equal(x[k],y[k])
    x.update(y)
    return x
def names(books):
    keys=[k for d,q in books for k in q['request']['order']]
    assert len(keys)==len(set(keys))==10 and 'Null' in keys
    return keys
def distance(engine,p,x,t=6.):
    # cutoff above all reported boundaries; float64 for every membership test.
    out=engine.query(p,x,cutoff=t)
    assert out.shape==(len(x),) and np.isfinite(out).all() and out.min()>=0 and out.max()<=t
    return out
def measure(n,tag):
    t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    d=area_dir(n,tag);books=banks(n);arms=names(books)
    stl,keep,obs,proof=read(n);gt=stl[keep];zones=geo.Zones(n)
    ident=dict(scan=n,tag=tag,reference=proof,banks=PINS[str(n)],source=zones.hashes,arms=arms,**R.meta(__file__,S.__file__,geo.__file__,gpu.__file__,cache.__file__))
    if (d/'verified.json').exists():rec.verify(d,ident);return
    rec.put(d/'request.json',ident)
    e=Engine('cuda',d).device
    # Disjoint unchanged virtual rays are shared by all arms. Original rays from the
    # union of changed positions are handled separately, with no coverage inference.
    label=zones.label(gt)%8
    assert len(gt)==len(label)
    print('AREA44C',n,'truth',len(stl),len(gt),np.bincount(label),round(time.monotonic()-t,1),flush=True)
    samples=[];part={};buckets={k:[] for k in arms}
    coverage={k:np.full(len(gt),6.,'f8') for k in ('source','common')}
    for j in range(84):
        q=load_view(books,j)
        z=q['z'].ravel();valid=q['id'].ravel()>=0
        assert np.array_equal(valid,z>.01)
        if j>=12:
            px=np.unique(np.concatenate([q[k+'_p'] for k in arms]))
            if len(px):
                for k in arms:
                    pos=np.searchsorted(px,q[k+'_p'])
                    assert np.array_equal(px[pos],q[k+'_p'])
                    a=z[px];a[pos]=q[k+'_z']
                    ok=a>.01
                    if ok.any():buckets[k].append(points(q,px[ok],a[ok]))
                valid[px]=False
        ix=np.flatnonzero(valid)
        if len(ix):samples.append(points(q,ix,z[ix]))
        if j in (2,5,11) or (j>=12 and (j+1-12)%12==0):
            key='source' if j<12 else 'common'
            p=np.concatenate(samples);samples=[]
            ds=distance(e,p,gt)
            take=np.arange(0,len(gt),max(1,len(gt)//512))
            # Independent brute-force checks on a few widely spaced queries in each batch.
            for i in take[::128]:
                x=gt[i];r=6.
                for h in range(0,len(p),500000):
                    a=p[h:h+500000]-x;r=min(r,float(np.sqrt((a*a).sum(1).min())))
                assert abs(ds[i]-r)<1.e-8
            coverage[key]=np.minimum(coverage[key],ds)
            part[str(j)]=len(p)
            print('NEAR44C',n,key,j,len(p),int((coverage[key]<=5).sum()),round(time.monotonic()-t,1),flush=True)
            del p,ds
    info={};rows=[]
    for k in arms:
        if buckets[k]:
            p=np.concatenate(buckets[k]);diff=distance(e,p,gt)
            test=np.arange(0,len(gt),max(1,len(gt)//3000))
            ref=cKDTree(p).query(gt[test],k=1,workers=2)[0]
            assert abs(diff[test]-np.minimum(6.,ref)).max()<1.e-8
            total=len(p);del p
        else:diff=np.full(len(gt),6.,'f8');total=0
        raw=np.minimum(diff,coverage['common'])
        info[k+'_1']=raw<=1.;info[k+'_5']=raw<=5.
        if k=='Null':info['virtual_K']=raw
        print('DELTA44C',n,k,total,int((raw<=5).sum()),round(time.monotonic()-t,1),flush=True)
    info['source_K']=coverage['source'];info['zone']=label
    info['stlIndex']=np.where(keep)[0].astype('i4')
    for k in arms:
        for zone,z in [('all',np.ones(len(gt),bool)),('blocked',label==2),('seen',label>=4)]:
            base=info['Null_5'];good=info[k+'_5'];old=info['source_K']<=5
            count=lambda a:int((z&a).sum())
            rows.append(dict(scan=n,arm=k,zone=zone,n=int(z.sum()),k5=count(base),hit5=count(good),
                   repair=count(good&~base),loss=count(base&~good),absent_source=count(good&~base&~old),
                   k1=count(info['Null_1']),hit1=count(info[k+'_1'])))
    rec.table(d/'raw.csv',rows);rk.pack(d/'membership.npz',**info)
    sig=L.digest(info);assert sig==L.digest(rk.arr(d/'membership.npz'))
    rec.seal(d,ident,[d/f for f in ['request.json','raw.csv','membership.npz']],digest=sig,groups=part,seconds=time.monotonic()-t,
        peak=torch.cuda.max_memory_allocated(),kernel=e.key)
    rec.verify(d,ident)
    print('SEALREF44C',n,rec.sha(d/'verified.json'),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='scan1')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    a=p.parse_args();R.setup()
    with torch.no_grad():
        for n in a.scan:measure(n,a.tag);gc.collect();torch.cuda.empty_cache()
