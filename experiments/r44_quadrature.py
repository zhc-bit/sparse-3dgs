"""Independent, arm-invariant scanner quadrature and calibrated native-visibility masks."""
import argparse,time,gc
import numpy as np
import cv2,torch
from scipy.spatial import cKDTree
from . import r44_scanbank as F
from .r44_scanbank import R,rec,rk,L,N,geo
PINS={"24":"fd3ab3c7e6d5b49255825994aa9be5ea8855961d35bdc5427130f74bbd98e5f4","37":"c545494e30dbd655f2cdc5bc1650db4d5c71e1b8d60316d75785689a9c9f8748","40":"b3ea8134d4167347f4a7b09128a44d63dc59afa13a8cf21497956edd2063f42e","106":"50633bbfc2aa4966239459260b74a27272a910169881900991c1b2495313d506"}

def folder(n,tag='density1'):
    return R.location(n,tag,'44C-density')
def scanned(n):
    d=F.area_dir(n)
    rec.match(d/'verified.json',PINS[str(n)])
    m=rec.verify(d);raw=rk.arr(d/'membership.npz');assert m['digest']==L.digest(raw)
    stl,keep,obs,proof=F.read(n)
    assert proof==m['request']['reference'] and np.array_equal(raw['stlIndex'],np.flatnonzero(keep))
    return stl,stl[keep],raw,m
def angles(n,gt,index,start):
    root=N.target(rec.DEV)
    assert N.ready(rec.DEV)==rec.read(root/'eligibility.json')
    views,proof,_,key=N.bank34(n,rec.DEV,root)
    assert key==index['request']['proof']
    views=[v for v in views if v[0] in N.COMMON]
    assert sorted(v[0] for v in views)==list(N.COMMON)
    T=lambda a:torch.as_tensor(a,device='cuda',dtype=torch.float64)
    counts={k:torch.zeros(len(gt),device='cuda',dtype=torch.int32) for k in ['valid','strict']}
    rows=[];G=T(gt)
    for v,K,E,_,y,sets in views:
        k,e=T(K),T(E);mask=sets['fg'][0]&(y>0)
        assert mask.shape==y.shape==(1200,1600)
        bit=1<<N.COMMON.index(v)
        good1=good2=0
        for i in range(0,len(gt),180000):
            sl=slice(i,i+180000)
            xyz=G[sl]@e[:3,:3].T+e[:3,3]*1000
            d=xyz[:,2];uv=(xyz@k.T)[:,:2]/d[:,None].clamp_min(.01)
            inside=(uv.amin(1)>=0)&(uv[:,0]<1599)&(uv[:,1]<1199)&(d>0)
            j,h=uv.round().long().T;j=j.clamp(0,1599);h=h.clamp(0,1199)
            ok=inside&mask[h,j]&((y[h,j]-d).abs()<=5.)
            j,h=uv.floor().long().T;j=j.clamp(0,1598);h=h.clamp(0,1198)
            q=torch.stack([y[h,j],y[h+1,j],y[h,j+1],y[h+1,j+1]])
            strict=ok&mask[h,j]&mask[h+1,j]&mask[h,j+1]&mask[h+1,j+1]&((q.amax(0)-q.amin(0))<=6.)
            counts['valid'][sl]+=ok.int()*bit
            counts['strict'][sl]+=strict.int()*bit
            good1+=int(ok.sum());good2+=int(strict.sum())
        rows.append(dict(scan=n,camera=v,total=len(gt),valid=good1,strict=good2))
        if len(rows)%7==0:print('VIS44C',n,len(rows),round(time.monotonic()-start,1),flush=True)
    out={k:R.sh.numpy(t) for k,t in counts.items()}
    assert not (out['strict']&~out['valid']).any()
    return rows,out
def weights(n,stl,gt,start):
    # Use the full scanner cloud for neighbourhoods, then score above the DTU plane.
    tree=cKDTree(stl,leafsize=24)
    j=0;chunks=[]
    for i in range(0,len(gt),100000):
        x=gt[i:i+100000];d,ix=tree.query(x,k=17,workers=2)
        assert d[:,0].max()<1.e-8 and np.isfinite(d).all()
        # Radius is set by the 16th non-self point. Keep raw attributes for sensitivity audits.
        a=torch.as_tensor(stl[ix]-x[:,None],dtype=torch.float64,device='cuda')
        a-=a.mean(1,keepdim=True)
        cov=a.transpose(1,2)@a/17.
        c=R.sh.numpy(cov)
        ev=np.linalg.eigvalsh(c)
        assert ev[:,0].min()>-1.e-7
        flat=ev[:,0].clip(0)/np.maximum(ev[:,1],1.e-12)
        aspect=ev[:,1]/np.maximum(ev[:,2],1.e-12)
        r=d[:,-1];ok=(r>.01)&(r<=2.5)&(flat<=.25)&(aspect>=.1)
        w=np.pi*r**2/16.
        chunks.append(dict(r16=r.astype('f4'),flat=flat.astype('f4'),aspect=aspect.astype('f4'),usable=ok,area=np.where(ok,w,0.)))
        j+=1
        if j%10==0:print('QUAD44C',n,i+len(x),round(time.monotonic()-start,1),flush=True)
    return {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
@torch.no_grad()
def produce(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    d=folder(n,tag);stl,gt,m,q=scanned(n)
    anchor=N.sub.book_read('anchor');scene=anchor['scenes'][str(n)]
    p,index=N.read_parent(n,'K',scene['base'])
    req=dict(scan=n,tag=tag,reference=PINS[str(n)],cameras=list(N.COMMON),
        sources=q['request']['source'],proof=index['request']['proof'],
        rule=dict(k=16,r_min=.01,r_max=2.5,flat=.25,aspect=.1),**R.meta(__file__,F.__file__,N.__file__,geo.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    rows,t=angles(n,gt,index,start)
    t.update(weights(n,stl,gt,start))
    area=t['area'];v=t['valid'];s=t['strict'];z=m['zone']
    t['dual']=(s&(s-1))!=0
    assert np.isfinite(area).all() and np.all(t['usable']==(area>0))
    out=[]
    for name,sel in [('all',z>=0),('blocked',z==2),('seen',z>=4)]:
        v0=sel&t['usable'];e0=(m['source_K']>5)&~m['Null_5']
        total=lambda b:float(area[sel&b].sum())
        a=dict(scan=n,zone=name,points=int(sel.sum()),usable=int(v0.sum()),surface=total(v0),valid=total(v>0),
          strict=total(s>0),dual=total(t['dual']),unrepresented=total(e0),visibleGap=total((s>0)&e0))
        out.append(a);print('QUADROW44C',a,flush=True)
    rk.pack(d/'density.npz',**t);sig=L.digest(t)
    assert sig==L.digest(rk.arr(d/'density.npz'))
    rec.table(d/'cameras.csv',rows);rec.table(d/'summary.csv',out)
    rec.seal(d,req,[d/f for f in ['request.json','summary.csv','cameras.csv','density.npz']],digest=sig,
        seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('DENSITY44C',n,rec.sha(d/'verified.json'),round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='density1')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    a=p.parse_args();R.setup();cv2.setNumThreads(1)
    for n in a.scan:produce(n,a.tag);gc.collect();torch.cuda.empty_cache()
