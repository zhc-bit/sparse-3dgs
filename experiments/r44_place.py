"""R44A. Fixed source-supported placement with an explicit old surface.
Distances are in metres except for disclosure columns with _mm or _mm2.
A row in the candidate pool means replacing exactly one parent by two children.
"""
import math
import numpy as np
from . import r44_layer as L,r44_probe as P
BUDGET=(10160,25401,50803)
NAMES=('Random','Gradient','Residual','Gap','Append','VotedRandom','AppendGrid','Gain','Signed','SignedGrid')
GRID=.004
def children(field,rows,rate):
    # Geometry only. Independent of alpha and the two colour parameterizations.
    assert 0<rate<=.5
    M=L.frames(field['quat'][rows]);s=field['scale'][rows].astype(float)
    j=np.arange(len(rows));longest=s.argmax(1)
    x=field['xyz'][rows].astype(float)
    delta=rate*M[j,:,longest]*s[j,longest,None]
    return np.stack([x-delta,x+delta],axis=1).astype('f4')
def classify(pts,v,z):
    assert z.shape==(v.height,v.width)
    uv,d=P.project(pts.reshape(-1,3),v.k,v.e)
    u,y=np.floor(uv+.5).astype('i8').T;h,w=z.shape
    field=(d>.01)&(u>=0)&(u<w)&(y>=0)&(y<h)
    ref=z[y.clip(0,h-1),u.clip(0,w-1)]
    known=field&(ref>.01)
    gap=(d-ref)
    return tuple(x.reshape(len(pts),2) for x in (known,known&(abs(gap)<=.003),known&(gap<-.005)))
def support(S,part,rows,rate=.5):
    assert np.array_equal([v.source for v in S.work],P.VIEW)
    assert len(S.Z)==3 and np.all(part['tangent'][rows])
    pts=children(S.s.field,rows,rate)
    both=[];clear=[];seen=[]
    for j,(v,z) in enumerate(zip(S.work,S.Z)):
        exists,same,near=classify(pts,v,z)
        both.append(same.all(1)&part['flat'][j,rows])
        clear.append(near.any(1));seen.append(exists.sum(1))
    count=np.stack(both).sum(0);conflict=np.stack(clear).any(0)
    return dict(paired=count.astype('i1'),child_free=conflict,
        checks=np.stack(seen).sum(0).astype('i1'),keep=(count>0)&~conflict)
def pool(S,part):
    rows=np.flatnonzero(part['tangent'])
    assert len(rows)>0 and part['eligible'][rows].all()
    assert not part['stable2'][rows].any() and not part['conflict'][rows].any()
    r=support(S,part,rows)
    k=r['keep']
    summary=dict(tangent=len(rows),both=int((r['paired']>0).sum()),conflict=int(r['child_free'].sum()),
          support=int(k.sum()),multi=int((k&(r['paired']>1)).sum()),all3=int((k&(r['paired']==3)).sum()))
    return rows[k],dict(input=rows,**r),summary
def partition(x):
    q=np.floor(x.astype('f8')/GRID).astype('i8')
    bins,labels=np.unique(q,axis=0,return_inverse=True)
    labels=labels.reshape(-1)
    assert (bins[labels]==q).all() and labels.shape==(len(x),)
    return labels
def sort(tie,score,vox=None):
    # Match R37F: stable score order followed by breadth-first passes over bins.
    tie=np.asarray(tie);score=np.asarray(score)
    assert tie.ndim==1 and tie.shape==score.shape and np.isfinite(score).all()
    order=np.lexsort((tie,-score.astype(float)))
    if vox is None:return order
    if not len(tie):return order
    assert len(vox)==len(tie)
    v=vox[order];perm=np.argsort(v,kind='stable')
    k=np.arange(len(order))
    reset=np.r_[True,v[perm][1:]!=v[perm][:-1]]
    rank=np.empty(len(v),'i8')
    rank[perm]=k-np.maximum.accumulate(np.where(reset,k,0))
    return order[np.argsort(rank,kind='stable')]
def placement(n,field,part,ids,tally):
    assert len(ids)>0 and np.unique(ids).size==len(ids) and np.all(part['eligible'][ids])
    assert tally.shape==(3,len(ids)) and tally.dtype.kind in 'iu' and not (tally<0).any()
    src=lambda v:part[v][:,ids].astype('f8').sum(0)
    mass=src('weight');assert (mass>0).all()
    residual=src('error')
    add,gain,loss=tally.astype('i8')/16.
    width=field['scale'][ids].astype('f8')*1000.
    size=math.pi*np.prod(width,1)
    pts=field['xyz'][ids]
    bins=partition(pts)
    tie=np.random.default_rng(370100+n).permutation(len(ids))
    score=dict(Random=np.zeros(len(ids)),Gradient=src('gradient'),Residual=residual,Gap=src('gap'),
       Append=add,VotedRandom=(add>0).astype('i4'),AppendGrid=add,Gain=gain,
       Signed=gain-loss,SignedGrid=gain-loss)
    assert tuple(score)==NAMES
    ranking={k:sort(tie,v,bins if k.endswith('Grid') else None) for k,v in score.items()}
    shortlist=ranking['Signed']
    ranking['PositiveOnly']=shortlist[score['Signed'][shortlist]>0]
    info=dict(parent=ids,weight=mass,normalized=residual/mass,voxel=bins,loss=loss,
       size_mm2=size,long_mm=width.max(1),tie=tie,**score)
    return info,ranking
def prefix(order,cap):
    assert isinstance(cap,int) and cap>0 and order.ndim==1
    use=order[:cap]
    assert len(use)==len(np.unique(use))
    return use
def area(info,ix):
    if not len(ix):return dict(cells=0,area_mm2=0.,proxy_mm2=0.)
    v=info['voxel'][ix];a=info['size_mm2'][ix]
    n=int(v.max())+1;upper=np.zeros(n)
    np.maximum.at(upper,v,a)
    return dict(cells=int((upper>0).sum()),area_mm2=float(a.sum()),proxy_mm2=float(upper.sum()))
def disclosure(info,ranking,budgets=BUDGET):
    result=[];shared=[]
    for budget in budgets:
        selections={k:prefix(t,budget) for k,t in ranking.items()}
        for k,ix in selections.items():
            signed=info['Signed'][ix];old=info['Append'][ix]
            q=dict(budget=budget,method=k,n=len(ix),append_nonzero=int((old>0).sum()),
                positive=int((signed>0).sum()),negative=int((signed<0).sum()),zero=int((signed==0).sum()),
                **area(info,ix))
            assert q['positive']+q['negative']+q['zero']==q['n']
            for name in ('Append','Gain','loss','Signed','Gradient','Residual','Gap','weight'):
                q['sum_'+name]=float(info[name][ix].sum())
            assert abs(q['sum_Signed']-(q['sum_Gain']-q['sum_loss']))<1.e-6
            result.append(q)
            for key,j in selections.items():
                overlap=len(np.intersect1d(ix,j,assume_unique=True))
                shared.append(dict(budget=budget,method=k,other=key,n=len(ix),m=len(j),shared=overlap))
    return result,shared
