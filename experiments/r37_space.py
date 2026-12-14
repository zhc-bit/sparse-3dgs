"""R37F. Reserve explicit 3-D support in addition to virtual optical opportunities.
Fit stage: no target camera, scan, mask, or query image is accessible here.
"""
from .r37_commit import *
from scipy.spatial import cKDTree

FUSION=['Random','Pivot','Space','Fill','Short','Far','Score','Grid','Offset','ShareGrid']
def order37f(x,tie,score,ids,grid,offset):
    sub=np.lexsort((tie[ids],-score))
    if not grid:return ids[sub]
    # Round robin at the voxel level, ranked within each wave by the same score.
    pts=x[ids[sub]]
    coord=np.floor(pts/4.+offset).astype('i4')
    _,inv=np.unique(coord,axis=0,return_inverse=True)
    ix=np.argsort(inv,kind='stable')
    start=np.r_[True,np.diff(inv[ix])!=0];r=np.arange(len(sub))
    rank=np.empty(len(sub),dtype='i4')
    rank[ix]=r-np.maximum.accumulate(np.where(start,r,0))
    return ids[sub[np.argsort(rank,kind='stable')]]

def support37f(x,parent,rule,ids,tie,length,count):
    rest=np.ones(len(x),bool);rest[ids]=False
    rem=np.flatnonzero(rest);k=count-len(ids)
    assert 0<k<=len(rem)
    S=np.concatenate([parent,x[ids]],axis=0)
    d=cKDTree(S).query(x[rem],k=1,workers=2)[0]
    score=np.minimum(d/5.,1.)/(1.+length[rem]/6.)
    assert np.isfinite(score).all()
    out={};rows=[]
    for lab in rule:
        w=score
        if lab=='Far':w=d
        elif lab=='Short':w=-length[rem]
        elif lab=='Fill':w=np.zeros_like(d)
        use=lab in ('Space','Grid','Offset','ShareGrid')
        ix=order37f(x,tie,w,rem,use,.5 if lab=='Offset' else 0.)[:k]
        out[lab]=np.sort(np.r_[ids,ix])
        v=np.searchsorted(rem,ix)
        assert np.array_equal(rem[v],ix)
        rows.append(dict(arm=lab,initial=len(ids),free=k,gap_mean=float(d[v].mean()),
            far5=int((d[v]>=5.).sum()),length=float(length[ix].mean()),quality=float(score[v].mean()),
            cells=len(np.unique(np.floor(x[ix]/4.),axis=0))))
    return out,rows
def selected37f(n,M,L,ann,a):
    N=len(L[0]);count=3*H*W//40
    orig=choose37(n,a,count);out={k:orig[k] for k in ['Random','Pivot']}
    tie=np.random.default_rng(370100+n).permutation(N);rows=[]
    parent=cpu35(M['parent']['base'][0]).astype(float)*1000.
    x=cpu35(L[0]).astype(float)*1000.;length=cpu35(ann['length']).astype(float)
    for basis,rules in [(None,['Space']),('Pivot',['Fill','Short','Far','Score','Grid','Offset']),('Share',['ShareGrid'])]:
        ids=np.zeros(0,'i8')
        if basis:
            y=a[basis];m=min(3*count//4,int((y>0.).sum()))
            ids=np.lexsort((tie,-y))[:m]
            assert np.isin(ids,orig[basis]).all()
        z,q=support37f(x,parent,rules,ids,tie,length,count)
        out.update(z)
        rows.extend(dict(scan=n,basis=str(basis),**v) for v in q)
    assert list(out)==FUSION
    for label,ix in out.items():
        assert len(ix)==count and (np.diff(ix)>0).all()
    return out,rows
@torch.no_grad()
def create(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved37(n,tag,lock,['Parent']+FUSION):return
    q=receipt37(n,src)[1]
    assert q['lock']==freeze37([pool37(ns),trunk36(ns)],ns)
    assert q['code']==io.sha(Path(r37_game.__file__)) and q['type']=='estimate'
    w,M,L,ann=candidates37(n,ns);a=get37(n,src,'score')
    assert np.array_equal(cpu35(ann['id']),a['id'])
    selected,rows=selected37f(n,M,L,ann,a)
    table(out37(n,tag)/'spatial.csv',rows)
    print('BUDGET',n,rows,flush=True)
    extra=dict(scoring=q['code'],preparation=time.monotonic()-tic)
    commit37(n,ns,tag,src,lock,40,w,M,L,ann,selected,tic,extra,__file__)
if __name__=='__main__':
    a,ns=args37(['src'])
    lock=freeze37([a.src,pool37(ns)],ns)
    for n in a.scan:create(n,ns,a.src,a.out,lock)
