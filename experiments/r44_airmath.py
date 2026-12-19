"""Geometry of R44F1. Keep occupancy candidates separate from observed surface labels."""
import numpy as np
from scipy.spatial import cKDTree
def cells(x,size):
    return np.floor(np.asarray(x,dtype='f8')/size).astype('i8')
def centres(x,rays,blocks,free,orig,candidate):
    assert orig.shape==(24,3) and blocks.shape==(len(x),2)
    assert free.ndim==1 and rays.shape==free.shape==(len(x),)
    assert (free>=2).all() and np.all((blocks>=0).any(1))
    xyz=x.astype('f8')
    unique=np.unique(cells(x,.002),axis=0,return_index=True)[1]
    coarse=unique[np.unique(cells(x[unique],.004),axis=0,return_index=True)[1]]
    pool=np.concatenate([xyz[coarse],orig.astype('f8')])
    dist=cKDTree(candidate.astype('f8')).query(pool,workers=2)[0]*1000.
    assert np.isfinite(dist).all()
    tree=cKDTree(xyz[unique])
    def compute(ids):
        ids=unique[np.asarray(ids,dtype='i8')]
        nr=len(np.unique(rays[ids]));bk=blocks[ids];m0,m1=[len(np.unique(v[v>=0])) for v in bk.T]
        return (nr,m0+m1,len(ids),int(free[ids].sum()),m0,m1)
    score=[]
    for start in range(0,len(pool),256):
        group=tree.query_ball_point(pool[start:start+256],.014,workers=2)
        score.extend(compute(q) for q in group)
    order=sorted(range(len(pool)),key=lambda i:(*[-v for v in score[i][:4]],i))
    taken=[]
    for i in order:
        if taken and np.any(np.linalg.norm(pool[taken]-pool[i],axis=1)<.030):continue
        taken.append(i)
        if len(taken)==24:break
    assert len(taken)>0
    rows=[];summary=[]
    for label,ids in [('E2',list(range(len(coarse),len(pool)))),('Volume',taken)]:
        seen=[];lines=[]
        for j,i in enumerate(ids):
            ix=unique[tree.query_ball_point(pool[i],.014)]
            nr,m,count,views,left,right=score[i]
            assert len(ix)==count
            if len(ix):assert np.linalg.norm(xyz[ix]-pool[i],axis=1).max()<=.0140000001
            seen.append(ix)
            lines.append(dict(group=label,task=j,centre=i,x=pool[i,0],y=pool[i,1],z=pool[i,2],
                reused=int(i>=len(coarse)),rays=nr,blocks=m,cells=count,virtual=views,left=left,right=right,
                nearest_mm=dist[i],outside5=int(dist[i]>5.),qualified=int(nr>=4 and m>=4)))
        whole=np.concatenate(seen)
        assert len(np.unique(whole))==len(whole)
        grouped=dict(group=label,tasks=len(ids),distinct=len(np.unique(rays[whole])),
                     blocks_union=sum(len(np.unique(v[v>=0])) for v in blocks[whole].T))
        for col in ('cells','rays','blocks','virtual','left','right','reused','qualified','outside5'):
            grouped[col]=sum(item[col] for item in lines)
        rows+=lines;summary.append(grouped)
    if len(taken)>1:assert cKDTree(pool[taken]).query(pool[taken],k=2)[0][:,1].min()>=.030
    report=dict(unique=unique,coarse=coarse,pool=pool,counts=np.array(score,dtype='i8'),take=np.array(taken,'i8'),
                xyz=pool[taken],nearest=dist)
    return rows,summary,report
def validate():
    orig=np.zeros((24,3));orig[:,0]=np.arange(24)*.034
    def rank(x,r,b):
        return centres(x,r,b,np.full(len(r),2),orig,orig)
    e=np.empty
    _,s,a=rank(e((0,3)),e(0,int),e((0,2),int))
    assert np.array_equal(a['xyz'],orig) and s[1]['distinct']==0
    x=np.tile([.2,.15,.7],(20,1));x[:,2]+=np.arange(20)*.0021
    ids=np.arange(20);b=np.stack([ids,np.full(20,-1)],1)
    _,c,g=rank(x,ids,b);_,z,_=rank(x,np.zeros(20,int),b)
    assert c[0]['distinct']==0 and c[1]['qualified']>0 and z[1]['qualified']==0 and z[1]['distinct']==1
    assert c[1]['outside5']>0
    _,u,j=rank(np.repeat(x,2,0),np.repeat(ids,2),np.repeat(b,2,0))
    assert np.array_equal(g['xyz'],j['xyz']) and u==c
if __name__=='__main__':validate();print('SPATIAL_CHECKS_PASSED')
