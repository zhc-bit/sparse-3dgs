"""R44C. Registered source-camera evidence, spatial groups and action IDs.
All quantities are derived from frozen K and calibration alone. A passing
candidate is still a hypothesis. Its existence is not implied by occlusion.
"""
import numpy as np
import torch
NAMES=('inside','hit','behind','smooth','opaque','stable2','stable3')
BANDS=('chart','stable','legal','task','select')
RADIUS=.015
PITCH=.002
MAXTASK=24
CAP=15241

def front(uv,z,render,s2,s3):
    """Return the strongest satisfied condition at all four sensor neighbours."""
    h,w=render['z'].shape
    assert uv.shape==(len(z),2) and min(h,w)>=2
    ix,iy=uv.floor().long().T
    ok=(ix>=0)&(ix<w-1)&(iy>=0)&(iy<h-1)&(z>.2)&torch.isfinite(uv).all(1)&torch.isfinite(z)
    ix=ix.clamp(0,w-2);iy=iy.clamp(0,h-2)
    pix=iy*w+ix
    v=pix[:,None]+pix.new_tensor([0,1,w,w+1])
    ids=render['id'].flatten()[v].long()
    dep=render['z'].flatten()[v]
    op=render['alpha'].flatten()[v]
    hit=(ids>=0).all(1)&(dep.amin(1)>.01)
    margin=z-dep.amax(1);spread=dep.amax(1)-dep.amin(1);opacity=op.amin(1)
    masks=(ok,hit,margin>=.005,spread<=.006,opacity>=.85,s2[ids].all(1),s3[ids].all(1))
    code=torch.stack(masks,0).to(torch.int32).cumprod(0).sum(0).to(torch.uint8)
    return code,torch.where(ok&hit,margin*1000.,-torch.ones_like(z)),spread*1000.,opacity

def cells(points):
    assert points.ndim==2 and points.shape[1]==3 and np.isfinite(points).all()
    return np.floor(points.astype('f8')/PITCH).astype('i8')
def statistics(p):
    if len(p)<3:return [0.,0.,0.]
    q=p-p.mean(0)
    return np.sqrt(np.maximum(np.linalg.eigvalsh(q.T@q/len(p)),0))[::-1].tolist()

def assign(data,tree):
    """Task centres use distinct physical cells and camera directions.
    Separate task spheres. Suppression does not reassign an exterior action.
    """
    X=data['x'].astype('f8')
    m=len(X);nvis=data['visible'].sum(0)
    assert data['visible'].shape==(72,m)
    kinds=data['kind'];row=data['id']
    radius=data['radius'].astype('f8')
    count=int(data.get('cap',CAP));assert 0<count<=CAP
    ok=data['legal']&(radius<RADIUS)
    active=ok&(kinds!=2)&(nvis>0)
    representatives=np.flatnonzero(active)
    centres=[];task=np.full(m,-1,'i4');records=[];chosen=np.zeros(m,bool)
    if len(representatives):
        # One representative per cell. Prefer multiple opportunities, then the original ID.
        ix=representatives[np.lexsort((kinds[representatives],row[representatives],-nvis[representatives].astype('i8')))]
        _,first=np.unique(cells(X[ix]),axis=0,return_index=True)
        rep=ix[first]
        alltree=tree(X[rep]);reach=RADIUS-radius[rep]
        neighbours=alltree.query_ball_point(X[rep],RADIUS)
        ranking=[]
        for j,nn in enumerate(neighbours):
            jj=np.asarray(nn,'i8')
            near=jj[np.linalg.norm(X[rep[jj]]-X[rep[j]],axis=1)<=reach[jj]]
            assert len(near)
            angles=data['visible'][:,rep[near]].any(1)
            dirs=angles.reshape(3,3,8).any((0,1))
            rank=(-len(near),-int(dirs.sum()),-int(angles.sum()),int(row[rep[j]]),int(kinds[rep[j]]),int(rep[j]))
            ranking.append(rank)
        owner=tree(X)
        for negcells,negdirs,negviews,uid,k,j in sorted(ranking):
            if len(centres)>=MAXTASK:break
            if centres and np.min(np.linalg.norm(X[centres]-X[j],axis=1))<2*RADIUS:continue
            ids=np.asarray(owner.query_ball_point(X[j],RADIUS),dtype='i8')
            ids=ids[ok[ids]&(np.linalg.norm(X[ids]-X[j],axis=1)+radius[ids]<=RADIUS)]
            assert j in ids and (task[ids]<0).all()
            t=len(centres);centres.append(j);task[ids]=t
            candidates=ids[kinds[ids]!=2];u=np.unique(row[candidates]);cc=np.unique(cells(X[candidates]),axis=0)
            widths=statistics(cc.astype('f8')*PITCH*1000.)
            # Descriptive source cues only. No inferred truth class.
            records.append(dict(task=t,main=j,parent=uid,kind=k,cx=X[j,0],cy=X[j,1],cz=X[j,2],
                count=len(ids),N=int((kinds[ids]==0).sum()),T=int((kinds[ids]==1).sum()),F=int((kinds[ids]==2).sum()),
                parents=len(u),active=int(active[ids].sum()),unique_cells=len(cc),visible_cells=-negcells,
                azimuths=-negdirs,virtual=-negviews,s1=widths[0],s2=widths[1],s3=widths[2],
                alternatives=int(len(candidates)-len(u)),empty=True))
    # At most one geometry per parent in any concrete action. Competing proposals
    # stay available to the separate selection diagnostic. F is a depth control.
    valid=(task>=0)&(kinds!=2)&(nvis>0)
    grouped=[[] for _ in centres]
    for x in np.lexsort((row,kinds,-nvis.astype('i8'))):
        if valid[x]:grouped[task[x]].append(int(x))
    for w in grouped:w.reverse()
    booked=set()
    while any(grouped) and len(booked)<count:
        for w in grouped:
            while w:
                i=w.pop();r=int(row[i])
                if r in booked:continue
                booked.add(r);chosen[i]=True;break
            if len(booked)>=count:break
    assert len(booked)==int(chosen.sum())<=count
    for t,s in enumerate(records):s.update(allotted=int((chosen&(task==t)).sum()))
    return task,np.array(centres,'i8'),chosen,records

def verify(data,t,idx,sel):
    assert len(t)==len(sel)==len(data['x']) and len(idx)<=MAXTASK
    assert np.array_equal(t[idx],np.arange(len(idx)))
    assert np.array_equal(np.unique(t[t>=0]),np.arange(len(idx)))
    ok=t>=0
    assert data['legal'][ok].all() and ok[sel].all()
    assert not (sel&(data['kind']==2)).any()
    assert len(np.unique(data['id'][sel]))==int(sel.sum())<=CAP
    assert data['visible'][:,sel].any(0).all()
    X=data['x'].astype('f8');C=X[idx]
    if len(idx)>1:
        d=np.linalg.norm(C[:,None]-C[None],axis=-1)
        assert d[np.triu_indices(len(idx),1)].min()>=2*RADIUS
    if ok.any():
        assert (np.linalg.norm(X[ok]-C[t[ok]],axis=-1)+data['radius'][ok]<=RADIUS+1.e-9).all()
    return True

def exclusions(row,task,kind):
    """Pairwise conflicts between depth alternatives, in addition to task choices."""
    ix=np.flatnonzero(task>=0)
    s=ix[np.argsort(row[ix],kind='stable')]
    edges=[]
    for k in (1,2):
        equal=row[s[k:]]==row[s[:-k]]
        a,b=s[:-k][equal],s[k:][equal]
        assert np.all(kind[a]!=kind[b])
        edges.append(np.stack([a,b],1))
    return np.concatenate(edges).astype('i8')
def legal_bands(data):
    out=np.stack([np.ones(len(data['x']),bool),data['strict'],data['legal'],data['task']>=0,data['chosen']])
    assert not (out[1:]&~out[:-1]).any()
    return out
