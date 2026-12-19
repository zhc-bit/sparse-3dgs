"""Source-only task assignment. Distinct projected cells first, distinct physical cells second.
The greedy rule has no optimality guarantee under exclusions or center separation.
"""
import heapq
import numpy as np
GRID=4
HEIGHT=504
WIDTH=672
TOTAL=72*(HEIGHT//GRID)*(WIDTH//GRID)

def bins(x,y,j):
    assert 0<=j<72 and (x>=0).all() and (y>=0).all() and (x<WIDTH).all() and (y<HEIGHT).all()
    return (j*(HEIGHT//GRID)+y//GRID)*(WIDTH//GRID)+x//GRID

def tokens(data,proj,front):
    """Centers are the original 2 mm representatives. Radius includes optical extent."""
    x=data['x'].astype('f8');k=data['kind'];ids=data['id'];r=data['radius']
    visible=data['visible'];count=visible.sum(0,dtype='i8')
    assert proj.shape==(len(x),72) and np.array_equal((proj>=0).T,visible)
    assert (proj[proj>=0]<TOTAL).all()
    ok=data['legal']&(r<front.RADIUS)
    active=ok&(k!=2)&(count>0)
    a=np.flatnonzero(active)
    order=a[np.lexsort((a,k[a],ids[a],-count[a]))]
    _,first,cell=np.unique(front.cells(x[order]),axis=0,return_index=True,return_inverse=True)
    rep=order[first]
    physical=np.full(len(x),-1,'i4');physical[order]=cell.ravel()
    assert (physical[active]>=0).all()
    return active,physical,rep

def lazy(candidates,item,blocked,accept,ids,kinds,cap,physical_max):
    """Exact lexicographic lazy greedy. Both marginal gains can only decrease."""
    seen=np.zeros(TOTAL,bool);s3=np.zeros(physical_max+1,bool)
    queue=[]
    for i in candidates:
        i=int(i)
        u,v=item(i)
        if len(u):queue.append((-len(u),-len(v),int(ids[i]),int(kinds[i]),i))
    heapq.heapify(queue)
    result=[]
    while queue and len(result)<cap:
        old=heapq.heappop(queue);i=old[-1]
        if blocked(i):continue
        ray,cell=item(i)
        gain=len(ray)-int(np.count_nonzero(seen[ray]))
        if not gain:continue
        physical=len(cell)-int(np.count_nonzero(s3[cell]))
        updated=(-gain,-physical,*old[2:])
        assert updated>=old
        if queue and updated>queue[0]:
            heapq.heappush(queue,updated);continue
        seen[ray]=True;s3[cell]=True;accept(i)
        result.append((i,gain,physical))
    assert sum(t[1] for t in result)==seen.sum() and sum(t[2] for t in result)==s3.sum()
    return np.asarray(result,dtype='i8').reshape(-1,3)

def centers(data,pixels,active,physical,rep,f,tree=None):
    if tree is None:from scipy.spatial import cKDTree as tree
    x=data['x'].astype('f8');rad=data['radius'];ok=data['legal']&(rad<f.RADIUS)
    sites=np.flatnonzero(ok);owner=tree(x[sites]);rep_tree=tree(x[rep])
    groups={};members={}
    for j in rep:
        pool=sites[np.asarray(owner.query_ball_point(x[j],f.RADIUS),'i8')]
        a=pool[np.linalg.norm(x[pool]-x[j],axis=1)+rad[pool]<=f.RADIUS]
        a=np.sort(a);b=a[active[a]]
        assert j in b
        rays=pixels[b]
        groups[int(j)]=(np.unique(rays[rays>=0]),np.unique(physical[b]))
        members[int(j)]=a
    forbidden=np.zeros(len(x),bool)
    def commit(j):
        near=rep[np.asarray(rep_tree.query_ball_point(x[j],2*f.RADIUS),'i8')]
        forbidden[near[np.linalg.norm(x[near]-x[j],axis=1)<2*f.RADIUS]]=True
    run=lazy(rep,groups.__getitem__,forbidden.__getitem__,commit,data['id'],data['kind'],f.MAXTASK,int(physical.max()))
    task=np.full(len(x),-1,'i4')
    for t,(j,*_) in enumerate(run):
        assert (task[members[j]]<0).all()
        task[members[j]]=t
    return task,run[:,0].copy(),run

def distribute(data,pixels,active,physical,task,cap):
    ids=data['id'];k=data['kind'];book=set()
    def item(i):
        row=pixels[i]
        return row[row>=0],physical[i:i+1]
    def take(i):book.add(int(ids[i]))
    z=lazy(np.flatnonzero((task>=0)&active),item,lambda i:int(ids[i]) in book,take,ids,k,cap,int(physical.max()))
    assert len(z)==len(book) and (z[:,1]>0).all()
    return z

def baseline_order(data):
    """Reconstruct the registered task round-robin, without access to any scores."""
    ids=data['id'];k=data['kind'];tasks=data['task'];n=data['visible'].sum(0,dtype='i8')
    by=[[] for _ in data['centres']]
    for i in np.lexsort((ids,k,-n)):
        if tasks[i]>=0 and k[i]!=2 and n[i]:by[tasks[i]].append(i)
    for w in by:w.reverse()
    order=[];seen=set();count=int(data['chosen'].sum())
    while any(by) and len(order)<count:
        for w in by:
            while w:
                i=w.pop()
                if ids[i] in seen:continue
                seen.add(ids[i]);order.append(int(i));break
            if len(order)>=count:break
    assert sorted(order)==np.flatnonzero(data['chosen']).tolist()
    return np.array(order,'i8')

def size(ix,proj,physical):
    v=proj[ix]
    return dict(surfels=len(ix),rays=len(np.unique(v[v>=0])),cells=len(np.unique(physical[ix])),
                total=int((v>=0).sum()))
def stats(data,proj,physical,chosen,ranking,base,f):
    n=len(ranking);assert n==int(chosen.sum()) and (chosen[ranking[:,0]]).all()
    own=size(ranking[:,0],proj,physical);length=min(len(base),n)
    assert (own['rays'],own['cells'])==tuple(ranking[:,1:].sum(0))
    out={**own,'matched':size(ranking[:length,0],proj,physical),'base':size(base[:length],proj,physical)}
    assert n<=f.CAP and not (chosen&(data['kind']==2)).any()
    return out
