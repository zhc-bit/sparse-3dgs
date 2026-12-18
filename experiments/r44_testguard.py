"""CPU test of locked ray selection and atomic exclusions."""
import numpy as np
from . import r44_guard as G,r44_testlayer as T
from .r44_guard import L
def run():
    s=L.start(T.fixture(90,1))
    rng=np.random.default_rng(440219)
    cases=0
    for j in range(200):
        ids=rng.integers(0,90,(8,12));ids[0]=np.arange(12)
        stable=rng.random(90)<.5;stable[1]=True;stable[2]=False
        a=dict(id=ids,z=np.full(ids.shape,.85,'f4'),alpha=np.full(ids.shape,.9,'f4'),
            rgb=np.zeros((*ids.shape,3),'f4'))
        b={k:v.copy() for k,v in a.items()}
        b['z'][0,1]=np.nextafter(np.float32(.85),np.float32(1))
        b['id'][0,2]=4
        b['rgb'][1,:,1]=np.float32(.01);b['rgb'][2,:,1]=np.nextafter(np.float32(.01),np.float32(1))
        b['alpha'][3,:]=.799
        b['id'][4,:]=-1;b['z'][4,:]=0.
        b['id'][5,:]=(ids[5]+1)%90
        k=a['id'][6].copy();a['id'][6]=-1;b['id'][6]=-1;a['z'][6]=0.;b['z'][6]=-0.
        a['alpha'][6]=b['alpha'][6]=.2
        b['rgb'][7,:,0]=.009*idx if (idx:=j%3) else 0.
        for full in (False,True):
            bad,r=G.mask(a,b,s,s,stable,full)
            truth=np.zeros_like(ids,dtype=bool)
            for y,x in np.ndindex(ids.shape):
                i=ids[y,x];locked=i>=0 and stable[i]
                fail=y in [2,3,4,6] or (y==0 and x==1) or (y==7 and idx==2)
                truth[y,x]=(fail and (full or locked)) or (locked and y==5)
            assert np.array_equal(bad,truth)
            cases+=1
    tasks=np.array([11,11,17,12,17]);ops=np.arange(len(tasks))+5
    for e in [L.split(s,ops,tasks,'Area'),L.append(s,{k:x[ops] for k,x in s.field.items()},tasks,ops),
          L.append(s,{k:x[ops] for k,x in s.field.items()},tasks,hidden=True)]:
        for drop in ([],[11],[11,17],[12,17,11]):
            ts,owner,child=G.active(s,e,drop)
            state,stats=L.apply(s,e,drop)
            assert stats['accepted']==sum(m not in drop for m in tasks)
            for i,j in enumerate(ops):
                if tasks[i] in drop or e.kind!=L.REPLACE:assert owner[j]==-1
                else:assert ts[owner[j]]==tasks[i]
            for i,k in enumerate(child):
                assert ts[owner[90+i]]==tasks[k//(2 if e.kind==L.REPLACE else 1)]
                p=np.flatnonzero(state.ids['uid']==90+k)
                assert len(p)==1 and state.ids['task'][p[0]]==ts[owner[90+i]]
            if len(drop)==3:assert state is s
            cases+=1
    v=np.array([1,0,1],bool)
    for a,n,j,t,want in ((v,1,0,'unattributed',3),(v,0,1,'remove',2),(v,0,2,'limit',3),
                         (~(v|~v),0,2,'pass',0),(v|~v,0,1,'all-implicated',3)):
        q,word=G.decide(a,3,n,j,3);assert q.sum()==want and word==t;cases+=1
    print('GUARD_CPU44',cases,'mask_cases',400,'pixel_checks',400*8*12)
if __name__=='__main__':run()
