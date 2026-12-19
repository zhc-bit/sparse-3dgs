"""Round44 delta regressions with deliberately shifted row numbers. CPU only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from . import r44_testlayer as Q,r44_actions as C
from .r44_actions import A,P,T,L
def attempts(base,mode,grow,folder,scenario):
    rng=np.random.default_rng(436)
    cap=10160
    ids=rng.permutation(len(base.ids['uid']))[:cap]
    valid=rng.random(cap)<.94
    if scenario==2:valid[5080:]=False
    q=C.Proposal(ids,rng.integers(0,2,cap),valid,np.zeros(cap),mode,grow,cap)
    reports=[];prior=base;net=0
    assert q.digest()==L.digest(q.items())
    for j in (0,1):
        block=q.batch(j);assert len(block.parents)==5080
        e=C.construct(prior,block);drop=[];sha=None
        if e is not None:
            d=folder/f'batch{j}';d.mkdir()
            sha=L.save_edit(d/'edit.npz',e)
            assert np.array_equal(e.tasks,prior.ids['uid'][e.rows])
            ids,t=C.children(prior,e,())
            w=np.ones((6,len(ids)),'f4');w[:,2::7]=0.
            invisible=C.invisible(e,(),w)
            assert set(invisible)==set(t[np.arange(2,len(ids),7)//C.multiplicity(e)])
            drop=list(map(int,invisible))
            if scenario==1 and j==0:drop=list(map(int,t))
            if scenario==3 and j==1:drop=list(map(int,t))
            ids,t=C.children(prior,e,drop)
            assert not len(C.invisible(e,drop,np.ones((6,len(ids)))))
        after,stats=C.edits(prior,e,drop)
        net+=stats['net']
        if e is not None and len(ids):
            actual=T.lookup(after,ids)
            assert np.array_equal(after.ids['task'][actual],np.repeat(t,C.multiplicity(e)))
        reports.append(dict(before=prior.fingerprint,after=after.fingerprint,batch=j,edit=sha,
                             stats=stats,dropped=drop))
        prior=after
    again=C.resolve(folder,base,reports)
    assert C.account(base,again)['net']==net
    assert C.account(base,prior)==C.account(base,again)
    Q.bitwise(prior.field,again.field);Q.bitwise(prior.ids,again.ids)

def test_edge():
    X=SimpleNamespace();f=Q.fixture(150,1)
    k=np.array([[80.,0,32],[0.,80,32],[0.,0.,1.]])
    X.work=[P.View(f'work-{i}',k,np.eye(4),64,64,'source',i) for i in P.VIEW]
    X.s=L.start(f);Y=np.arange(64,dtype='u1')[None,:]
    X.rgb=np.stack([np.broadcast_to(Y[...,None],(64,64,3)) for i in X.work])
    part={'kind':np.full((3,150),P.SAME),'error':np.ones((3,150))}
    y=C.edge(X,part,np.arange(150))
    np.testing.assert_allclose(y,3/255.)
    part['kind'][0,0]=P.BEHIND
    assert abs(C.edge(X,part,np.arange(150))[0]-2/255.)<1.e-10

if __name__=='__main__':
    test_edge()
    for name in C.NAMES:
        method,mode,grow=C.parts(name)
        assert method in C.POOL and mode in L.MODES and grow==(name=='SignedGrow')
    count=0
    for deg in (0,1,2,3):
        base=L.start(Q.fixture(11000,deg))
        for key in ('Signed',*C.SHAPES,*C.EXTRA):
            _,mode,grow=C.parts(key)
            with TemporaryDirectory() as p:attempts(base,mode,grow,Path(p),deg)
            count+=1
    print('CPU_ACTIONS44',count,len(C.NAMES),T.budgets(25401),T.budgets(50803))
