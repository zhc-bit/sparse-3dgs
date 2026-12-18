"""Reference checker for source-only partitions and stable physical ray identity."""
from pathlib import Path
import numpy as np
import json,argparse
from . import r44_probe as P, r44_layer as L,r44_testlayer as fixture
def check():
    K=np.array([[50.,0.,17.3],[0.,46.,12.7],[0.,0.,1.]])
    e=np.eye(4);h,w=29,35
    z=np.full((h,w),.8);z[2,2]=0
    ref=np.zeros((h,w,3),'u1');ref[8,8]=40
    image=dict(z=z,alpha=(z>.01)*.93,rgb=np.zeros((h,w,3)))
    uv=np.array([[-1,2],[0,0],[2,2],[12,10],[12,10],[12,10],[12,10],[8,8],[3,3],[19,22]])
    d=np.array([.8,.8,.8,.794,.8,.807,.804,.8,.8,-.1])
    x=P.unproject(uv,d,K,e);r=P.assess(x,K,e,image,ref)
    assert r['kind'].tolist()==[P.OUT,P.BORDER,P.MISS,P.FREE,P.SAME,P.BEHIND,P.GRAY,P.SAME,P.SAME,P.OUT]
    assert np.flatnonzero(r['stable']).tolist()==[4] and np.flatnonzero(r['occluded']).tolist()==[5]
    assert not r['flat'][8] and r['flat'][7] and r['residual'][7]>.15
    active=np.ones(len(d),bool);active[8]=False
    result=P.summarize([r,r,r],active)
    assert np.flatnonzero(result['eligible']).tolist()==[7]
    assert np.flatnonzero(result['hidden']).tolist()==[5]
    assert np.flatnonzero(result['stable3']).tolist()==[4]
    assert np.flatnonzero(result['conflict']).tolist()==[3]
    edge=P.assess(x+np.array([0.,0.,.01]),K,e,image,ref)
    state=P.summarize([r,r,edge],active)
    assert state['stable2'][4] and not state['stable3'][4]
    # Check legacy order, then permute the same rows. Identity refers to physical UIDs.
    parent=L.start(fixture.fixture(5,1))
    ids=np.array([[1,3,0],[2,-1,4]],dtype='i4')
    before=dict(id=ids,z=(ids>=0).astype('f4'),alpha=(ids>=0).astype('f4'),rgb=np.zeros((2,3,3),'f4'))
    order=np.array([2,0,4,1,3])
    other=L.state({k:v[order] for k,v in parent.field.items()},{k:v[order] for k,v in parent.ids.items()},5)
    idx=np.where(ids<0,-1,np.argsort(order)[ids])
    after=dict(before,id=idx)
    valid=np.array([True,True,True,False,False])
    assert P.compare(before,after,parent,other,valid,True)['passed']
    offset=before['rgb'].copy();offset[1,2]=.03
    altered=dict(after,rgb=offset)
    assert P.compare(before,altered,parent,other,valid,False)['passed']
    assert not P.compare(before,altered,parent,other,valid,True)['passed']
    assert not P.compare(before,before,parent,other,valid,False)['passed']
    assert fixture.refusal(lambda:P.compare(before,before,parent,other,~np.ones(5,bool),False))
    # Asymmetric principal points, non-square pixels, and arbitrary camera rotation.
    work=np.array([[[634.,0,334.5],[0,657.,242.],[0.,0.,1.]]]*3)
    matched=np.stack([P.resize(k,1552/672) for k in work])
    sensor=np.stack([P.resize(k,1600/672) for k in work]);sensor[:,0,2]+=[1.1,.1,-3.]
    E=np.stack([np.eye(4)]*3);E[:,0,3]=[.06,0,-.07]
    Z=np.full((3,13,14),.765)
    fan=list(P.virtual(work,E,Z));real=list(P.actual(work,matched,sensor,E))
    assert len(real)==12 and len(fan)==72 and sum(v.role=='near' for v in fan)==24
    assert len({v.key for v in real+fan})==84
    rng=np.random.default_rng(43165);maximum=0.
    for c in real+fan:
        uv=rng.random((1000,2))*[c.width-1,c.height-1];d=rng.uniform(.5,1.3,len(uv))
        x=P.unproject(uv,d,c.k,c.e);full,w0=P.project(x,c.k,c.e);half,_=P.project(x,P.resize(c.k,.5),c.e)
        assert abs(w0-d).max()<2.e-12
        maximum=max(maximum,abs(half-((uv+.5)*.5-.5)).max(),abs(full-uv).max())
        if c.role!='source':
            i=P.VIEW.index(c.source);origin=P.center(E[i])
            a=origin+E[i,2,:3]*.765
            q,_=P.project(a[None],c.k,c.e)
            assert abs(q-c.k[:2,2]).max()<1.e-9
            radius=np.linalg.norm(P.center(c.e)-origin)
            assert abs(radius-.13*(.25,.6,1.)[int(c.key.split('-')[2])])<1.e-11
    assert maximum<1.e-8
    return dict(states=list(P.NAMES),sensor_and_scaled=12,virtual=72,near=24,points=84000,maximum_px=float(maximum),
                reindex=True,center_labels=True,stable_and_whole=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    d=L.safe(a.out.resolve(),False);result=check();d.mkdir()
    result['programs']={Path(f).name:L.sha(Path(f)) for f in (__file__,fixture.__file__,L.__file__,P.__file__)}
    f=d/'receipt.json'
    with f.open('x',encoding='utf8') as out:json.dump(result,out,sort_keys=True,indent=2)
    print('PROBE44',result['points'],result['maximum_px'],L.sha(f))
