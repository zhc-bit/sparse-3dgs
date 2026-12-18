"""CPU checks for R44A selection. No ground truth camera or geometry inputs."""
import numpy as np
from types import SimpleNamespace
from . import r44_place as A
from .r44_place import P,L
def simple():
    n=101;xyz=np.zeros((n,3),'f4');xyz[:,2]=1
    xyz[:,0]=np.arange(n)*.001-.05
    q=np.zeros((n,4),'f4');q[:,0]=1.
    field=dict(xyz=xyz,quat=q,scale=np.tile(np.array([[.002,.001]],'f4'),(n,1)),axis=np.full((n,2),.5,'f4'))
    k=np.array([[1000.,0.,66.],[0.,1000.,7.],[0.,0.,1.]])
    views=[P.View(f'work-{v}',k,np.eye(4),15,132,'source',v) for v in P.VIEW]
    z=np.ones((3,15,132),'f4')
    s=SimpleNamespace(s=SimpleNamespace(field=field),work=views,Z=z)
    p={k:np.zeros(n,bool) for k in ('tangent','eligible','stable2','conflict')}
    p['tangent'][:]=p['eligible'][:]=True
    p['flat']=np.ones((3,n),bool)
    gen=np.random.default_rng(4491)
    for k0 in ('weight','gradient','error','gap'):p[k0]=gen.random((3,n)).astype('f4')
    return s,p
def checks():
    s,p=simple();field=s.s.field
    ids,d,q=A.pool(s,p);n=len(ids)
    assert q['support']==q['multi']==q['all3']==n==101
    for mode in L.MODES:
        r=.45 if mode in L.optical.TRANSFERRED else .5
        child,_=L.daughters(field,ids,mode)
        np.testing.assert_array_equal(A.children(field,ids,r).reshape(-1,3),child['xyz'])
    # If one child touches a known foreground band the parent may not split.
    s.Z[1,7,69]=1.01
    s.Z[:,7,37]=0.
    p['flat'][0,8]=False;p['flat'][:,7]=False;p['flat'][0,3]=False
    new,r,q=A.pool(s,p)
    assert np.array_equal(np.setdiff1d(ids,new),[7,20,22,52,54])
    assert q['conflict']==2 and q['support']==96
    gen=np.random.default_rng(400671)
    count=0
    for t in range(80):
        tally=gen.integers(0,7,(3,len(new)))
        if not t:tally*=0
        info,order=A.placement(24,field,p,new,tally)
        docs,mat=A.disclosure(info,order,(1,25,70,99))
        assert len(docs)==44 and len(mat)==484
        for method,seq in order.items():
            if method=='PositiveOnly':
                assert all(info['Signed'][seq]>0) and len(seq)==int((info['Signed']>0).sum())
                if t==0:assert len(seq)==0
                continue
            want=sorted(range(len(new)),key=lambda j:(-float(info[method][j]),info['tie'][j]))
            if method.endswith('Grid'):
                occ={};wave={}
                for j in want:
                    b=info['voxel'][j];wave[j]=occ.get(b,0);occ[b]=wave[j]+1
                want=sorted(want,key=lambda j:wave[j])
            np.testing.assert_array_equal(seq,want)
            for k in (1,25,70,99):
                v=seq[:k]
                doc,=[x for x in docs if x['method']==method and x['budget']==k]
                vox=set(info['voxel'][v])
                a=sum(max(info['size_mm2'][j] for j in v if info['voxel'][j]==b) for b in vox)
                assert abs(doc['proxy_mm2']-a)<1.e-9 and doc['cells']==len(vox)
                assert doc['n']==min(k,len(new))
            count+=1
    print('PLACEMENT44',q,count,'rankings',count*4,'prefixes',len(L.MODES),'daughters')
if __name__=='__main__':checks()
