"""Compare every scalar and bit mask against the original CPU double checks."""
import numpy as np,torch
from types import SimpleNamespace as N
from . import r44_guard as G,r44_mask as M
def run(device):
    rng=np.random.default_rng(60144)
    total=0
    def pack(y):return {k:torch.as_tensor(v,device=device) for k,v in y.items()}
    for rep in range(100):
        dtype=[np.float32,np.float64][rep%2]
        n=192;length=202
        s=N(ids=dict(uid=np.arange(n)));u=N(ids=dict(uid=rng.permutation(length)))
        stable=rng.random(n)>.38;stable[:5]=True
        op=lambda c:np.where(c<0,0.,.8).astype(dtype)
        ids=rng.integers(-10,n,(13,39),dtype=np.int32).clip(-1,None)
        ids[0,:8]=[1,1,2,1,2,-1,-1,3];z=op(ids);z[0,5]=-0.
        a=dict(id=ids,alpha=op(ids),z=z,rgb=rng.random((*ids.shape,3)).astype(dtype))
        a['rgb'][0,:8]=0.
        j=np.where(ids<0,-1,np.argsort(u.ids['uid'])[ids]).astype('i4')
        b=dict(id=j,alpha=op(j),z=z.copy(),rgb=a['rgb'].copy())
        if rep%4:
            b['rgb'][0,:3,2]=[np.nextafter(dtype(.01),dtype(-1)),.01,np.nextafter(dtype(.01),dtype(1))]
            b['z'][0,4]=np.nextafter(dtype(.8),dtype(1));b['z'][0,5]=0.
            j[0,3]=np.argsort(u.ids['uid'])[2]
            j[0,6]=n;b['alpha'][0,6]=.65;b['z'][0,6]=.89
            b['alpha'][0,7]=.0;b['z'][0,7]=0.;j[0,7]=-1
            b['rgb'][1:]+=rng.normal(0.,.012,b['rgb'][1:].shape).astype(dtype)
        dom=M.Domain(s,u,stable,device)
        for allrays in (True,False):
            old,r=G.mask(a,b,s,u,stable,allrays)
            new,t=dom.run(pack(a),pack(b),allrays)
            assert r==t and np.array_equal(old,new),(r,t)
            total+=new.size
    print('MASK44',device,200,total,flush=True)
if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    run(sys.argv[1] if len(sys.argv)>1 else 'cpu')
