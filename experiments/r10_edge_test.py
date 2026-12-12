"""Deterministic checks on two layers with known inverse-depth gradient."""
import numpy as np
import torch
from .r10_edge import predict
def checks(dev='cpu'):
    torch.set_num_threads(1)
    y,x=np.indices((512,512))
    K=np.array([[800.,0.,256.],[0.,800.,256.],[0.,0.,1.]])
    E=np.eye(4);E[:3,3]=[-.1,.05,.03]
    for dx,dy in [(0,1),(0,-1),(1,0),(-1,0)]:
        ij=np.array([[[250,250],[250+abs(dy),250+abs(dx)]]])
        field=(x-250)*dx+(y-250)*dy
        for slope in (0.,.002):
            target=1./(1.25+slope*field)
            z=np.where(field>0,.6,target)
            v=dict(K=K,w2c=E,z=z)
            m,q=predict(v,ij,(dx,dy),dev)
            assert q['length'][0]==12 and q['use_plane'][0]==(slope!=0)
            p,f,h,i=m['chosen'];assert len(f)==24 and len(h)==24 and len(p)==26
            pc=p+E[:3,3];u=pc@K.T
            a,b=np.rint(u[:,:2]/u[:,2:]).astype(int).T
            np.testing.assert_allclose(pc[:,2],target[b,a],atol=1.e-8)
            norm=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
            assert np.all((norm*pc[f[:,0]]).sum(1)<0)
            v['z']=np.where(field>4,.95,z)
            m,q=predict(v,ij,(dx,dy),dev)
            assert len(m['chosen'][1])==8
        print('PASS',dev,dx,dy)
if __name__=='__main__':
    checks()
    if torch.cuda.is_available():checks('cuda')

