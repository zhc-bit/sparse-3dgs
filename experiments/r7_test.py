"""Fast synthetic, non-DTU verification for R7 sweep and triangle geometry."""
import torch
import numpy as np
from .r7_sweep import arrange,cross_model,project,sample_near,costs,peaks,tensor,rescale,fuse

def check(dev='cpu'):
    torch.set_num_threads(2);torch.manual_seed(20261212)
    # A point 0.8m away is displaced -6 pixels by a 60mm right shift.
    ref=torch.rand((64,64),device=dev)*255.
    k=tensor([[80,0,32],[0,80,32],[0,0,1]],dev)
    E=torch.eye(4,device=dev)
    R=arrange(k,E,ref);D=E.clone();D[0,3]=-.060
    S=arrange(k,D,ref.roll(-6,1))
    z=torch.full_like(ref,.8)
    x,y,t=project(cross_model(R,S),z)
    assert abs(x[30,31].item()-25)<1e-4 and abs(y[30,31].item()-30)<1e-4
    assert sample_near(R,S,z,z)[:,6:].all() and not sample_near(R,S,z,z+.01).any()
    grid=torch.linspace(.5,1.1,61,device=dev)
    v=peaks(costs(R,S,grid,9),grid)
    assert (v['z'][16:-16,16:-16]-.8).abs().max()<.002
    assert v['score'][16:-16,16:-16].min()>.99
    assert np.allclose(rescale(np.eye(3),512)[:2,2],[.5,.5])
    bad=arrange(k,D,torch.zeros_like(ref))
    c=peaks(costs(R,bad,grid,9),grid)
    assert not (c['score']>.3).any()
    print('PASS planar homography, cycle, axial units, subpixel peak, border guard, blank image',dev)
if __name__=='__main__':check()
