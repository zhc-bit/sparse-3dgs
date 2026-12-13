"""21. Directed edge incidence for triangle meshes. No scene labels or cameras."""
from .r17_arc import to
import torch
def topology(F,n):
    assert F.ndim==2 and F.shape[1]==3 and 0<=int(F.min())<=int(F.max())<n
    A=F.long();B=A.roll(-1,1)
    assert bool((A!=B).all())
    h=(torch.minimum(A,B)*n+torch.maximum(A,B)).reshape(-1)
    s,order=h.sort()
    first=torch.ones(len(h),dtype=torch.bool,device=h.device);last=first.clone()
    first[1:]=s[1:]!=s[:-1];last[:-1]=first[1:]
    out=torch.empty_like(first);out[order]=first&last
    boundary=out.reshape(-1,3);rim=torch.zeros(n,dtype=torch.bool,device=h.device)
    rim[A[boundary]]=True;rim[B[boundary]]=True
    return boundary,rim,int((~first&~last).sum())
def test_topology():
    f=torch.tensor([[0,1,2],[2,1,3],[1,4,3],[4,1,0]],device='cuda')
    e,r,k=topology(f,5)
    assert int(e.sum())==4 and int(r.sum())==4 and not bool(r[1]) and k==0
    return True
