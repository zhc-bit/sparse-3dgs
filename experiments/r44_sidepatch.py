"""Two-pair tests on a fixed set of disks. All lengths in meters except camera depth input (mm)."""
import numpy as np
import torch
import torch.nn.functional as nn

def xyz_axes(q):
    w,x,y,z=nn.normalize(q,dim=-1).unbind(-1)
    u=torch.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],-1)
    v=torch.stack([2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+w*x)],-1)
    return u,v
def grid(x,k,e,h,w):
    p=x@e[:3,:3].T+e[:3,3];z=p[...,2]
    v=p@k.T;uv=v[...,:2]/v[...,2:].clamp_min(1.e-7)
    valid=(z>.2)&(uv[...,0]>=0)&(uv[...,1]>=0)&(uv[...,0]<w-1)&(uv[...,1]<h-1)
    return uv,z,valid
def tensor(v,x):
    return torch.as_tensor(v,dtype=x.dtype,device=x.device)
def color_patch(x,k,e,image):
    H,W=image.shape[:2]
    uv,z,b=grid(x,k,e,H,W)
    size=tensor([W-1,H-1],x)
    # Integer centers, align_corners=True. Flatten only the leading dimensions.
    t=(uv*2./size-1.).reshape(1,-1,x.shape[-2],2)
    rgb=nn.grid_sample(image.permute(2,0,1).unsqueeze(0),t,mode='bilinear',padding_mode='zeros',align_corners=True)
    return rgb[0].permute(1,2,0).reshape(x.shape),b.all(-1)
def photo(x,q,k,e,images):
    axis=tensor(np.arange(-3,4)*.0008,x)
    y,s=torch.meshgrid(axis,axis,indexing='ij')
    u,v=xyz_axes(q)
    plane=x[:,None]+s.reshape(1,-1,1)*u[:,None]+y.reshape(1,-1,1)*v[:,None]
    c=torch.stack([-t[:3,3]@t[:3,:3] for t in e])
    ray=nn.normalize(x-c.mean(0),dim=-1)
    shifts=tensor([0.,-.012,-.006,.006,.012],x)
    sample=plane[:,None]+ray[:,None,None]*shifts[None,:,None,None]
    (A,validA),(B,validB)=[color_patch(sample,K,E,I) for K,E,I in zip(k,e,images)]
    ma=A.mean(-2,keepdim=True);mb=B.mean(-2,keepdim=True)
    a=A-ma;b=B-mb
    sdA=a.square().mean((-2,-1)).sqrt()
    sdB=b.square().mean((-2,-1)).sqrt()
    corr=(a*b).mean((-2,-1))/(sdA*sdB).clamp_min(1.e-10)
    diff=(ma-mb).abs().mean((-2,-1))
    quality=corr-.5*diff
    gap=quality[:,0]-quality[:,1:].max(1).values
    frame=validA&validB
    good=frame.all(1)
    texture=torch.minimum(sdA[:,0],sdB[:,0])
    high=good&(texture>=.02)
    similar=high&(corr[:,0]>=.8)&(diff[:,0]<=.16)
    yes=similar&(gap>=.04)
    return dict(inside=frame[:,0],inspect=good,signal=high,match=similar,yes=yes,
        a=gap,b=quality[:,0],ncc=corr[:,0],texture=texture,mean_color=diff[:,0],
        distance=shifts[1:][quality[:,1:].argmax(1)]*1000.)
def ideal(x,k,e,depth):
    both=[]
    for K,E,Y in zip(k,e,depth):
        h,w=Y.shape;uv,z,in_view=grid(x,K,E,h,w)
        a,b=uv.floor().long().T;i=a.clamp(0,w-2);j=b.clamp(0,h-2)
        vals=torch.stack([Y[j,i],Y[j,i+1],Y[j+1,i],Y[j+1,i+1]],1)
        u=(uv[:,0]-a).clamp(0,1);v=(uv[:,1]-b).clamp(0,1)
        truth=(1-v)*((1-u)*vals[:,0]+u*vals[:,1])+v*((1-u)*vals[:,2]+u*vals[:,3])
        dz=z*1000.-truth;raw=in_view&(vals.min(1).values>0.)
        valid=raw&((vals.max(1).values-vals.min(1).values)<=6.)
        both.append((in_view,raw,valid,valid&(dz.abs()<=3.),valid&(dz< -5.),valid&(dz>5.),dz))
    inside,positive,stable,ok,unsafe,occ,dz=[torch.stack(group,1) for group in zip(*both)]
    n=ok.sum(1)
    avg=torch.where(ok,dz.abs(),torch.zeros_like(dz)).sum(1)/n.clamp_min(1)
    yes=ok.any(1)&~unsafe.any(1)
    return dict(inside=inside.any(1),inspect=positive.any(1),signal=stable.any(1),match=ok.any(1),yes=yes,
        a=n.float(),b=-avg,conflict=unsafe.any(1),occluded=occ.any(1),dual=n==2,
        left=ok[:,0],right=ok[:,1],dz0=dz[:,0],dz1=dz[:,1])
def choose(idx,data,result,budget):
    b=np.flatnonzero(result['yes'])
    keys=data['id'][idx[b]]
    ranking=b[np.lexsort((idx[b],data['kind'][idx[b]],keys,-result['b'][b],-result['a'][b]))]
    _,first=np.unique(data['id'][idx[ranking]],return_index=True)
    scheduled=ranking[np.sort(first)[:budget]]
    flag=np.zeros(len(idx),bool)
    flag[scheduled]=True
    return flag
def smoke(device='cpu'):
    torch.manual_seed(7401)
    T=lambda a:torch.as_tensor(a,dtype=torch.float64,device=device)
    K=T([[[450.,0.,39.],[0.,450.,32.],[0.,0.,1.]]]*2)
    E=T(np.tile(np.eye(4),(2,1,1)))
    c=T([[0,0,1],[0,0,.990],[0,0,1.010],[.09,0,1.]])
    depth=T(np.full((2,65,80),1000.))
    ans=ideal(c,K,E,depth)
    assert ans['yes'].tolist()==[True,False,False,False]
    assert ans['conflict'].tolist()==[False,True,False,False]
    assert ans['occluded'].tolist()==[False,False,True,False]
    depth[0]=0;assert ideal(c,K,E,depth)['a'][0]==1
    depth[0]=1010;assert not ideal(c,K,E,depth)['yes'][0]
    img=torch.rand((65,80,3),dtype=c.dtype,device=device)
    x=c[:1];q=T([[1.,0.,0.,0.]])
    a,b=xyz_axes(q);assert torch.allclose(a,T([[1,0,0]])) and torch.allclose(b,T([[0,1,0]]))
    rgb,ok=color_patch(x[:,None,:],K[0],E[0],img)
    assert ok[0] and torch.allclose(rgb[0,0],img[32,39])
    out=photo(x,q,K,E,[img,img])
    assert float(out['ncc'][0])>.999999 and not out['yes'][0]
    assert not photo(x,q,K,E,[img*0,img*0])['signal'][0]
    # Known rectified disparity of 40 px at z=1 and 400px focal length.
    K=T([[[400.,0.,109.],[0.,400.,85.],[0.,0.,1.]]]*2)
    E[1,0,3]=-.1
    I=torch.rand((170,220,3),dtype=c.dtype,device=device);J=torch.roll(I,-40,dims=1)
    z=photo(x,q,K,E,[I,J])
    assert z['ncc'][0]>.99999 and z['yes'][0],z
    assert not photo(c[1:2],q,K,E,[I,J])['yes'][0]
    d=dict(id=np.array([6,4,4,3]),kind=np.array([0,1,0,0]))
    scores=dict(yes=np.array([1,1,1,0],bool),a=np.array([1.,2.,2.,3.]),b=np.zeros(4))
    assert choose(np.arange(4),d,scores,2).tolist()==[True,False,True,False]
    print('PASS44SIDE',device,'ideal / orientation / shifts / null / alternatives',flush=True)
if __name__=='__main__':smoke()
