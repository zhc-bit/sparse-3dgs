"""CPU recurrence oracle and optional isolated CUDA paired smoke tests."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch


def gate(z, t, half_width):
    fraction=(.5+(t-z)/(2*half_width)).clamp(0,1)
    return fraction.square()*(3-2*fraction), -3*fraction*(1-fraction)/half_width


def check_cpu():
    gen=torch.Generator().manual_seed(2026)
    raw=(.01+torch.rand(37,generator=gen,dtype=torch.float64)).requires_grad_()
    z=(.7+torch.rand(37,generator=gen,dtype=torch.float64)).requires_grad_()
    lower,upper,half_width=.95,1.55,.07
    gives=torch.tensor([+1.37,-.53],dtype=torch.float64)
    thresholds=torch.tensor([lower,upper],dtype=torch.float64)
    alpha=raw.clamp(max=.99)
    survival=torch.cat((torch.ones(1,dtype=raw.dtype),torch.cumprod(1-alpha,dim=0)[:-1]))
    weight=survival*alpha
    # The pinned native forward stops BEFORE adding the first cutoff sample.
    valid=((1-alpha)*survival >= .0001).detach()
    soft,dz=gate(z[:,None],thresholds[None,:],half_width)
    prefix=(soft*weight[:,None]*valid[:,None]).sum(0)
    (prefix*gives).sum().backward()
    ref_a,ref_z=torch.zeros_like(raw),torch.zeros_like(z)
    suffix=torch.zeros_like(gives)
    for i in reversed(valid.nonzero().flatten().tolist()):
        ref_a[i]=((soft[i]-suffix)*gives).sum()*survival[i]*(raw[i] < .99)
        ref_z[i]=(dz[i]*gives).sum()*weight[i]
        suffix=alpha[i]*soft[i]+(1-alpha[i])*suffix
    torch.testing.assert_close(raw.grad,ref_a)
    torch.testing.assert_close(z.grad,ref_z)
    assert torch.count_nonzero(raw.grad[~valid])==0
    assert torch.count_nonzero(z.grad[~valid])==0
    z=torch.tensor([1.,2.,3.]); weight=torch.tensor([.1,.3,.2])
    torch.testing.assert_close(weight[z<2.].sum(),torch.tensor(.1))
    torch.testing.assert_close(weight[z<=2.].sum(),torch.tensor(.4))
    print('CPU prefix cutoff, opacity and optical depth gradients agree with Torch autograd')


def check_gpu(args):
    sys_path=__import__('sys').path
    if args.runtime:
        sys_path.insert(0,str(args.runtime.resolve(strict=True)))
    from diff_surfel_rasterization import GaussianRasterizationSettings as Settings, GaussianRasterizer, _C

    if args.mode=='prefix' and args.runtime.resolve() not in Path(_C.__file__).resolve().parents:
        raise ValueError('Did not load the isolated prefix extension')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA device unavailable, use cpu for mathematical smoke')
    device='cuda'; w=h=17; x=y=8
    view=torch.eye(4,device=device,dtype=torch.float32)
    proj=view.new_zeros((4,4))
    t=math.tan(math.pi/6)
    proj[0,0]=proj[1,1]=1/t
    proj[2,2]=100/(100-.01)
    proj[2,3]=1
    proj[3,2]=-.01*100/(100-.01)
    xyz=torch.tensor([[0,0,1.],[0,0,1.7],[0,0,2.4]],device=device,requires_grad=True)
    opa=torch.tensor([[.35],[.60],[.50]],device=device,requires_grad=True)
    rot=torch.tensor([[1.,0,0,0]]*3,device=device,requires_grad=True)
    scales=torch.full((3,2),.3,device=device,requires_grad=True)
    colors=torch.tensor([[.3,.7,.2],[.4,.2,.8],[.8,.3,.4]],device=device,requires_grad=True)
    screen=torch.zeros_like(xyz,requires_grad=True)
    bg=torch.tensor([.1,.2,.4],device=device)

    def render(prefix=None,half_width=0.):
        extra={} if args.mode=='stock' else dict(prefix_bounds=prefix,prefix_half_width=half_width)
        settings=Settings(image_height=h,image_width=w,tanfovx=t,tanfovy=t,bg=bg,scale_modifier=1.,
            viewmatrix=view,projmatrix=proj,sh_degree=0,campos=torch.zeros(3,device=device),
            prefiltered=False,debug=False,**extra)
        return GaussianRasterizer(settings)(xyz,screen,opa,colors_precomp=colors,scales=scales,rotations=rot)

    data=render()
    rgb,radii,maps=data
    assert maps.shape==(7,h,w)
    loss=(rgb[:,y,x].sum()+.17*maps[:2,y,x].sum())
    saved_grad=torch.autograd.grad(loss,(xyz,opa))
    arrays=dict(rgb=rgb.detach().cpu().numpy(),radii=radii.cpu().numpy(),aux=maps.detach().cpu().numpy(),
                xyz_gradient=saved_grad[0].cpu().numpy(),opacity_gradient=saved_grad[1].cpu().numpy())
    if args.mode=='stock':
        if args.out is None:
            raise ValueError('Stock comparison requires --out')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.out,**arrays)
        print('Stock rendered buffers and gradients captured')
        return
    if args.reference:
        with np.load(args.reference,allow_pickle=False) as native:
            for name,data in arrays.items():
                np.testing.assert_allclose(data,native[name],atol=3.e-5,rtol=1.e-4,err_msg=name)
        print('Isolated extension reproduces the stock renderer and ordinary-loss backward')
    bounds=torch.zeros((2,h,w),device=device,dtype=torch.float32)
    bounds[:,y,x]=torch.tensor([1.2,2.0],device=device)
    rgb_b,radii_b,maps_b=render(bounds)
    torch.testing.assert_close(rgb_b,rgb)
    torch.testing.assert_close(radii_b,radii)
    torch.testing.assert_close(maps_b[:7],maps)
    assert maps_b.shape==(9,h,w) and int(torch.count_nonzero(maps_b[7:]))==2
    torch.testing.assert_close(maps_b[7:,y,x],torch.tensor([.35,.74],device=device),atol=2.e-5,rtol=1.e-5)
    da=torch.autograd.grad(maps_b[8,y,x],opa)[0]
    torch.testing.assert_close(da,torch.tensor([[.40],[.65],[0.]],device=device),atol=2.e-5,rtol=1.e-5)
    # Rebuild the fixed map, so the forward and backward see identical values.
    soft_bounds=bounds.clone()
    soft_bounds[0,y,x]=1.01
    _,_,soft=render(soft_bounds,.02)
    dz=torch.autograd.grad(soft[7,y,x],xyz)[0]
    torch.testing.assert_close(dz[:,2],torch.tensor([-9.84375,0.,0.],device=device),atol=3.e-3,rtol=1.e-4)
    print('CUDA prefix matches the analytic sparse weights; opacity and depth gradients match')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('cpu','stock','prefix'),default='cpu')
    p.add_argument('--runtime',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--reference',type=Path)
    a=p.parse_args()
    if a.mode=='prefix' and a.runtime is None:
        p.error('prefix requires --runtime')
    if a.mode=='cpu':
        check_cpu()
    else:
        check_gpu(a)

