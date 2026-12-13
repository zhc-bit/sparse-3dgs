"""18C1. Directed calibrated small-plane search on original pixels. Inputs only."""
from .r11_photo import inputs,raw_inputs,tocam,arrange,tensor,grid,normgrid
from .r7_mesh import NS,IDS,folder
from . import real_anchor_surface as io
from pathlib import Path
import numpy as np
import torch,torch.nn.functional as F
import argparse,time
def sample(x,u,v,mode='bilinear'):
    h,w=x.shape
    return F.grid_sample(x[None,None],normgrid(u,v,w,h).reshape(1,-1,u.shape[-1],2),
        align_corners=False,mode=mode).reshape_as(u)
def origin(n):
    _,M=inputs(n);b=folder('R11')/'11C2'/f'scan{n}';tag=io.read(b/'sealed.json')
    for k in IDS:
        name=f'v{k}.npz'
        with np.load(io.verified(b/name,tag['files'][name])) as q:
            z=q['pair_mix'];M[k]['direct']=tensor(z,'cuda')
    V,err=raw_inputs(n,M)
    return M,V,err,io.sha(b/'sealed.json')
def affine(c,d):
    e=d['e'].double()@torch.linalg.inv(c['e'].double())
    return (d['k'].double()@e[:3,:3]@torch.linalg.inv(c['k'].double())).float(),(d['k'].double()@e[:3,3]).float()
def grad(z,axis):
    l=z-z.roll(1,axis);h=z.roll(-1,axis)-z
    i=(l.abs()<=.006)&(z.roll(1,axis)>.01);j=(h.abs()<=.006)&(z.roll(-1,axis)>.01)
    out=(l*i+h*j)/(i.float()+j.float()).clamp_min(1.)
    out.select(axis,0).zero_();out.select(axis,z.shape[axis]-1).zero_()
    return out
def project(p,z,b):
    w=p[...,2]*z+b[2]
    return (p[...,0]*z+b[0])/w.clamp_min(.01),(p[...,1]*z+b[1])/w.clamp_min(.01),w
@torch.no_grad()
def profile(C,c,d,radius,tilt,step=4096):
    dev=c['image'].device;z=C['direct'];h,w=c['image'].shape
    A,b=affine(c,d);x,y=tocam(C,c)
    px=torch.arange(-4,5,device=dev).float()*(radius/4.)
    dv,du=[a.reshape(1,-1) for a in torch.meshgrid(px,px,indexing='ij')]
    off=torch.arange(-48,49,device=dev).float()*.00025
    gx=grad(z,1)*(C['k'][0,0]/c['k'][0,0]);gy=grad(z,0)*(C['k'][1,1]/c['k'][1,1])
    records=[];counts=[]
    for s in range(0,z.numel(),step):
        def read(a):return a.flatten()[s:s+step,None]
        a=read(z);u=read(x)+du;v=read(y)+dv
        pix=torch.stack([u,v,torch.ones_like(u)],-1)@A.T
        slope=(read(gx)*du+read(gy)*dv).clamp(-.012,.012)
        near=sample(c['direct'],u,v,'nearest')
        depth=a+slope if tilt else a.expand_as(u)
        X,Y,T=project(pix,depth,b)
        target=sample(d['direct'],X,Y,'nearest')
        valid=(u>=0)&(v>=0)&(u<=w-1)&(v<=h-1)&(a>.03)&(near>.02)&((near-a-slope).abs()<=.005)
        valid&=(target>.02)&(T-target<=.020)&(T>.03)
        for dz in [-.012,.012]:
            i,j,t=project(pix,depth+dz,b)
            valid&=(i>=0)&(j>=0)&(i<=w-1)&(j<=h-1)&(t>.01)
        m=valid.float();count=m.sum(1);den=count.clamp_min(1.)
        ref=sample(c['image']-128.,u,v)
        ref=(ref-(ref*m).sum(1,keepdim=True)/den[:,None])*m
        power=ref.square().sum(1)
        vis=valid[:,40]&(count>=40)&(power>=9.*den)
        vals=[]
        for dz in off.split(13):
            U,V,_=project(pix[None],depth[None]+dz[:,None,None],b)
            Q=sample(d['image']-128.,U,V)*m[None]
            var=(Q.square().sum(2)-Q.sum(2).square()/den).clamp_min(0)
            rho=(Q*ref[None]).sum(2)/(power*var+den.square()).sqrt()
            vals.append(torch.where(vis[None],rho.clamp(-1.,1.),-2.))
        records.append(torch.cat(vals,0).float());counts.append(count.byte())
    out=torch.cat(records,1).reshape(-1,*z.shape)
    assert out.shape[0]==97 and torch.isfinite(out).all()
    return out,torch.cat(counts).reshape_as(z)
def test():
    h,w=64,104;device='cuda'
    y,x=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    def camera(amount,depth):
        K=tensor([[300,0,52],[0,300,32],[0,0,1]],device)
        E=torch.eye(4,device=device);E[0,3]=-.03*amount
        t=x+20*amount
        im=130.+32*torch.sin(.41*t+.25*y)+24*torch.cos(.3*t-.25*y)+17*torch.cos(.7*t-.29*y)
        return dict(k=K,e=E,image=im,direct=torch.full_like(im,depth))
    for delta in [-.004,.004,0.]:
        a=camera(0,.45-delta);b=camera(1,.45)
        q,_=profile(a,a,b,4,True)
        med=((q.float().argmax(0)[15:-15,40:-10].float()-48)*.25).median()
        print('TEST',delta,float(med),flush=True)
        assert abs(float(med)-delta*1000)<.6
    b['direct'].fill_(.35)
    q,_=profile(a,a,b,4,False);assert (q==-2).all()
    print('OCC pass',flush=True)
def run(n,out):
    t=time.monotonic();M,V,err,src=origin(n)
    d=folder('R18')/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    files={}
    for radius in [4,8]:
        for tilt in (False,True):
            for j in IDS:
                for k in IDS:
                    if j==k:continue
                    name=f'r{radius}_t{int(tilt)}_{j}_{k}.npz'
                    v,a=profile(M[j],V[j],V[k],radius,tilt)
                    assert torch.all((v>-1.5)==(v[48:49]>-1.5))
                    io.npz_atomic(d/name,scores=v.cpu().numpy(),support=a.cpu().numpy())
                    files[name]=io.sha(d/name);io.put(d/'progress.json',files)
                    print('PHOTO',n,name,len(files),int((v[48]>-1.5).sum()),round(time.monotonic()-t,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,files=files,source=src,code=io.sha(Path(__file__)),roundtrip=err,
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(files),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--out',default='18C1');a=p.parse_args();test()
    for n in a.scan:run(n,a.out)
