"""R7B. Freeze image-only depth peaks, reciprocal support, and input-G fusions.
No held-out data are loaded. Physical metres, integer pixel centres. CUDA or CPU.
"""
import argparse, os, time, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
IDS=(22,25,28)
NS=(24,37,40,106)
policy=dict(views=IDS,support_m=.005,separation_m=.012,minimum_correlation=.72,
    minimum_margin=.055,contrast=3.,guard_m=.020,two_view_minimum=.55,
    windows=[5,11],near_m=.35,far_m=2.,decision='input-only')
def scoped(p):
    p=Path(p).resolve()
    if ROOT not in p.parents: raise ValueError(str(p))
    return p
def arrange(k,e,image):
    return dict(k=k,e=e,image=image)
def rescale(k,size):
    a=size/256.
    return np.array([[a,0,.5*(a-1)],[0,a,.5*(a-1)],[0,0,1]])@k
def tensor(x,dev):
    return torch.as_tensor(x,dtype=torch.float32,device=dev)
def grid(c):
    h,w=c['image'].shape
    v,u=torch.meshgrid(torch.arange(h,device=c['k'].device),torch.arange(w,device=c['k'].device),indexing='ij')
    return torch.stack((u,v,torch.ones_like(u)),-1).float()
def cross_model(c,d):
    # relative translation is in metres, from reference to source
    T=d['e'].double()@torch.linalg.inv(c['e'].double())
    A=d['k'].double()@T[:3,:3]@torch.linalg.inv(c['k'].double())
    b=d['k'].double()@T[:3,3]
    return grid(c)@A.float().T,b.float()
def project(pair,z):
    p,b=pair
    w=z*p[...,2]+b[2]
    return (z*p[...,0]+b[0])/w.clamp_min(1.e-6),(z*p[...,1]+b[1])/w.clamp_min(1.e-6),w
def normgrid(u,v,w,h):
    return torch.stack(((u+.5)*(2./w)-1,(v+.5)*(2./h)-1),-1)
def sample(x,u,v,mode='bilinear'):
    h,w=x.shape
    return F.grid_sample(x[None,None],normgrid(u,v,w,h).reshape(1,-1,w,2),
                         mode=mode,align_corners=False).reshape(u.shape)
def pool(x,r):
    return F.avg_pool2d(x[:,None],r,1,r//2)[:,0]
def texture(im):
    return (pool(im[None].square(),11)-pool(im[None],11).square()).clamp_min(0).sqrt()[0]
def costs(c,d,depths,chunk):
    a=c['image'][None]
    h,w=a.shape[-2:]
    A=cross_model(c,d)
    terms={}
    for r in policy['windows']:
        m=pool(a,r); terms[r]=(m,(pool(a.square(),r)-m.square()).clamp_min(0))
    scores=torch.empty((len(depths),h,w),dtype=torch.float16,device=a.device)
    for i,z in enumerate(depths.split(chunk)):
        u,v,t=project(A,z[:,None,None])
        b=sample(d['image'],u,v)
        score=0
        for r in terms:
            m,x=terms[r]; n=pool(b,r); y=(pool(b.square(),r)-n.square()).clamp_min(0)
            corr=(pool(b*a,r)-m*n)*torch.rsqrt((x+1.)*(y+1.))
            score=score+corr.clamp(-1,1)/len(terms)
        ok=(u>=6)&(v>=6)&(u<w-6)&(v<h-6)&(t>.01)
        ok[:, :6]=False;ok[:,-6:]=False;ok[:,:,:6]=False;ok[:,:,-6:]=False
        scores[i*chunk:i*chunk+len(z)]=torch.where(ok,score,-2.)
    return scores
def gather(c,i):
    return torch.gather(c,0,i[None])[0].float()
def peaks(C,Z):
    peak,j=torch.max(C,0)
    peak=peak.float()
    k=j.clamp(1,len(Z)-2)
    lo=gather(C,k-1); hi=gather(C,k+1)
    offset=(.5*(hi-lo)/(2*peak-hi-lo).clamp_min(1e-5)).clamp(-.5,.5)
    step=torch.where(offset<0,Z[k]-Z[k-1],Z[k+1]-Z[k])
    z=Z[k]+offset*step
    other,l=torch.max(torch.where((Z[:,None,None]-z).abs()>=policy['separation_m'],C,-2.),0)
    valid=(peak>-.99)&(j==k)
    return dict(z=torch.where(valid,z,0.),score=peak,alt=Z[l],margin=peak-other.float(),
                curved=2*peak-lo-hi,valid=valid&(other>-1.))
def sample_near(c,d,z,zd):
    u,v,b=project(cross_model(c,d),z)
    q=sample(zd,u,v,'nearest')
    return (b>.01)&(z>0)&(q>0)&((q-b).abs()<=policy['support_m'])
def sweep(cams,dev,chunk):
    depth=tensor(np.r_[np.arange(350,1150,2),np.arange(1150,2001,5)]*.001,dev)
    pack={}
    for cid,c in cams.items():
        tm=time.monotonic()
        ids=[i for i in cams if i!=cid]
        C,D=[costs(c,cams[i],depth,chunk) for i in ids]
        # Pair-only alternative and symmetric two-source cost under full visibility.
        w=torch.minimum(C,D)
        common=peaks(.5*(C+D),depth)
        common['floor']=gather(w,torch.searchsorted(depth,common['z']).clamp(max=len(depth)-1))
        common['valid'] &= common['floor']>=policy['two_view_minimum']
        one=peaks(torch.maximum(C,D),depth)
        a=texture(c['image'])
        data={'contrast':a}
        for prefix,h in [('dual',common),('one',one)]:
            h['good']=h['valid']&(h['score']>=policy['minimum_correlation'])&(h['margin']>=policy['minimum_margin'])&(a>=policy['contrast'])
            data.update({prefix+'_'+name:t for name,t in h.items()})
        pack[cid]=data
        print('sweep',cid,'seconds',round(time.monotonic()-tm,2),'confident',int(one['good'].sum()),int(common['good'].sum()),flush=True)
        del C,D,w
    return pack
def fuse(cams,pack):
    for cid,c in cams.items():
        q=pack[cid]; g=c['g']
        for name in ['one','dual']:
            z=q[name+'_z']
            count=0
            for j,d in cams.items():
                if j==cid:continue
                dest=pack[j]
                zd=dest[name+'_z']*dest[name+'_good']
                count=count+sample_near(c,d,z,zd).int()
            q[name+'_cycles']=count.to(torch.uint8)
        one=(q['one_cycles']>=1)&q['one_good']
        dual=(q['dual_cycles']>=1)&q['dual_good']
        strong=(q['dual_cycles']==2)&q['dual_good']
        z=torch.where(dual,q['dual_z'],torch.where(one,q['one_z'],0.))
        valid=(z>0)
        agree=valid&(g>0)&((z-g).abs()<=.005)
        conflict=valid&(g>0)&((z-g).abs()>.020)
        q.update(g=g,pure=z,strong=strong,agree=agree,conflict=conflict,
                 guarded=torch.where(agree|strong|((g<=0)&valid),z,g),
                 unguarded=torch.where(valid,z,g))
        print(cid,'valid strong agree conflict G0',*[int(m.sum()) for m in (valid,strong,agree,conflict,g<=0)],flush=True)
def prepare(n,size,dev):
    import cv2
    from .r6_two_view import load_camera,provenance
    from . import real_anchor_surface as s
    key=f'scan{n}';r6=scoped(os.environ['R6']);r3=scoped(os.environ['R3'])
    src=r3/'e2'/key/'input'
    raw=r6/'6A'/key/'local/staging'/key/'derived-r3'
    path,V,h=s.load_input(raw,n)
    info=dict(manifest=h,mesh=s.sha(path),input={},scale=size,policy=policy,scan=n)
    cams={};cv2.setNumThreads(1)
    for cid in IDS:
        rec=load_camera(src,n,cid)
        v=V[cid]
        np.testing.assert_allclose(v['K'],rec['K'],atol=1e-5)
        np.testing.assert_allclose(v['w2c'],rec['E'],atol=1e-6)
        color=cv2.imread(str(src/'images'/f'{cid:06}.png'),cv2.IMREAD_COLOR)
        im=cv2.cvtColor(cv2.resize(color,(size,size),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        g=v['median_m']
        ok=(v['alpha']>=.5)&v['mapped_valid'].astype(bool)&np.isfinite(g)&(g>0)
        g=np.where(ok,g,0.).astype('f')
        c=arrange(tensor(rescale(v['K'],size),dev),tensor(v['w2c'],dev),tensor(im,dev))
        c['g']=F.interpolate(tensor(g,dev)[None,None],size=(size,size),mode='nearest')[0,0]
        cams[cid]=c
        info['input'][cid]=provenance(rec)
    return cams,info
@torch.no_grad()
def main():
    from . import real_anchor_surface as s
    a=argparse.ArgumentParser()
    a.add_argument('--scan',type=int,choices=NS,required=True)
    a.add_argument('--size',type=int,choices=[256,512,1024],default=512)
    a.add_argument('--chunk',type=int,default=16)
    a.add_argument('--out',type=Path,required=True)
    p=a.parse_args();d=scoped(p.out)/f'scan{p.scan}'
    assert scoped(os.environ['R7']) in d.parents
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists(): raise FileExistsError(d)
    t=time.monotonic(); torch.backends.cuda.matmul.allow_tf32=False
    cams,info=prepare(p.scan,p.size,'cuda')
    P=sweep(cams,'cuda',p.chunk);fuse(cams,P)
    info.update(files={},torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(),source=s.sha(Path(__file__)))
    for cid in IDS:
        out=d/f'view{cid}.npz'
        s.npz_atomic(out,**{k:r.cpu().numpy() for k,r in P[cid].items()},
                      K=cams[cid]['k'].cpu().numpy(),w2c=cams[cid]['e'].cpu().numpy())
        info['files'][cid]=s.sha(out)
    info['seconds']=time.monotonic()-t
    s.put(d/'sealed.json',info)
    print('SEALED',p.scan,s.sha(d/'sealed.json'),info['seconds'],flush=True)
if __name__=='__main__':main()

