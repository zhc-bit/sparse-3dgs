"""22B1. Auditable input-only charts and calibrated 2D Gaussian replay.
No withheld photographs, measured depths, or meshes are available to this module.
"""
import argparse,os,time,hashlib
from pathlib import Path
from itertools import permutations
import numpy as np
import torch
import torch.nn.functional as F
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,scoped
from .r6_weak_fast import table

def T(x,dtype=torch.float32):
    return torch.as_tensor(x,dtype=dtype,device='cuda')
def calibration(K,E,h,w):
    from diff_surfel_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    K=np.array(K,dtype=float);E=np.array(E,dtype=float)
    p=np.zeros((4,4));p[0,:3]=2*K[0]/w;p[1,:3]=2*K[1]/h
    p[0,2]+=1/w-1;p[1,2]+=1/h-1;p[2,2]=100/99.99;p[2,3]=-1/99.99;p[3,2]=1.
    spec=GaussianRasterizationSettings(image_height=h,image_width=w,
        tanfovx=float(w/(2*K[0,0])),tanfovy=float(h/(2*K[1,1])),
        bg=T([0,0,0]),scale_modifier=1.,viewmatrix=T(E.T).contiguous(),projmatrix=T((p@E).T).contiguous(),
        sh_degree=0,campos=T(-E[:3,3]@E[:3,:3]),prefiltered=False,debug=False)
    return GaussianRasterizer(raster_settings=spec)
def render(raster,X,Q,S,C,A):
    col,r,M=raster(means3D=X.contiguous(),means2D=torch.zeros_like(X),colors_precomp=C.contiguous(),
        opacities=A.contiguous(),scales=S.contiguous(),rotations=Q.contiguous())
    return dict(rgb=col.permute(1,2,0),depth=M[5],alpha=M[1],expected=M[0]/M[1].clamp_min(1.e-7),
        normal=M[2:5].permute(1,2,0),distortion=M[6],radii=r)

def quat(R):
    a,b,c,d,e,f,g,h,i=R.flatten(-2).unbind(-1)
    m=torch.stack([1+a+e+i,1+a-e-i,1-a+e-i,1-a-e+i],-1)
    v=torch.stack([m[...,0],h-f,c-g,d-b,h-f,m[...,1],d+b,g+c,
                  c-g,d+b,m[...,2],f+h,d-b,g+c,f+h,m[...,3]],-1).reshape(*a.shape,4,4)
    idx=m.argmax(-1,keepdim=True)[...,None].expand(*a.shape,1,4)
    return F.normalize(torch.gather(v,-2,idx).squeeze(-2),dim=-1)
def selftest():
    K=np.array([[51.,0.,17.],[0.,49.,9.],[0.,0.,1.]])
    r=calibration(K,np.eye(4),32,44);t=.31;u,v=np.cos(t),np.sin(t)
    Q=quat(T([[[u,0,v],[0,1,0],[-v,0,u]]]))
    torch.testing.assert_close(Q,T([[np.cos(.5*t),0,np.sin(.5*t),0]]))
    out=render(r,T([[0,0,1.2]]),Q,T([[.12,.1]]),T([[1,1,1]]),T([[.96]]))
    j,i=np.unravel_index(int(out['alpha'].argmax()),(32,44))
    z=out['depth'][9,16:19].cpu().numpy()
    expected=1.2/(1+np.tan(t)*np.arange(-1,2)/51.)
    assert (i,j)==(17,9) and out['alpha'][9,17]>.9
    np.testing.assert_allclose(z,expected,atol=2.e-4,rtol=0.)
    return dict(peak=[int(i),int(j)],axial=z.tolist(),expected=expected.tolist())
def derivative(z,axis,limit):
    left=z.roll(1,axis);right=z.roll(-1,axis)
    a,b=z-left,right-z
    lo=(left>0)&(a.abs()<limit);hi=(right>0)&(b.abs()<limit)
    lo.select(axis,0).fill_(False);hi.select(axis,z.shape[axis]-1).fill_(False)
    return torch.where(lo&hi,.5*(a+b),torch.where(lo,a,torch.where(hi,b,0.)))
def form(z,K,E,rgb,foot=.66,flat=False,alpha=.86):
    """z in metres. Return ordered world-space surfels with per-chart pixel identity."""
    z=T(z);K=T(K);E=T(E)
    h,w=z.shape
    j,i=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    ray=torch.stack([i,j,torch.ones_like(i)],-1).float()@torch.linalg.inv(K).T
    fu=z/K[0,0];fv=z/K[1,1];ok=(z>.01)&z.isfinite()
    x=(z[...,None]*ray-E[:3,3])@E[:3,:3]
    if flat:du=dv=z*0
    else:
        du=derivative(z,1,.006);dv=derivative(z,0,.006)
    mu=du[...,None]*ray;mu[...,0]+=fu;mv=dv[...,None]*ray;mv[...,1]+=fv
    ex=F.normalize(mu,dim=-1);n=F.normalize(torch.cross(mu,mv,dim=-1),dim=-1)
    ey=torch.cross(n,ex,dim=-1)
    R=E[:3,:3].T@torch.stack([ex,ey,n],-1)
    q=quat(R[ok]);s1=mu.norm(dim=-1);s2=(mv*ey).sum(-1).abs()
    # Limit extreme slant at depth boundaries. Do not span missing layers.
    scale=torch.stack([torch.minimum(torch.maximum(s1,fu*.6),fu*3),
                       torch.minimum(torch.maximum(s2,fv*.6),fv*3)],-1)[ok]*foot
    C=T(rgb)[ok]
    return (x[ok],q,scale,C,torch.ones_like(C[:,:1])*alpha),ok
def fuse(parts):
    return tuple(torch.cat(v,0) for v in zip(*parts))
def digest(G):
    h=hashlib.sha256()
    for x in G:
        assert torch.isfinite(x).all()
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def load_frame(n,tag):
    d=folder('R22')/'22A'/f'scan{n}';r=io.read(d/'sealed.json')
    assert r['scan']==n
    rec=r['frames'][tag];p=io.read(io.verified(d/(tag+'.json'),rec['record']))
    assert p['data']==rec['data'] and p['tag']==tag
    with np.load(io.verified(d/(tag+'.npz'),rec['data'])) as a:
        ii=np.argsort(a['views'])
        return {k:a[k][ii] for k in ('views','depth_z','confidence','K_processed','w2c_input','processed_rgb')}
def pack(n,key):
    a,b,c=(load_frame(n,key+'_'+s) for s in ('std','rev','hi'))
    ids=list(map(int,a['views']));K=a['K_processed'];E=a['w2c_input']
    assert ids==[i for i in IDS if key=='full' or str(i)!=key[1:]]
    for v in [b,c]:
        np.testing.assert_array_equal(v['views'],ids)
        np.testing.assert_allclose(v['w2c_input'],E)
    np.testing.assert_array_equal(a['processed_rgb'],b['processed_rgb'])
    np.testing.assert_allclose(K,b['K_processed'])
    np.testing.assert_allclose(np.diag([1.5,1.5,1])@K,c['K_processed'],rtol=1e-5,atol=.0003)
    x=a['depth_z'];y=b['depth_z'];hi=c['depth_z'];h,w=x.shape[-2:]
    yy,xx=np.indices((h,w),dtype=float)
    # Resample using calibrated rays, not an implicit half-pixel shift.
    ab=np.stack([2*(xx*1.5+.5)/hi.shape[2]-1,2*(yy*1.5+.5)/hi.shape[1]-1],-1)
    hi=F.grid_sample(T(hi)[None],T(ab)[None],align_corners=False,padding_mode='border')[0].cpu().numpy()
    Z=dict(std=x,rev=y,hi=hi,avg=.5*(x+y),conf=np.where(a['confidence']>=b['confidence'],x,y))
    if key=='full':
        d=folder('R22')/'22A2'/f'scan{n}';r=io.read(d/'sealed.json');assert r['scan']==n
        def get(cond,order,j):
            f=cond+'_'+'_'.join(map(str,order))+f'_a{j}.npz'
            with np.load(io.verified(d/f,r['files'][f])) as v:
                np.testing.assert_array_equal(v['views'],ids);np.testing.assert_allclose(v['K'],K);np.testing.assert_allclose(v['E'],E)
                return v['depth'],v['confidence']
        orders=list(permutations(ids))
        A,B=map(np.stack,zip(*(get('native',o,o[0]) for o in orders)))
        Z['own']=np.stack([np.mean(A[[o[0]==i for o in orders],j],0) for j,i in enumerate(ids)])
        Z['med']=np.median(A,0);Z['best']=np.take_along_axis(A,B.argmax(0,keepdims=True),0)[0]
        Z['common']=np.median(np.stack([get('common',o,j)[0] for o in orders for j in ids]),0)
    for k,z in Z.items():Z[k]=np.where(np.isfinite(z)&(z>0),z,0.).astype('f4')
    return dict(ids=np.array(ids),K=K,E=E,rgb=a['processed_rgb'],Z=Z)
def encode(d,key,w):
    z=w['Z'];out={k:a for k,a in w.items() if k!='Z'}
    f=d/(key+'.npz')
    io.npz_atomic(f,**out,**{'z_'+k:v for k,v in z.items()})
    return io.sha(f)
def charts(n,key,source='22B1'):
    root=folder('R22')/source/f'scan{n}';s=io.read(root/'sealed.json')
    assert s['scan']==n
    with np.load(io.verified(root/(key+'.npz'),s['files'][key+'.npz'])) as v:
        return dict(ids=v['ids'],K=v['K'],E=v['E'],rgb=v['rgb'],Z={k[2:]:v[k] for k in v if k.startswith('z_')})
def stats(out,rgb,z):
    alpha=out['alpha'];depth=out['depth']
    ok=(alpha>=.50)&(depth>0)&(z>0)
    diff=1000*(depth-z);err=diff.abs()
    nc=float(torch.count_nonzero(ok))
    loss=torch.where(ok,err.clamp_max(200.),200.)
    px=(out['rgb']-rgb).square().mean(-1)
    return dict(N=z.numel(),seen=int(nc),miss=int(z.numel()-nc),alpha=float(alpha.mean()),
       avg_l=float(loss.mean()),early=int((ok&(diff<-5)).sum()),late=int((ok&(diff>5)).sum()),
       psnr=float(-10*torch.log10(px.mean().clamp_min(1.e-12))),rgb_mse=float(px.mean()))
@torch.no_grad()
def run(n,out):
    import diff_surfel_rasterization as ext
    from diff_surfel_rasterization import _C
    t=time.monotonic();torch.set_num_threads(2)
    d=folder('R22')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test=selftest();print('TEST',n,test,flush=True)
    files={};hmap={};rows=[]
    for key in [f'p{j}' for j in IDS]+['full']:
        w=pack(n,key);files[key+'.npz']=encode(d,key,w)
        ids=w['ids'];K=w['K'];E=w['E'];rgb=T(w['rgb'])/255.
        rc=[calibration(k,e,*w['rgb'].shape[1:3]) for k,e in zip(K,E)]
        arms=[(a,a,.66,False) for a in w['Z']]+[('flat','std',.66,True),('small','std',.45,False),('large','std',.9,False)]
        for arm,name,foot,flat in arms:
            z=T(w['Z'][name])
            parts=[form(z[j],K[j],E[j],rgb[j],foot,flat)[0] for j in range(len(ids))]
            united=fuse(parts)
            sig=digest(united)
            hmap[key+'_'+arm]=dict(state=sig,N=len(united[0]),counts=[len(p[0]) for p in parts],foot=foot,flat=flat,z=name)
            if arm=='std':
                replay=fuse([form(z[j],K[j],E[j],rgb[j],foot,flat)[0] for j in range(len(ids))])
                delta=max(float((a-b).abs().max()) for a,b in zip(replay,united))
                assert delta<2.e-5
                hmap[key+'_'+arm].update(same=digest(replay)==sig,maxdelta=delta)
                del replay
            for j,v in enumerate(ids):
                for src,x in [('all',united),('self',parts[j]),('other',fuse(parts[:j]+parts[j+1:]))]:
                    o=render(rc[j],*x)
                    rows.append(dict(scan=n,group=key,arm=arm,view=int(v),source=src,points=len(x[0]),**stats(o,rgb[j],z[j])))
            del parts,united
            table(d/'source.csv',rows)
        io.put(d/'progress.json',dict(files=files,state=hmap))
        print('GROUP',n,key,len(arms),len(rows),round(time.monotonic()-t,2),flush=True)
    files['source.csv']=io.sha(d/'source.csv')
    deps={a:io.sha(folder('R22')/a/f'scan{n}'/'sealed.json') for a in ('22A','22A2')}
    io.put(d/'sealed.json',dict(scan=n,test=test,files=files,states=hmap,prior=deps,code=io.sha(Path(__file__)),
        renderer=io.sha(scoped(Path(_C.__file__))),torch=torch.__version__,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(hmap),len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='22B1');b=a.parse_args()
    for n in b.scan:run(n,b.out)
