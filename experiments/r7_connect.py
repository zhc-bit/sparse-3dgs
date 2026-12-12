"""R7D. Triangulate local inverse-depth extensions, explicitly veto free space.
All choices use only 22/25/28 image data and training estimates.
"""
import argparse,time,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from . import real_anchor_surface as s
from .r7_mesh import NS,IDS,parent,view,folder,points,reproject,grid_mesh,write_mesh

SETTINGS=dict(scales=[256,512,1024],pitch=512,min_scales=2,consent=.005,radius=5,sigma=2.8,
              min_points=8,spread=.6,max_score_residual_m=.0025,protect_m=.020,
              agreement_m=.005,neighbourhood=3,units='metres; integer centres')
def blend(a,b,c):
    # A and C are coarser/finer reciprocal matches. Each scale casts at most one vote.
    # Reduce 1024 -> 512 by choosing the subpixel with greatest bidirectional evidence.
    y=a['pure'].repeat(2,axis=0).repeat(2,axis=1)
    x=b['pure']
    def split(z):
        h,w=z.shape
        return z.reshape(h//2,2,w//2,2).transpose(0,2,1,3).reshape(h//2,w//2,4)
    fine=split(c['pure']);priority=split(c['strong']).astype(float)*2+split(c['dual_score'])
    priority=np.where(fine>0,priority,-99.)
    z=np.take_along_axis(fine,priority.argmax(-1)[...,None],axis=2)[...,0]
    # Ignore ties without a measured vote. Prioritize the central scale.
    mat=np.stack([x,y,z])
    diff=abs(mat[:,None]-mat[None,:])
    support=(diff<=SETTINGS['consent'])&(mat[None]>0)&(mat[:,None]>0)
    j=support.sum(1).argmax(0)
    mask=np.take_along_axis(support,j[None,None],axis=0)[0]
    norm=mask.sum(0)
    w=mask.astype('f')*np.array([2.,1.,1.],dtype='f')[:,None,None]
    best=(w*mat).sum(0)/np.maximum(w.sum(0),1.e-6)
    return np.where(norm>=2,best,0.),norm
def local_plane(z,dev):
    # Weighted least squares of 1/z = a + b*dx + c*dy, pixel offsets relative
    # to each query. Analytic intercept only; no held-out interpolation masks.
    p=SETTINGS;r=p['radius']
    Z=torch.tensor(z,device=dev,dtype=torch.float32)
    mask=Z>0
    inv=torch.where(mask,1./Z.clamp_min(.2),0.)
    q=torch.arange(-r,r+1,device=dev,dtype=torch.float32)
    y,x=torch.meshgrid(q,q,indexing='ij')
    g=torch.exp(-.5*(x.square()+y.square())/(p['sigma']**2))
    g=g/g.sum()
    filters=torch.stack([g,g*x,g*y,g*x*x,g*x*y,g*y*y,torch.ones_like(x)])
    fields=torch.stack([mask.float(),inv,inv.square()])
    v=F.conv2d(fields[:,None],filters[:,None],padding=r)
    m=v[0,0].clamp_min(1.e-6)
    u,t,xx,xy,yy=v[0,1:6]/m
    X=xx-u*u;Y=yy-t*t;C=xy-u*t
    D=(X*Y-C*C).clamp_min(1.e-9)
    avg,px,py=v[1,:3]/m
    sx=px-u*avg;sy=py-t*avg
    bx=(Y*sx-C*sy)/D;by=(X*sy-C*sx)/D
    intercept=avg-u*bx-t*by
    estimate=1./intercept.clamp_min(.2)
    rmse=(v[2,0]/m-avg.square()-sx*bx-sy*by).clamp_min(0.).sqrt()*estimate.square()
    mineig=.5*(X+Y-((X-Y).square()+4.*C.square()).sqrt())
    spread=(mineig>=p['spread'])&((Y*u*u+X*t*t-2*C*u*t)/D<=1.5)
    enough=(v[0,6]>=p['min_points'])&spread
    ok=enough&(rmse<=p['max_score_residual_m'])&(estimate>.35)&(estimate<2.)
    pred=torch.where(mask,Z,torch.where(ok,estimate,0.))
    return pred.cpu().numpy(),rmse.cpu().numpy(),enough.cpu().numpy()
def vote(cams,i,z,anchors):
    from scipy.ndimage import maximum_filter,minimum_filter
    hit=(z>0).ravel()
    xyz=points(cams[i],z)[hit]
    seen=np.zeros(len(xyz),int); veto=seen.copy();near=seen.copy();geo=seen.copy()
    for j,w in cams.items():
        uv,t,ok=reproject(w,xyz);x,y=uv.T
        g=w['g'][y,x];has=ok&(g>0)
        seen+=has;veto+=has&(g-t>.020);near+=has&(abs(g-t)<=.005)
        if i==j: continue
        zref=w['pure']
        # Match one real depth sample in the projected 3x3 neighbourhood.
        pad=np.pad(zref,1)
        agree=np.zeros(len(t),bool)
        for k in range(3):
            for l in range(3):
                zz=pad[y+k,x+l]
                agree|=(zz>0)&(abs(t-zz)<=.005)
        geo+=ok&agree
    def full(a):
        b=np.zeros(z.size,a.dtype);b[hit]=a;return b.reshape(z.shape)
    credible=(geo>=1)|((near>=2)&(anchors.ravel()[hit]>0))
    return full(credible),full(veto>0),full(near),full(geo)
def mesh_footprint(scene,v,z):
    uv=np.indices(z.shape)[::-1].reshape(2,-1).T
    depth,_,_=s.cast(scene,s.raw_rays(v,uv),2)
    return depth.reshape(z.shape)
def small(c):
    return {k:c[k] for k in ('pure','strong','dual_score','g','K','w2c')}
def build(n,dev):
    import open3d as o
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    root=folder('R7');key=f'scan{n}';dst=root/'7D'/key
    if (dst/'sealed.json').exists():raise FileExistsError(dst)
    start=time.monotonic()
    old=s.read(root/'6F7C/frozen.json')[key]
    bank={arm:old[arm] for arm in ('A0','clean','addition')}
    for e in bank.values():s.verified(Path(e['path']),e['sha'])
    mesh,scene=s.mesh_scene(Path(bank['clean']['path']),2)
    original=(np.asarray(mesh.vertices),np.asarray(mesh.triangles))
    cams={i:small(view(n,512,i)) for i in IDS}
    log={};blocks={k:[original] for k in ('rawadd','cross','noveto','connected','frontier')}
    mt={}
    for i,c in cams.items():
        z,norm=blend(small(view(n,256,i)),c,small(view(n,1024,i)))
        new,res,spread=local_plane(z,dev)
        trust,veto,near,geo=vote(cams,i,new,z)
        proposal=new*trust
        guard=proposal*(~veto)
        depth=mesh_footprint(scene,c,z)
        # The intervention must affect an input ray by >5mm, or create a hit.
        # Keep triangles adjacent to such pixels if other vertices are supported.
        imp=(guard>0)&((~np.isfinite(depth))|(depth-guard>.005))
        from scipy.ndimage import maximum_filter
        frontier=(maximum_filter(imp.astype(np.uint8),size=3)>0)*guard
        arms=dict(rawadd=c['pure'],cross=z*trust*(~veto),noveto=proposal,connected=guard,frontier=frontier)
        fn=dst/f'vote{i}.npz'
        s.npz_atomic(fn,**arms,consensus=z,plane=new,multi=norm,fit=res,spread=spread,veto=veto,near=near,
                     geo=geo,impact=imp,parent=depth)
        log[i]=dict(file=s.sha(fn),seed=int((z>0).sum()),proposed=int((new>0).sum()),
                    expanded=int(((guard>0)&(z==0)).sum()),veto=int(veto.sum()),imp=int(imp.sum()))
        for arm,dep in arms.items():
            b=grid_mesh(c,dep)
            blocks[arm].append(b)
            log[i][arm]=dict(points=int((dep>0).sum()),faces=len(b[1]))
        print(n,i,log[i],flush=True)
    for arm,parts in blocks.items():
        bank[arm]=write_mesh(dst/(arm+'.ply'),parts)
        mt[arm]=bank[arm]['faces']-len(original[1])
        print(n,arm,mt[arm],flush=True)
    s.put(dst/'sealed.json',dict(bank=bank,scan=n,seconds=time.monotonic()-start,anchors=log,added=mt,
         policy=SETTINGS,source=s.sha(Path(__file__)),prior=s.sha(root/'6F7C/frozen.json')))
def check(dev):
    y,x=np.indices((64,64));z=1./(1.4+.002*x-.001*y)
    a=np.where((x+y)%2==0,z,0.).astype('f')
    b,_,_=local_plane(a,dev)
    assert abs(b[8:-8,8:-8]-z[8:-8,8:-8]).max()<.0001
    b,_,_=local_plane(np.zeros_like(a),dev);assert not b.any()
    def plane(n,d):return dict(pure=np.full((n,n),d,'f'),strong=np.ones((n,n),bool),dual_score=np.ones((n,n),'f'))
    c,_=blend(plane(5,.4),plane(10,.7),plane(20,.7));assert np.allclose(c,.7)
    c,_=blend(plane(5,.4),plane(10,.7),plane(20,.85));assert not c.any()
    print('PASS local inverse depth, null surface, scale ties and separation',dev)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['check','build','seal']);a.add_argument('--device',default='cuda')
    a.add_argument('--scan',type=int,choices=NS);p=a.parse_args()
    if p.mode=='check':check(p.device)
    if p.mode=='build':build(p.scan,p.device)
    if p.mode=='seal':
        from .r7_mesh import seal
        seal('7D')

