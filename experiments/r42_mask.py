"""R42B. Apply the aperture before any networks and enforce its support through the field.
No label, held-out camera or held-out geometry is read. Non-masked arms keep R41 solvers.
"""
import numpy as np,torch
from unittest.mock import patch
from . import r39_input as front, r32_probe as probe, r32_motion as motion, r32_transport as transport
from . import r39_measure as measure, r33_refit as refit, r34_photo as photo, r39_field as field
from . import r33_light as light, r22_fit, r33_order, r41_triplet as k
from .r42_camera import T,arr,precise,table,io

def valid_map(masks):
    m={s:T(v,torch.bool) for s,v in masks.items()}
    # Only complete bilinear footprints are used to transfer high-resolution depth.
    h,b=m['std'].shape[-2:]
    g=front.uvgrid(h,b)[...,:2]
    support=torch.stack([front.sample(z.float(),(g+.5)*1.5-.5)>.99999 for z in m['fine']])
    keep=m['std']&support
    assert keep.any() and (~keep).any()
    m['std']=keep
    return m

def flow39(w,net,m):
    # Mirror neutral39's six calls, but exclude invalid samples before and after flow.
    order=iter(front.permutations(range(3),2))
    def readwarp(net,a,b,grid,uv):
        i,j=next(order);h,width=b.shape[:2]
        valid=front.inside(grid,h,width,0)&m[i]&(front.sample(m[j].float(),grid)>.99999)
        target=torch.where(valid[...,None],front.sample(b,grid),.5)
        prep=lambda x:(x*2-1).permute(2,0,1)[None].contiguous()
        flow=net(prep(torch.where(m[i,...,None],a,.5)),prep(target),num_flow_updates=12)[-1][0].permute(1,2,0)
        u=uv+flow;q=front.sample(grid,u)
        assert torch.isfinite(flow).all() and torch.isfinite(q).all()
        mask=(m[i]&(front.sample(valid.float(),u)>.9999)&(front.sample(m[j].float(),q)>.99999)
              &front.inside(u,h,width)&front.inside(q,h,width)&front.inside(uv,h,width))
        return q,mask
    with patch.object(front,'readwarp',readwarp):
        pairs,rows=front.neutral39(w,net)
    for (i,j),v in pairs.items():assert not (v['neutral']&~m[i]).any()
    return pairs,rows

def edge(m):
    origin=transport.coeff32
    def masked(tex,z,step,smooth):
        a=origin(tex,z,step,smooth)
        valid=transport.resize32(m.float(),z.shape[-2:],True)>.9999
        return [(ax,u*valid*valid.roll(1,ax),v*valid*valid.roll(-1,ax)) for ax,u,v in a]
    return masked

def movement(w,m,d,identity):
    class Supported(motion.Motion32):
        def __init__(self,*args):
            def form(*a,**kw):
                g,ok=orig(*a,**kw)
                active=m[len(self.master)].reshape(-1,1)
                return (*g[:4],g[4]*active),ok
            orig=r22_fit.form
            with patch.object(r22_fit,'form',form):super().__init__(*args)
            for cross,j in self.visible:self.visible[cross,j]&=m[j]
            self.modes*=m[:,None]
    with patch.object(k,'Motion32',Supported):
        a=k.movement(w,'K',d,identity)
    assert np.array_equal(a['z'][~arr(m)],w['center'][~arr(m)])
    return a

def remeasure(w,K,im,z,m):
    # R34 sweep unchanged except for the validity of both sampled photos.
    # Exclude any cost support outside the observed footprint; require reverse support too.
    sample=photo.sample;M=m['std'];full=m['full']
    def sweep(n,w,K,im,z,i,j,steps,width):
        h,b=z.shape[-2:];uv=photo.uvgrid(h,b)
        src=(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2]
        A=sample(im[i],src)
        validA=M[i]&(sample(full[i].float(),src)>.99999)
        channels=T([.299,.587,.114]);lum=A@channels;right=im[j]@channels
        fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
        P=photo.grid_33(w,K,z,i,j);x=torch.linspace(-12,12,steps,device='cuda')
        rows=[];zero=steps//2
        for dt in x.split(6):
            co,t=photo.position(P,z[i]+.001*dt[:,None,None])
            good=(co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(t>.15)
            good&=validA[None]&(sample(full[j].float(),co)>.99999)
            rows.append(photo.cost(lum,sample(right,co),good,fold,width))
        a,b0=torch.cat(rows,dim=1).unbind()
        d0,idx,y0=photo.choose(a,x);d1,jdx,y1=photo.choose(b0,x)
        C=.5*(a+b0);d,idx2,v=photo.choose(C,x)
        alt=torch.where((x[:,None,None]-x[idx2]).abs()>=2.,C,3.).amin(0)
        gain=C[zero]-v;cross=b0[zero]-photo.gather(b0,idx);chk=photo.gather(b0,idx)
        q,t=photo.transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
        visible=(q>=1.).all(-1)&(q<T([b-2,h-2])).all(-1)&(t>.15)
        visible&=validA&(sample(M[j].float(),q)>.99999)
        gap=(t-sample(z[j],q))*1000.
        ok=visible&(v<1.20)
        valid=ok&(abs(d)<11.9)&(v<.32)&(alt-v>.04)&(gap.abs()<15.)
        folded=valid&(abs(d0-d1)<=1.)&(chk<.38)
        return dict(d=d,one=d0,other=d1,score=v,uniqueness=alt-v,gain=gain,held=cross,held_score=chk,
                    gap=gap,ok=ok,valid=valid,folded=folded,q=q,t=t)
    with patch.object(measure,'sweep',sweep):
        p=measure.measure39(0,w,K,im,z)
    assert not (p['cycle_valid']&~M).any()
    return p

def paint(views,M,c0,m,hist):
    mask={}
    bank={}
    for key in ('full','std'):
        bank[key]=[]
        for (cam,img),v in zip(views[key],m[key]):
            mask[id(cam)]=v[...,None]
            bank[key].append((cam,img*v[...,None]))
    raw=light.render
    def masked_render(cam,*a):
        o=raw(cam,*a)
        return dict(o,rgb=o['rgb']*mask[id(cam)])
    @torch.enable_grad()
    def adjoint(cam,G,rhs=None):
        c=G[3].detach().requires_grad_(True)
        y=raw(cam,*light.set_rgb(G,c))['rgb']
        g=mask[id(cam)]*(torch.ones_like(y) if rhs is None else (y.detach()-rhs))
        assert not (g[~mask[id(cam)].squeeze(-1)]!=0).any()
        v,=torch.autograd.grad(y,c,g.contiguous())
        return y.detach(),v,g
    with patch.object(light,'render',masked_render),patch.object(light,'adjoint',adjoint):
        v=light.prepare_light(bank,M,'both')
        return light.radiance(0,'field',v,c0,24,.035,True,hist)

@torch.no_grad()
def surface(trip,w,a,m,d):
    precise()
    K,E,img,_=trip;im=T(np.stack(img))/255.;z=T(a['z']);tr=[]
    p=remeasure(w,T(K),im,z,m)
    with patch.object(refit,'coeff32',edge(m['std'])):
        new,y,mask,counts=measure.refine39(0,w,a,p,tr)
    table(d/'solver.csv',tr)
    assert not (mask&~m['std']).any()
    del p
    views=dict(full=[(field.calibration(kk,e,*im.shape[1:3]),x) for kk,e,x in zip(arr(T(K)),E,im)],std=field.cameras(w))
    e=field.Device(d,field.PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=field.verify34(e);files={}
    big=field.build(w,new);fref=field.reference_cam(w,big)
    active=m['std'].flatten()
    H=tuple(v[active].contiguous() for v in big)
    F0=fref[active];c0=H[3];n=len(c0)
    assert n==int(active.sum()) and 0<n<3*672*504
    # Only active surfels exist in the optical graph. Suppress off-aperture coverage targets.
    bank=field.collect34w(e,0,w,H,y,mask)
    field.mix_mats(w,big,fref,bank)
    for q in bank:
        h,b,sub,ds=r33_order.coords(*new.shape[-2:],q['s'])
        keep=sub(m['std'][q['view']]).flatten()
        q['mix']=q['mix'][active].contiguous()
        q['coverage'][~keep]=0.
        assert (q['goal'][~keep]==0.).all()
    del big
    x0=torch.stack([c0.new_full((n,),p0) for p0 in (.24,.86)])
    tr=[];ch=[];pa=[];ex=[]
    coef,r=field.fit_w(0,e,bank,x0,'Risk4',tr);M=field.make(H,F0,coef,c0)
    for q in bank:ch.append(field.check_predictions(e,q,w,field.query(q['cam'],M),'field',0))
    assert sum(int(t['invalid'])+int(t['error']) for t in ch)==0
    del bank,q
    c,b,o,at=paint(views,M,c0,m,pa)
    rgb=field.light(M,c,b,o)
    rec=field.verify_export(0,'field',d,files,rgb,w,ex)
    assert rec['count']==n and len(ex)==3
    for a0,key in [(tr,'optical'),(ch,'checks'),(pa,'paint'),(ex,'export')]:table(d/(key+'.csv'),a0)
    io.put(d/'fit.json',dict(optical=r,chosen=at,points=n))
    return rec,counts,tests

def export(d,w,m):
    obj=k.points.cuda(k.points.read(d/'field.npz'));z=[]
    for i,(kk,e) in enumerate(zip(w['K'],w['E'])):
        io.npz_atomic(d/f'camera{i}.npz',K=kk,w2c=e,hw=np.array([504,672]))
        p=k.points.rays(obj,kk,e,504,672)
        z.append(arr(torch.where(m['std'][i],p['z'],0.)))
    Z=np.stack(z)
    io.npz_atomic(d/'median.npz',z=Z,K=w['K'],E=w['E'])
    return k.write_mesh(d/'surface.ply',k.grid(w,Z))
