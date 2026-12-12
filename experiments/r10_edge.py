"""R10B: self-test the support distance of two occluded continuations at each break.
Inputs are only the three original 1200-square cameras and their frozen estimates.
The 2x2 choices at a strip stay fixed through its entire continuation.
"""
from pathlib import Path
import argparse,time
import numpy as np
import torch
from . import real_anchor_surface as io
from .r7_mesh import folder,NS,IDS,write_mesh,merge
from .r8_recheck import tri,cast
from .r9_direct import readmap
from .r9_connect import prior9,measure_area,compact
from .r10_mesh import parent10
from .r10_ring import projections

HORIZON=12
MODES=('flat','plane','chosen')
@torch.no_grad()
def predict(v,sxy,direction,dev="cuda"):
    # sxy has two adjacent far-side pixels per directed gap.
    dtype=torch.float64
    N=len(sxy);L=HORIZON
    z=torch.as_tensor(v['z'],dtype=dtype,device=dev)
    K=torch.as_tensor(v['K'],dtype=dtype,device=dev)
    E=torch.as_tensor(v['w2c'],dtype=dtype,device=dev)
    xy=torch.as_tensor(sxy.reshape(-1,2),device=dev,dtype=torch.long)
    dn=torch.as_tensor(direction,device=dev,dtype=torch.long)
    tangent=torch.as_tensor([abs(direction[1]),abs(direction[0])],device=dev,dtype=torch.long)
    def read(ij):
        x,y=ij.unbind(-1)
        ok=(x>=0)&(x<512)&(y>=0)&(y<512)
        t=z[y.clamp(0,511),x.clamp(0,511)]
        return torch.where(ok&(t>0)&torch.isfinite(t),t,0.)
    a,b=torch.meshgrid(torch.arange(-6,1,device=dev),torch.arange(-2,3,device=dev),indexing='ij')
    a=a.flatten();b=b.flatten()
    off=a[:,None]*dn+b[:,None]*tangent
    # Fit 1/z = 1/z0 + gu*u + gv*v. No samples in the future half-plane.
    def fit(p):
        anchor=read(p)
        q=read(p[:,None]+off)
        valid=(q>0)&(anchor[:,None]>0)&((q-anchor[:,None]).abs()<(.004+.004*a.abs()+.002*b.abs()))
        true_q=torch.where(valid,q,anchor[:,None])
        r=(1./true_q.clamp_min(.02)-1./anchor[:,None].clamp_min(.02))
        w=valid.double()/(1.+.08*a*a+.25*b*b)
        for step in range(2):
            A=(w*a*a).sum(1)+1.e-8
            B=(w*a*b).sum(1);C=(w*b*b).sum(1)+1.e-8
            f=(w*a*r).sum(1);g=(w*b*r).sum(1)
            D=A*C-B*B
            u=(f*C-g*B)/D;t=(A*g-B*f)/D
            rr=(r-u[:,None]*a-t[:,None]*b)*anchor[:,None].square()
            w=w/(1.+(rr/.002).square())
        validfit=(valid.sum(1)>=10)&(D>1.)&(anchor>.02)&((u*anchor.square()).abs()<.004)
        return anchor,torch.where(validfit,u,0.),validfit
    base,du,good=fit(xy)
    def advance(z0,g,h):
        return 1./(1./z0.clamp_min(.02)+g*h).clamp_min(.05)
    errors=[];validations=[]
    bands=[1,4,8,12]
    for h in bands:
        b0,grad,ok=fit(xy-h*dn)
        test=advance(b0,grad,h)
        valid=(b0>0)&(base>0)
        error=torch.stack([(b0-base).abs(),(test-base).abs()],1).reshape(N,2,2)*1000.
        avail=torch.stack([valid,valid&ok&good],1).reshape(N,2,2)
        errors.append(torch.where(avail,error,torch.full_like(error,1.e4)).amax(1))
        validations.append(avail.all(1))
    error=torch.stack(errors,1);avail=torch.stack(validations,1)
    reliable=(error<=5.)&avail
    passed=reliable.int().cumprod(1)
    extent=(passed*torch.tensor(bands,device=dev)[None,:,None]).amax(1)
    cost=(torch.where(passed.bool(),error,torch.zeros_like(error))).sum(1)
    choose=(extent[:,1]>extent[:,0])|((extent[:,1]==extent[:,0])&(cost[:,1]+.25<cost[:,0]))
    limit=extent.max(1).values
    h=torch.arange(L+1,device=dev)
    uv=xy[:,None]+dn*h[:,None]
    ground=read(uv).reshape(N,2,L+1)
    k0=base[:,None].expand(-1,L+1).reshape(N,2,L+1)
    k1=advance(base[:,None],du[:,None],h).reshape(N,2,L+1)
    k2=torch.where(choose[:,None,None],k1,k0)
    uvh=torch.cat([uv,torch.ones_like(uv[:,:,:1])],-1)
    U=uvh.to(dtype)@torch.linalg.inv(K).T
    mesh={};nedge=torch.arange(N,device=dev).view(-1,1)
    for key,Z in zip(MODES,[k0,k1,k2]):
        # Require the proposed continuation to be occluded in its source.
        inside=((ground[:,:,1:]>0)&(Z[:,:,1:]>=ground[:,:,1:]-.0005)).all(1)
        ok=inside&((Z[:,0,1:]-Z[:,1,1:]).abs()<=.006)&((Z[:,:,1:]-Z[:,:,:-1]).abs()<=.006).all(1)
        if key=='chosen':ok&=h[None,1:]<=limit[:,None]
        lengths=ok.int().cumprod(1).sum(1)
        active=h[None,:-1]<lengths[:,None]
        idx=nedge*(2*(L+1))+h[None,:-1]
        i=idx[active]
        f=torch.stack([torch.stack([i,i+1,i+L+1],1),torch.stack([i+1,i+L+2,i+L+1],1)],1).reshape(-1,3)
        # Winding is consistent with grid_mesh: vertical then horizontal.
        if direction not in [(-1,0),(0,1)]:f=f[:,[0,2,1]]
        X=(U*Z.reshape(-1,L+1,1)-E[:3,3])@E[:3,:3]
        X=X.reshape(-1,3)
        along=h[None,1:].expand(N,-1)[active].repeat_interleave(2)
        ids=nedge.expand(-1,L)[active].repeat_interleave(2)
        if len(f):
            x,ff=compact(X.cpu().numpy(),f.int().cpu().numpy())
            mesh[key]=(x,ff,along.cpu().numpy(),ids.cpu().numpy())
    return mesh,dict(error=error.float().cpu().numpy(),pass_cv=passed.cpu().numpy(),extent=extent.cpu().numpy(),
                     use_plane=choose.cpu().numpy(),length=limit.cpu().numpy(),plane_ok=good.reshape(N,2).cpu().numpy())

def source(vs,d):
    parts={k:[] for k in MODES}
    keys={};total=0
    for view,v in enumerate(vs):
        y,x=np.indices((512,512))
        z=v['z']
        for code,(dx,dy) in enumerate([(1,0),(-1,0),(0,1),(0,-1)]):
            sx,sy=abs(dy),abs(dx)
            h=np.roll(z,(-dy,-dx),axis=(0,1))
            far=(z>0)&(h>0)&(z-h>.006)
            q=np.roll(z,(-sy,-sx),axis=(0,1))
            both=far&np.roll(far,(-sy,-sx),axis=(0,1))&(abs(q-z)<=.006)
            both&=(x+sx<512)&(y+sy<512)&(x+dx>=0)&(x+dx<512)&(y+dy>=0)&(y+dy<512)
            start=np.stack([x[both],y[both]],1)
            if not len(start):continue
            uv=np.stack([start,start+[sx,sy]],1)
            for a in range(0,len(uv),8192):
                u=uv[a:a+8192];n=len(u)
                mesh,check=predict(v,u,(dx,dy))
                for k,(xx,f,level,ids) in mesh.items():
                    parts[k].append((xx,f,level,ids+total))
                for k,m in dict(check,uv=u,view=np.full(n,view),direction=np.full(n,code)).items():keys.setdefault(k,[]).append(m)
                total+=n
    bank={k:np.concatenate(v) for k,v in keys.items()}
    print('CV',total,'positive',int((bank['length']>0).sum()),'plane',int(bank['use_plane'].sum()),
          'bands',*[int((bank['length']==k).sum()) for k in [0,1,4,8,12]],flush=True)
    io.npz_atomic(d/'tests.npz',**bank)
    return parts

def parent_block(ref):
    m,s=tri(ref)
    return np.asarray(m.vertices).copy(),np.asarray(m.triangles).copy(),s

def run(n):
    t=time.monotonic();d=folder('R10')/'10B'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    bank=parent10(n);bank.update(prior9(n,['bridge20'],'9B1'))
    vs=[readmap(n,k) for k in IDS]
    for v in vs:v['z']=v['direct']
    P,Q,S=parent_block(bank['direct']);dp,dq,S2=parent_block(bank['donly'])
    uv=np.indices((512,512))[::-1].reshape(2,-1).T
    rays=np.concatenate([io.raw_rays(v,uv) for v in vs])
    T=np.concatenate([v['z'].ravel()*1000. for v in vs])
    z0,_=cast(S,rays);z1,_=cast(S2,rays)
    del S,S2
    parts=source(vs,d)
    stats={};traces={}
    for key,blocks in parts.items():
        X,F=merge([(x,f) for x,f,_,_ in blocks])
        level=np.concatenate([e for _,_,e,_ in blocks]);ids=np.concatenate([i for _,_,_,i in blocks])
        v,o=projections(X,vs)
        c,_=projections(X[F].mean(1),vs)
        keep=(c>=-5.)&(v[F].min(1)>=-5.)
        masks={key:keep}
        if key=='flat':masks.update(flat_raw=np.ones(len(F),bool),flat_short=keep&(level<=4))
        if key=='plane':masks.update(plane_raw=np.ones(len(F),bool))
        if key=='chosen':masks.update(combined=keep,strict=keep&(c>5.)&(v[F].min(1)>=-1.))
        io.npz_atomic(d/(key+'-index.npz'),level=level,seed=ids,margin=c.astype('f4'),vert=v[F].min(1).astype('f4'),**masks)
        traces[key]=io.sha(d/(key+'-index.npz'))
        for name,sel in masks.items():
            x,f,zp=(dp,dq,z1) if name=='combined' else (P,Q,z0)
            add=compact(X,F[sel])
            bank[name]=write_mesh(d/(name+'.ply'),[(x,f),add])
            stat=measure_area([add])
            m,s=tri(bank[name]);z,face=cast(s,rays)
            assert np.array_equal(np.asarray(m.vertices)[:len(x)],x)
            wrong=(T>0)&(np.abs(zp-T)<=5.)&(~np.isfinite(z)|(np.abs(z-T)>5.))
            early=(T>0)&(z<T-20)&(~np.isfinite(zp)|(zp>=T-20))
            stat.update(new_early=int(early.sum()),agree_loss=int(wrong.sum()),from_append=int((wrong&(face>=len(f))).sum()),
                        slots=int(sel.sum()),parent='donly' if name=='combined' else 'direct')
            stats[name]=stat
            print(name,stat['faces'],round(stat['area_mm2']),stat['new_early'],stat['agree_loss'],stat['from_append'],flush=True)
            del m,s
    io.put(d/'sealed.json',dict(scan=n,bank=bank,code=io.sha(Path(__file__)),source=io.sha(folder('R9')/'6F9A/frozen.json'),
            tests=io.sha(d/'tests.npz'),indices=traces,stats=stats,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);p.add_argument('--scan',choices=NS,required=True,type=int)
    run(p.parse_args().scan)

