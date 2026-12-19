"""Five posed photographs, calibrated full-aperture K front end.
Same strict DA3 calls, leave-one-out order probes, RAFT test, admissible
depth motion and evidence diffusion as R41/R42 generalized to three or five inputs.
Only source images and their matching extrinsics are available here.
"""
import gc,time,contextlib,sys,argparse,os
from pathlib import Path
from itertools import permutations
from unittest.mock import patch
import cv2,numpy as np,torch
from . import r44_mipmatch as M,r44_mipdata as data,r43_record as rec
from . import r41_triplet as k,r42_camera as cal,r32_probe as probe
from .r32_front import base,baseline
from .r32_probe import geometry32,uvgrid,coords,readwarp,axis,recover,solve,inside,sample,warp
from .r32_transport import coeff32,resize32,tie32
from .r32_motion import T,arr,STEPS32,precise

N=data.N
def folder(scene,stage):
    assert scene in data.SCENES and stage.isalnum()
    return rec.checked(data.base()/'K'/scene/stage)
def invert_unit(E,u):
    Z=E.copy()
    Z[...,:3,3]=(E[...,:3,3]+E[...,:3,:3]@np.array(u['origin']))/u['scale']
    return Z
def convert(K):
    Q=np.array(K,dtype='f8');Q[...,:2,2]-=.5
    return Q
def unit(E):
    C=np.linalg.inv(E)[:,:3,3];A=E[:,2,:3]
    J=np.eye(3)[None]-A[:,:,None]*A[:,None,:]
    origin=np.linalg.solve(J.sum(0),np.einsum('nij,nj->i',J,C))
    scale=float(np.median(np.linalg.norm(C-origin,axis=-1)))
    assert np.isfinite(origin).all() and 1.e-6<scale<1.e6
    return dict(origin=origin.tolist(),scale=scale)
def read(scene,pin,images=True):
    d,v,h=M.train(scene,pin)
    K=convert([p['K'] for p in v]);E=np.array([p['E'] for p in v],dtype='f8')
    u=unit(E);a=invert_unit(E,u)
    ims=[]
    if images:
        for q in v:
            x=cv2.imread(str(d/q['name']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
            assert x.shape==(q['height'],q['width'],3)
            ims.append(cv2.cvtColor(x,cv2.COLOR_BGR2RGB))
        assert len({x.shape for x in ims})==1
    assert a.shape==(N,4,4) and K.shape==(N,3,3)
    return (K,a,ims,h),dict(train=h,scene=scene,lock=pin,unit=u,K=K.tolist(),E=a.tolist(),names=[t['name'] for t in v])
def population(pin,scene,stage,code,**kwargs):
    return dict(pin=pin,scene=scene,stage=stage,code=rec.sha(Path(code).resolve()),**kwargs)
def save(p,**items):
    with rec.produce(p) as f:np.savez(f,**items)
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}

def apply(model,api,trip,side,box=False,query=None,native=False,anchor=None,source_hw=None):
    K,E,photos,hashes=trip
    assert not box and query is None and not native
    h=side*2//3
    b=len(E);assert b in (N-1,N) and len(photos)==b
    assert (not native) or (b==3 and query is None)
    sh,sw=(1200,1200 if box else 1600) if source_hw is None else source_hw
    orig=np.diag([side/sw,h/sh,1.])@K
    if query is not None:
        k,e,x=query
        assert x.shape==(h,side,3) and x.dtype==np.uint8
        K=np.concatenate([K,k[None]]);E=np.concatenate([E,e[None]])
        photos=photos+[x];orig=np.concatenate([orig,k[None]])
    marks={}
    def normalize(ext):
        first=((b-1)//2) if anchor is None else anchor
        assert 0<=first<b
        r=ext@api.affine_inverse(ext[:,first:first+1])
        c=api.affine_inverse(r[:,:b])[...,:3,3]
        length=(c[:,:,None]-c[:,None,:]).norm(dim=-1).flatten(1).amax(1)
        assert (length>1.e-6).all()
        r=r.clone();r[...,:3,3]/=length[:,None,None]
        return r
    def align(extrinsics,intrinsics,prediction,*args,**kwargs):
        ext=extrinsics.cpu().numpy();q=prediction.extrinsics.copy()
        # The R32/R41 two-camera path has rank one. Only its baseline fixes scale.
        factor=baseline(q[:2])/baseline(ext[:2]) if b==2 else api.align_poses_umeyama(
            q[:b],ext[:b],ransac=False,return_aligned=True,random_state=42)[2]
        assert np.isfinite(factor) and factor>1.e-6
        marks.update(raw=q,scale=float(factor))
        prediction.intrinsics=intrinsics.cpu().numpy()
        prediction.extrinsics=ext[...,:3,:]
        prediction.depth/=factor
        return prediction
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        if not native:stack.enter_context(patch.object(model,'_normalize_extrinsics',side_effect=normalize))
        stack.enter_context(patch.object(model,'_align_to_input_extrinsics_intrinsics',side_effect=align))
        p=model.inference(photos,extrinsics=E.copy(),intrinsics=K.copy(),align_to_input_ext_scale=True,
            infer_gs=False,use_ray_pose=False,ref_view_strategy=base.REF_VIEW,process_res=side,process_res_method=base.PROCESS_METHOD)
    torch.cuda.synchronize()
    secs=time.monotonic()-start
    assert p.processed_images.shape==(len(photos),h,side,3) and p.processed_images.dtype==np.uint8
    assert p.depth.shape==p.conf.shape==(len(photos),h,side)
    np.testing.assert_allclose(p.extrinsics,E[:,:3],atol=1.e-6)
    np.testing.assert_allclose(p.intrinsics,orig,atol=.0003,rtol=1.e-6)
    assert np.isfinite(p.conf).all() and np.isfinite(p.depth).all() and (p.depth>.01).all()
    if query is not None:
        assert np.abs(p.processed_images[-1].astype(np.int16)-x).max()<=1
    arr=dict(z=p.depth,K=p.intrinsics,E=E,raw_e=marks['raw'],fit=np.array(marks['scale']),
             rgb=p.processed_images,conf=p.conf)
    row=dict(side=side,box=int(box),native=int(native),fit=marks['scale'],median_z=float(np.median(p.depth)),
             seconds=secs,peak=torch.cuda.max_memory_allocated())
    return arr,row

def resize_expected(im,side):
    h,w=im.shape[:2];mid=round(h*side/w)
    closest=((mid+7)//14)*14
    assert closest==side*2//3,(h,w,mid,side,closest)
    x=cv2.resize(im,(side,mid),interpolation=cv2.INTER_AREA)
    if mid==closest:return x
    return cv2.resize(x,(side,closest),interpolation=cv2.INTER_CUBIC if mid<closest else cv2.INTER_AREA)
@torch.no_grad()
def net_once(model,api,trip,trace):
    K,E,rgb,hs=trip;size=rgb[0].shape[:2]
    def run(ii,res):
        out=(res*2//3,res)
        q=(cal.unscale(K[ii],size,out),E[ii],[rgb[i] for i in ii],hs)
        a,t=apply(model,api,q,res,source_hw=size)
        inv=np.argsort(ii)
        r={k:a[k][inv] for k in ('K','E','rgb','z','conf')}
        error=float(np.abs(cal.resize(K[sorted(ii)],size,out)-r['K']).max())
        err=max(int(np.abs(resize_expected(rgb[i],res).astype('i2')-x).max()) for i,x in zip(sorted(ii),r['rgb']))
        assert error<.0005 and err<=1,(error,err)
        trace.append(dict(order='-'.join(str(i) for i in ii),maxK=error,maxRGB=err,**t))
        print('DA5',ii,res,t['median_z'],err,error,t['seconds'],flush=True)
        return r
    w=run(list(range(N)),672);hi=run(list(range(N)),1008)
    h,b=w['z'].shape[1:];grid=uvgrid(h,b)
    fine=torch.stack([sample(T(d),((grid@torch.linalg.inv(T(k0)).T)@T(g).T)[...,:2])
        for d,k0,g in zip(hi['z'],w['K'],hi['K'])])
    pairs={}
    for omit in range(N):
        idx=[i for i in range(N) if i!=omit]
        x=run(idx,672);y=run(idx[::-1],672)
        for loc,i in enumerate(idx):
            for cur in (x,y):assert np.array_equal(cur['rgb'][loc],w['rgb'][i])
            pairs[omit,i]=(T(x['z'][loc])+T(y['z'][loc]))*.5
    mids=torch.stack([torch.stack([pairs[j,i] for j in range(N) if j!=i]) for i in range(N)])
    z=T(w['z'])
    basis=(torch.cat([mids-z[:,None],(fine-z)[:,None]],1)*1000.).clamp(-15.9,15.9).contiguous()
    assert torch.isfinite(basis).all() and basis.shape==(N,N,448,672)
    return w,arr(basis)
@torch.no_grad()
def neutral39(w,net):
    k,e,z,X=T(w['K']),T(w['E']),T(w['z']),T(w['rgb'])/255.
    h,b=z.shape[-2:];uv=uvgrid(h,b)[...,:2];bank={};rows=[];pairs={}
    for i,j in permutations(range(N),2):
        P=geometry32(k,e,i,j,z)
        q,valid=readwarp(net,X[i],X[j],coords(P,z[i],0),uv)
        center,u,v,t0=axis(P,z[i])
        y=((q-center)*u).sum(-1);d,ok=recover(P,z[i],y)
        _,err,possible0,possible=solve(P,q)
        aligned=valid&possible&(err<=.75)&ok&(t0>.1)
        bank[i,j]=(q,valid&bool(int(aligned.sum())>100),center,u,v,t0,y,d,ok)
    for i,j in permutations(range(N),2):
        q,valid,center,u,v,t0,y,d,ok=bank[i,j]
        back,other=bank[j,i][:2]
        fb=(sample(back,q)-uv).norm(dim=-1)
        epi=abs(((q-center)*v).sum(-1))
        spot=ok&valid&(t0>.1)&(epi<=.75)&(abs(y)<150.)
        cycle=spot&(sample(other.float(),q)>.999)&(fb<=1.)
        weight=(1.+(epi/.45).square()+(fb/.6).square()).reciprocal()
        pairs[i,j]=dict(zero=torch.where(ok,d,z[i]),neutral=cycle,cycle_score=weight,fb=fb)
        rows.append(dict(i=i,j=j,valid=int(valid.sum()),epipolar=int(spot.sum()),kept=int(cycle.sum()),
            epi=float(epi[cycle].mean()) if cycle.any() else None))
    return pairs,rows

def reduce32(w,measure,kind='zero'):
    z=T(w['z']);k=T(w['K']);e=T(w['E']);h,b=z.shape[-2:];edge=[];status=[]
    for i in range(len(z)):
        items=[]
        for j in range(len(z)):
            if j==i:continue
            m=measure[i,j]
            if kind=='direct':
                X=m['direct'];ok=m['direct_ok'];weight=(1.+(m['direct_fb']/.6).square()+(m['direct_epi']/.45).square()).reciprocal()
            elif kind=='plane':
                X=m['plane'];ok=m['plane_ok'];weight=torch.ones_like(X)*.5
            else:
                X=m['zero'] if kind not in ('fix','mean') else m['fix' if kind=='fix' else 'avg']
                ok=m['neutral'] if kind=='zero' else m['support']&m['same']
                weight=m[dict(response='rank',scatter='scatter_score').get(kind,'cycle_score')]
            dz=1000.*(X/z[i]).log()
            ok=ok&(abs(dz)<105.)&(weight>.03)
            items.append((X,dz,weight,ok,j))
        # A single unambiguous match is allowed. Conflicting independent cameras are deferred.
        valid=torch.stack([p[3] for p in items])
        depth=torch.stack([p[0] for p in items])
        both=valid.sum(0)>=2
        spread=depth.masked_fill(~valid,-torch.inf).amax(0)-depth.masked_fill(~valid,torch.inf).amin(0)
        conflict=both&(spread>.003)
        W=torch.stack([v[2]*v[3]*(~conflict) for v in items]);tot=W.sum(0)
        center=(W*torch.where(W>0,torch.stack([v[1] for v in items]),0.)).sum(0)/tot.clamp_min(1.e-7)
        kept=tot>0
        status.append(dict(single=(kept&~both),paired=both&~conflict,conflict=conflict,
                           keep=kept,delta=center,weight=tot))
        for no,(X,dz,weight,ok,j) in enumerate(items):
            P=geometry32(k,e,i,j,z);projected,actual=warp(P,X)
            # At the triangulated world point, log-depth slopes are transformed, not copied.
            A=P[0][...,2]*X/actual.clamp_min(.01)
            far=sample(z[j],projected)
            on=inside(projected,h,b)&(actual>.1)&(A>.25)&(A<3.)
            dst=1000*(actual.clamp_min(.01)/far).log()
            good=on&(abs(dst)<105.)&(W[no]>0)
            edge.append((i,j,projected,weight*good,torch.where(good,dz,0.),torch.where(good,dst,0.),A.clamp(.25,3.)))
    fields={name:torch.stack([v[name] for v in status]) for name in status[0]}
    valid=fields['keep'];u=fields['delta'];median=u[valid].median() if valid.sum()>=256 else z.new_zeros(())
    per=torch.stack([v[g].median() if g.sum()>=256 else median for v,g in zip(u,valid)])
    return fields,edge,median,per

def diffuse32(w,fields,links,offset,smooth=False,cross=False,swap=False):
    z=T(w['z']);rgb=T(w['rgb']).permute(0,3,1,2)/255.;h,b=z.shape[-2:]
    weight=fields['weight'];obs=fields['delta'];base=offset.reshape(-1,1,1).expand_as(obs)
    if swap:
        # Same support and displacement multiset, assigned to different observations within each view.
        obs=obs.clone()
        for v,m in zip(obs,fields['keep']):v[m]=v[m].roll(int(m.sum())//2)
    x=None
    for step in (16,8,4,2,1):
        res=((h+step-1)//step,(b+step-1)//step)
        g=resize32(weight,res,True)
        center=resize32(base,res,True);signal=resize32(weight*obs,res,True)
        Y=resize32(rgb.reshape(-1,h,b),res,True).reshape(len(z),3,*res)
        S=resize32(z,res,True)
        adj=coeff32(Y,S,step,smooth)
        x=center.clone() if x is None else resize32(x,res)
        # The coarse prior weakens towards high resolution. Keep the measured depths sharp.
        fidelity=4. if step==1 else 1.5
        prior=.0015*step**.5
        den=fidelity*g+prior+sum(a+b0 for _,a,b0 in adj)
        num=fidelity*signal+prior*center
        for l in range(32):
            total=sum(x.roll(1,ax)*wa+x.roll(-1,ax)*wb for ax,wa,wb in adj)
            if cross and step==1:
                extra,wd=tie32(x,links)
                nxt=(total+num+1.5*extra)/(den+1.5*wd)
            else:nxt=(total+num)/den
            x=(x*.2+nxt*.8).clamp(-105,105)
    return x

def bounds32(w,measure,f,x):
    # Use the identical accepted pair set as 32C2.
    z=T(w['z']);k=T(w['K']);e=T(w['E']);h,b=z.shape[-2:]
    zero_field=torch.zeros_like(z);limit=torch.full_like(z,24.)
    lo,hi=-limit.clone(),limit.clone()
    front,back=-limit.clone(),limit.clone()
    estimate=z*(.001*f['delta']).exp()
    gates=f['keep'];count=torch.zeros_like(z,dtype=torch.int32);clash=zero_field.clone();invalid=zero_field.clone()
    for i,j in permutations(range(len(z)),2):
        P=geometry32(k,e,i,j,z);m=measure[i,j];read=m['zero']
        use=gates[i]&m['neutral']&(m['cycle_score']>.03)&(abs(1000.*(read/z[i]).log())<105.)
        count[i]+=use.int()
        # Independent image-space constraints in physical pixels. Wider if the measured cycle is poor.
        err=.6+.4*m['fb'].clamp(0.,1.)
        left,okl=recover(P,read,-err);right,okr=recover(P,read,err)
        active=use&okl&okr;invalid[i]+=(use&~active)
        assert ((left[active]<read[active])&(read[active]<right[active])).all()
        lo[i]=torch.where(active,torch.maximum(lo[i],(left-x[i])*1000),lo[i])
        hi[i]=torch.where(active,torch.minimum(hi[i],(right-x[i])*1000),hi[i])
        # Check a moved point against a measured ray in the other source photo.
        # Every footprint center that newly enters a verified free ray is a collision.
        def intrusion(y):
            uv,d=warp(P,y)
            vis=inside(uv,h,b)&(d>.1)&(sample(gates[j].float(),uv)>.999)
            hit=sample(estimate[j],uv)
            return torch.where(vis,(1000*(hit-d)-2.5).relu(),torch.zeros_like(d))
        base=intrusion(x[i]);clash[i]+=base>0
        for sign in (-1,1):
            bound=torch.full_like(base,24.);last=0.
            for step in STEPS32:
                worse=intrusion(x[i]+.001*sign*step)>base+.05
                bound=torch.where(worse&(bound>last),last,bound)
                last=step
            if sign<0:front[i]=torch.maximum(front[i],-bound)
            else:back[i]=torch.minimum(back[i],bound)
    assert torch.equal(count>0,gates) and torch.equal(count>=2,f['paired'])
    # Include the fixed parent, even if it violates a correspondence. Never force a snap.
    a=lo.clamp_max(0.);b0=hi.clamp_min(0.)
    low=torch.maximum(a,front);high=torch.minimum(b0,back)
    assert ((low>=-24)&(low<=0)&(high<=24)&(high>=0)).all()
    move=lambda v:v.roll((h//2,b//2),dims=(1,2))
    # Preserve the on/off mask, use one constant on each stratum and sign.
    def typical(r):
        a=r.clone()
        for sel in (gates,~gates):
            if sel.any():a[sel]=r[sel].mean()
        return a
    fix=limit*(~gates)
    modes=dict(open=(-limit,limit),local=(a,b0),space=(front,back),joint=(low,high),
            shift=(move(low),move(high)),hold=(-fix,fix),typical=(typical(low),typical(high)),loss=(-limit,limit))
    meta=dict(points=int(z.numel()),anchors=int(gates.sum()),incompatible=int((lo>hi).sum()),
       outside=int(((lo>0)|(hi<0)).sum()),bad=int(invalid.sum()),already=int((clash>0).sum()),
       block=int(((front>-24)|(back<24)).sum()),blocked_off=int((((front>-24)|(back<24))&~gates).sum()),
       plus=float(high.mean()),minus=float(-low.mean()),offplus=float(high[~gates].mean()),offminus=float(-low[~gates].mean()))
    return modes,meta

@torch.no_grad()
def execute(scene,pin,tag):
    k.reset39();precise();t=time.monotonic();trip,meta=read(scene,pin)
    d=folder(scene,tag)
    req=population(pin,scene,tag,__file__,source=meta,da3=k.base.UPSTREAM_SHA,weights=k.base.FILES,raft=k.SHA,
       grid=[448,672],fine=[672,1008],selection=f'all{N}/LOO{N-1}',anchors=f'all{N*(N-1)}',max_spread=.003)
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE5',scene,tag,flush=True);return
    rec.put(d/'request.json',req)
    sub=d/'priors'
    if not (sub/'verified.json').exists():
        model,api,_=k.setup();rows=[]
        with k.kernel39('strict'):
            w,basis=net_once(model,api,trip,rows)
        assert len(rows)==2+2*N
        rec.table(sub/'sensors.csv',rows);save(sub/'sensors.npz',**w,basis=basis)
        rec.seal(sub,req,[sub/'sensors.npz',sub/'sensors.csv'])
        del model,basis;gc.collect();torch.cuda.empty_cache()
    rec.verify(sub,req)
    w=load(sub/'sensors.npz');net=k.getnet()
    pairs,rows=neutral39(w,net);assert len(rows)==N*(N-1)
    rec.table(d/'matches.csv',rows);del net
    print('RAFT5',scene,sum(r['kept'] for r in rows),flush=True)
    fields,links,base0,offset=reduce32(w,pairs,'zero')
    x=T(w['z'])*torch.exp(.001*diffuse32(w,fields,links,offset,cross=True))
    modes,summary=bounds32(w,pairs,fields,x)
    w.update(center=arr(x),delta=arr(fields['delta']),keep=arr(fields['keep']),low=arr(modes['joint'][0]),
       high=arr(modes['joint'][1]),ids=np.arange(N,dtype=np.int64))
    assert all(np.isfinite(a).all() for a in w.values()) and w['center'].min()>.01 and w['keep'].any()
    save(d/'front.npz',**w)
    rec.seal(d,req,[d/k0 for k0 in ('front.npz','matches.csv','request.json','priors/verified.json')],
          summary=summary,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('FRONT5',scene,summary,round(time.monotonic()-t,2),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scene',choices=data.SCENES,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--tag',default='front1')
    a=p.parse_args();M.configure();execute(a.scene,a.pin,a.tag)
