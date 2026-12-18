"""R43C. Physical supports and conditional angular eigenmodes.

The two arms share their per-point SH1 model. Only the angular content of
the same number of additional, per-patch modes differs. V is the diagonal
visibility upper bound, not the Hessian of the composited image.
"""
from types import SimpleNamespace
import math
import numpy as np
import torch
from . import r43_linear as la,r43_points as sh,r43_fitter as fit

MIN_COS=math.cos(math.pi/12)
def array(t):return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1.e-15)
def dot(x,y):return np.einsum('...i,...i->...',x,y)

def groups(field,d,v,shape=(3,504,672)):
    # Work on the ordered, unculled source raster. Sort stable lexicographic
    # ids once. Subsequent reduction uses zero pads and no atomic GPU scatter.
    n,h,w=shape;m=n*h*w
    assert m==len(v) and n==3 and w%4==h%4==0
    p=array(field['xyz']).astype('f8');scale=array(field['scale']).max(-1)
    q=array(field['quat']).astype('f8')
    assert np.isfinite(q).all() and abs(np.linalg.norm(q,axis=-1)-1).max()<1.e-4
    r,x,y,z=unit(q).T
    N=unit(np.stack([2*(x*z+r*y),2*(y*z-r*x),1-2*(x*x+y*y)],1))
    i=np.arange(m);ray=array(d)[i,i//(w*h)].astype('f8')
    N[dot(N,ray)<0]*=-1
    sizes=array(v);seen=(sizes>=.001*sizes.sum(1,keepdims=True))&(sizes>1.e-8)
    bits=seen.astype('i4')@np.asarray([1,2,4],'i4')
    good=seen.sum(1)>=2
    tiles=i.reshape(n,h//4,4,w//4,4).transpose(0,1,3,2,4).reshape(-1,4,4)
    label=tiles.copy()
    def connected(a,b):
        gap=p[a]-p[b];cap=(1.5*(scale[a]+scale[b])).clip(.00125,.008)
        return (good[a]&good[b]&(bits[a]==bits[b])&(dot(N[a],N[b])>=MIN_COS)
            &(dot(gap,gap)<=cap**2)&(abs(dot(gap,unit(ray[a]+ray[b])))<=np.minimum(cap,.004)))
    edges=[]
    for ax in (1,2):
        a=[slice(None)]*3;b=a.copy();a[ax]=slice(None,-1);b[ax]=slice(1,None)
        a=tuple(a);b=tuple(b)
        edges.append((a,b,connected(tiles[a],tiles[b])))
    for _ in range(16):
        prev=label.copy()
        for a,b,ok in edges:
            for x1,x2 in ((a,b),(b,a)):
                label[x1]=np.where(ok,np.minimum(label[x1],prev[x2]),label[x1])
        if np.array_equal(prev,label):break
    for a,b,ok in edges:assert (label[a][ok]==label[b][ok]).all()
    region=np.empty(m,dtype='i8');region[tiles]=label
    count=np.bincount(region,minlength=m)
    assert count.max()<=16
    sel=np.flatnonzero(count[region]>=4)
    sel=sel[np.argsort(region[sel],kind='stable')]
    roots,start,nums=np.unique(region[sel],return_index=True,return_counts=True)
    u=np.repeat(np.arange(len(roots)),nums)
    avg=unit(np.add.reduceat(N[sel],start,axis=0)) if len(sel) else np.empty((0,3),'f8')
    valid=np.minimum.reduceat(dot(avg[u],N[sel]),start)>=MIN_COS if len(sel) else np.zeros(0,bool)
    avg=avg[valid];sel=sel[valid[u]];nums=nums[valid]
    group=np.repeat(np.arange(len(avg)),nums);norm=N[sel]
    axis=np.eye(3)[np.argmin(np.abs(avg),axis=1)][group]
    ex=unit(axis-norm*dot(axis,norm)[:,None])
    frame=np.stack([ex,np.cross(norm,ex),norm],axis=-1)
    assert (np.linalg.det(frame)>.99999).all()
    pad=np.full((len(nums),16),len(sel),dtype='i8')
    j=np.arange(16)[None,:]<nums[:,None];pad[j]=np.arange(len(sel))
    tensor=lambda a:torch.as_tensor(a,device=d.device)
    return SimpleNamespace(ids=tensor(sel),gid=tensor(group),pad=tensor(pad),frame=tensor(frame),
        sizes=tensor(nums),n=m,num=len(nums),total=len(sel),labels=tensor(bits.astype('u1')),
        count_pre=len(roots),n_good=int(good.sum()))
def sum_patch(x,seg):
    assert len(x)==seg.total
    return torch.cat([x,x.new_zeros((1,)+x.shape[1:])],0)[seg.pad].sum(1)
def grid(ref,l):
    # Reproduce the degree-l SH isometry between local and world frames by
    # evaluating on a fixed full-rank spherical design. No off-shell policies.
    t=torch.arange(16,device=ref.device,dtype=torch.float64)
    z=(t+.5)/8.-1.;r=(1.-z*z).sqrt();a=t*(math.pi*(3.-math.sqrt(5.)))
    Q=torch.stack([r*a.cos(),r*a.sin(),z],1)
    B=sh.band(Q,l);inv=torch.linalg.solve(B.T@B,B.T)
    assert (inv@B-torch.eye(B.shape[1],device=ref.device,dtype=B.dtype)).abs().max()<1.e-11
    return Q,inv
def local_to_world(frame,l,Q,inv):
    if l==1:return frame
    return inv@sh.band(Q@frame,l)
def scales(L):return (1,) if L==1 else tuple(range(2,L+1))
def scale(l):return math.sqrt(.035*l*(l+1)/2.)
def width(L):return sum(2*l+1 for l in scales(L))

def design_local(mapping,bar,L,seg,batch=16384):
    d,v=mapping;parts=[]
    for i in range(0,seg.total,batch):
        r=slice(i,i+batch);ids=seg.ids[r]
        basis=sh.design(d[ids],L).double();origin=la.center(basis,v[ids].double())
        origin[:,:3]=bar[ids].double()
        local=d[ids].double()@seg.frame[r]
        arr=[]
        for l in scales(L):
            B=sh.band(local,l)
            o=la.center(B,v[ids].double()) if l>1 else (origin[:,None,:3]@seg.frame[r]).squeeze(1)
            arr.append((B-o[:,None,:])/scale(l))
        parts.append(torch.cat(arr,2))
    if not parts:return d.new_zeros((0,3,width(L)),dtype=torch.float64)
    return torch.cat(parts)

def spectrum(mapping,primal,seg,L,chunk=1024):
    # Schur complement after accounting for the regularized pointwise SH1.
    R=design_local(mapping,primal['origin'],L,seg)
    v=primal['v'][seg.ids].double();H=primal['H'][seg.ids].double()
    VR=v[:,:,None]*R;S=VR-v[:,:,None]*(H@VR)
    rows=[]
    for a in range(0,seg.num,chunk):
        b=min(seg.num,a+chunk)
        j=seg.pad[a:b];ms=j<seg.total
        k=j.clamp_max(seg.total-1)
        t=R[k].flatten(1,2);y=(S[k]*ms[:,:,None,None]).flatten(1,2)
        rows.append(t.transpose(1,2)@y)
    if rows:
        G=torch.cat(rows)
        # A batched CPU symmetric solver avoids using general GPU
        # eigensolvers and records the chosen basis even for repeated eigenvalues.
        A=array((G+G.transpose(1,2))*.5)
        lam,U=np.linalg.eigh(A)
        assert np.isfinite(lam).all() and lam.min()>-1.e-3
        lam=torch.as_tensor(lam[:,::-1].copy(),device=R.device).clamp_min(0)
        U=torch.as_tensor(U[:,:,::-1].copy(),device=R.device)
    else:
        lam=R.new_zeros((0,width(L)));U=R.new_zeros((0,width(L),width(L)))
    ok=(lam>=1.)&(lam>=lam[:,:1]*1.e-4)
    return SimpleNamespace(R=R,L=L,lam=lam,U=U[:,:,:3].contiguous(),count=ok.sum(1))

def equal_rank(lo,hi):
    rank=torch.minimum(lo.count,hi.count).clamp_max(3)
    return torch.where(rank<2,0,rank)

def build_map(mapping,primal,seg,eig,rank,batch=16384):
    d,v=mapping;L=eig.L
    use=torch.arange(3,device=d.device)[None,:]<rank[:,None]
    U=eig.U*use[:,None,:]
    colloc={l:grid(d,l) for l in scales(L)}
    proj=[];origins=[];err=d.new_zeros((),dtype=torch.float64)
    for i in range(0,seg.total,batch):
        r=slice(i,i+batch);ids=seg.ids[r];frame=seg.frame[r]
        W=U[seg.gid[r]]
        bands=[];offset=0
        for l in scales(L):
            T=local_to_world(frame,l,*colloc[l])
            R=T@(W[:,offset:offset+2*l+1]/scale(l))
            offset+=2*l+1;bands.append(R)
        proj.append(torch.cat(bands,1).to(d))
    P=torch.cat(proj) if proj else d.new_zeros((0,width(L),3))
    start=0 if L==1 else 3
    for i in range(0,len(d),batch):
        r=slice(i,i+batch)
        B=sh.design(d[r],L);o=la.center(B.double(),v[r].double()).to(d)
        o[:,:3]=primal['origin'][r];origins.append(o)
    origin=torch.cat(origins)
    A=sh.design(d[seg.ids],L)[:,:,start:]-origin[seg.ids,None,start:]
    X=A@P
    if seg.total:
        err=(X.double()-eig.R@U[seg.gid]).abs().max()
        assert err<1.e-4,err
    u=v[seg.ids,:,None].double();H=primal['H'][seg.ids].double()
    Z=X.double()-H@(u*X.double())
    G=sum_patch(X.double().transpose(1,2)@(u*Z),seg)
    G=(G+G.transpose(1,2))*.5
    expected=eig.lam[:,:3]*use
    discrepancy=((G-torch.diag_embed(expected)).abs()/(1.+expected[:,0,None,None])).max() if seg.num else err
    assert discrepancy<1.e-4,discrepancy
    # Recompute the small system with the actual rounded deployment basis.
    inv=la.inverse3(G+torch.eye(3,device=d.device,dtype=torch.float64)[None]) if seg.num else G
    gain=sum_patch(Z.transpose(1,2)@(u*Z),seg)
    extra=(gain*inv).sum((1,2))
    assert torch.isfinite(extra).all() and (extra>=-.0001).all() and (extra<=rank+1.e-3).all()
    return SimpleNamespace(origin=origin,P=P,X=X,Z=Z.to(d),inv=inv.to(d),start=start,
             err=float(err),discrepancy=float(discrepancy),extra=extra,U=U,seg=seg,L=L,rank=rank)

def advance(primal,m,y,r):
    # Joint inverse of the point + patch majorizer, in source-response form.
    # For q = V*y - grad_data, point-only response is H q.
    # theta = [I + sum(X^T V Z)]^-1 sum(Z^T q)
    # response = H q + Z theta, Z=(I-HV)X.
    f,q=la.advance(primal,y,r)
    g=m.seg;ix=g.ids
    if not g.total:return f,(q,f.new_zeros((0,3,3)))
    theta=m.inv@sum_patch(m.Z.transpose(1,2)@q[ix],g)
    f[ix]+=m.Z@theta[g.gid]
    return f,(q,theta)

def recover(primal,m,c,handle):
    q,theta=handle;ids=m.seg.ids
    a=theta[m.seg.gid]
    b=q.clone();b[ids]-=primal['v'][ids,:,None]*(m.X@a)
    base=la.recover(primal,b)
    B=base.new_zeros((len(c),sh.width(m.L),3));B[:,:3]=base
    B[ids,m.start:]+=m.P@a
    return fit.basis(c,B,m.origin),base,theta
def prepare(field,S,L,shape=(3,504,672)):
    assert L in (2,3)
    mapping=fit.source_mapping(S)
    d,v=mapping;g=groups(field,d,v,shape)
    p=la.prepare(d,v,1,bar1=S[2])
    lo=spectrum(mapping,p,g,1)
    hi=spectrum(mapping,p,g,L)
    common=equal_rank(lo,hi)
    a=build_map(mapping,p,g,lo,common)
    b=build_map(mapping,p,g,hi,common)
    rr=torch.zeros(g.n,device=d.device,dtype=torch.uint8)
    rr[g.ids]=common[g.gid].to(rr)
    data=dict(ids=array(g.ids).astype('i4'),num=array(g.sizes).astype('i2'),obs=array(g.labels),
        low=array(lo.lam),high=array(hi.lam),rlo=array(lo.count).astype('u1'),rhi=array(hi.count).astype('u1'),
        patch=array(common).astype('u1'),rank=array(rr),
        low_subspace=array(a.U),high_subspace=array(b.U),low_eff=array(a.extra),high_eff=array(b.extra))
    assert int(rr.count_nonzero())==int(g.sizes[common>0].sum())
    return p,a,b,data

def stats(p,m,h):
    g=m.seg;r=m.rank
    diag=la.effective(p,h);extra=float(m.extra.sum())
    diag.update(point_eff=diag['local_eff'],local_eff=diag['local_eff']+extra,shared_eff=extra,
        degree=m.L,params=int(12*g.n+3*r.sum().item()),shared_params=int(3*r.sum().item()),
        patch_pre=g.count_pre,patch_count=g.num,point_count=g.total,multi_src=g.n_good,
        accepted=int(g.sizes[r>0].sum()),patch2=int((r==2).sum()),patch3=int((r==3).sum()),
        frame_error=m.err,rotation_relative=m.discrepancy)
    return diag

@torch.no_grad()
def run(S,c0,op,p,m,steps,prep=0.,notify=None,checkpoints=()):
    assert isinstance(steps,int) and steps>0
    views,h,bar,adj=S;reg=.035;lam=.035
    denom=(h+reg)[:,None]
    c=c0.clone();y=c.clone()
    f=c0.new_zeros((len(c),3,3));ex=f
    diag=stats(p,m,h);hist=[];sources=[]
    handle=(f,f.new_zeros((m.seg.num,3,3)))
    timer=fit.now(c0);seconds=0.;probes=0.
    for t in range(steps+1):
        if t:
            j=t-1;dc=reg*(y-c0)
            res=torch.zeros_like(ex)
            for i,v in enumerate(views):
                x=y+ex[:,i%3]
                dx=op(v,x,True)*v['weight']
                dc+=dx;res[:,i%3]+=dx
            c1=(y-dc/denom).clamp(0,1)
            nxt,handle=advance(p,m,ex,res)
            mu=j/(j+3.)
            ex=nxt+mu*(nxt-f);f=nxt
            y=c1+mu*(c1-c);c=c1
        if t not in fit.PROBES and t!=steps and t not in checkpoints:
            if notify is not None and t%48==0:notify(t)
            continue
        seconds+=fit.now(c0)-timer
        start=fit.now(c0)
        snap,b,shared=recover(p,m,c,handle)
        row,rows=fit.metrics(views,op,snap,c0,lam,reg,t)
        # Score the actual regularizer, not the norm of a repeated materialized SH.
        den=3.*views[0]['weight']*views[0]['y'].numel()*2
        reg_loss=(reg*(c-c0).square().sum()+lam*b.square().sum()+shared.square().sum())/den
        row.update(reg=float(reg_loss),obj=float(reg_loss)+row['mse'])
        err=0.
        for i,v in enumerate(views[:3]):
            err=max(err,float((sh.raw(snap,v['d'])-c-f[:,i]).abs().max()))
        assert err<=1.e-5,('deployment error',t,err)
        probes+=fit.now(c0)-start
        row.update(fit=seconds+prep,prep=prep,iterate=seconds,probe=probes,selected=t,
            selected_obj=row['obj'],recovery_error=err,step=t,shared_norm=float(shared.norm()))
        for val in row.values():assert math.isfinite(val)
        hist.append(row);sources+=rows
        timer=fit.now(c0)
    diag.update(iters_s=seconds,probes_s=probes,prep=prep)
    return snap,hist,sources,diag,shared
