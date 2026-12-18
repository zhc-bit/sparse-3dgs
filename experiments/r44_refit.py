"""R44A two-stage new-rows-only fit; gradients never reach pre-existing K rows.
Feed only views belonging to the original input, never held-out scoring cameras.
"""
import math
from types import SimpleNamespace
import numpy as np
import torch
from . import r44_target as T, r44_real as R
from .r44_real import sh,eq,L,P,blend

def examples(scene):
    # The two real resolutions used by the matched K. The sensor border is not supervision.
    k,e,im,_=eq.gettrip(scene.n,'K')
    m=[x for x in scene.actual if x.key.startswith('matched-')]
    assert len(m)==len(scene.work)==3 and [v.source for v in m]==list(P.VIEW)
    assert np.allclose(k,np.stack([v.k for v in m]),rtol=0.,atol=1e-7)
    assert np.allclose(e,np.stack([v.e for v in m]),rtol=0.,atol=1e-7)
    return [*zip(scene.work,scene.rgb),*zip(m,im)]

def raster(r,c,a):
    y,_,m=r.cam(means3D=r.x,means2D=torch.zeros_like(r.x),scales=r.scale,rotations=r.q,
         colors_precomp=c.contiguous(),opacities=a[:,None].contiguous())
    return y.permute(1,2,0),m[1]

@torch.no_grad()
def tape(obj,idx,v,photo):
    assert (v.source in P.VIEW and v.role=='source' and photo.dtype==np.uint8
        and photo.shape==(v.height,v.width,3))
    cam,(x,q,scale,c,a)=R.forward(obj,v)
    target=torch.as_tensor(np.ascontiguousarray(photo),device=x.device).float()/255.
    freq=blend.blend(cam,x,obj['reference'])
    az=blend.material(obj['axis'].T.contiguous(),freq)
    assert torch.equal(az,a.flatten())
    d=torch.nn.functional.normalize(cam.raster_settings.campos[None]-x,dim=1)
    slope=sh.raw(dict(obj,color=torch.zeros_like(obj['color'])),d)
    assert torch.equal((obj['color']+slope).clamp(0,1),c)
    return SimpleNamespace(key=v.key,cam=cam,v=v,x=x,q=q,scale=scale,base=c,op=az,target=target,
             shift=slope[idx].contiguous(),mix=freq[idx].contiguous(),idx=idx)

def adjusted(r,phase,x):
    if phase=='axis':
        value=blend.material(x.T.contiguous(),r.mix)
        return r.base,r.op.index_copy(0,r.idx,value)
    assert phase=='color'
    return r.base.index_copy(0,r.idx,(x+r.shift).clamp(0.,1.)),r.op

def loss(r,phase,x):
    c,a=adjusted(r,phase,x)
    y,_=raster(r,c,a)
    return (y-r.target).square().mean()

@torch.no_grad()
def checks(r,obj):
    # An independent serialized-field rendering must match the training path.
    im,op=raster(r,r.base,r.op)
    other=sh.rays(obj,r.v.k,r.v.e,r.v.height,r.v.width)
    assert torch.equal(im,other['rgb']) and torch.equal(op,other['alpha']),r.key
    return dict(view=r.key,rgb=R.digest(im),alpha=R.digest(op),mse=float((im-r.target).square().mean()))

@torch.enable_grad()
def weights(r):
    # Analytic color Jacobian, independent of channel clipping. Only visibility.
    c=r.base.detach().requires_grad_(True)
    y,a=raster(r,c,r.op)
    u,=torch.autograd.grad(y[...,0].sum(),c)
    w=u[:,0];assert torch.isfinite(w).all() and w.min()>=-1.e-6
    delta=abs(float(w.double().sum()-a.detach().double().sum()))
    assert delta<=max(1.,float(a.detach().double().sum()))*1.e-4
    return sh.numpy(w[r.idx])

def indices(s,ids,device='cuda'):
    z=T.lookup(s,ids)
    return torch.as_tensor(z,dtype=torch.long,device=device)

@torch.no_grad()
def evidence(s,ids,samples):
    # Recheck in the field that actually survives. Never count invisible clones.
    obj=R.gpu(s);idx=indices(s,ids)
    rows=[]
    for v,photo in samples:
        r=tape(obj,idx,v,photo)
        rows.append(weights(r));del r
    w=np.stack(rows)
    assert w.shape==(len(samples),len(ids))
    return w

@torch.enable_grad()
def fit(prior,edit,samples):
    assert edit.kind in (L.REPLACE,L.GROW) and edit.source==prior.s.fingerprint
    assert len(set(v.key for v,_ in samples))==len(samples)
    assert set(v.source for v,_ in samples)==set(P.VIEW)
    t=R.now();s,stats=L.apply(prior.s,edit)
    ids=T.adjustable(prior.s,edit,s)
    obj=R.gpu(s)
    assert all(not x.requires_grad for x in obj.values())
    idx=torch.as_tensor(ids,dtype=torch.long,device='cuda')
    views=[tape(obj,idx,v,photo) for v,photo in samples]
    before=[checks(r,obj) for r in views]
    prep=R.now()-t
    trace=[];times={};choice={};current=edit
    for phase in (T.AXIS,T.COLOR):
        name=phase.name;start=R.now();x=obj[name][idx].detach()
        def term(j,key,y):return loss(views[j],key,y)
        for r in views:
            c,a=adjusted(r,name,x)
            assert torch.equal(c,r.base) and torch.equal(a,r.op)
        solution,hist,sel=T.optimize(phase,x,term,[r.key for r in views])
        trace+=hist;choice[name]=sel
        assert history_ok(hist,sel)
        if phase is T.COLOR:
            assert math.isclose(hist[0]['mse'],trace[choice['axis']]['mse'],abs_tol=2e-11,rel_tol=1.e-6)
        obj[name]=obj[name].index_copy(0,idx,solution)
        for r in views:
            r.base,r.op=adjusted(r,name,solution)
        current=T.replace_values(current,phase,solution)
        times[name]=R.now()-start
    assert not any(v.requires_grad for v in obj.values())
    updated,now_stats=L.apply(prior.s,current)
    assert stats==now_stats
    assert np.array_equal(T.adjustable(prior.s,current,updated),ids)
    reference=R.gpu(updated)
    assert all(torch.equal(x,reference[k]) for k,x in obj.items())
    w=np.stack([weights(r) for r in views])
    after=[checks(r,reference) for r in views]
    assert math.isclose(np.mean([j['mse'] for j in after]),trace[25+choice['color']]['mse'],
                        rel_tol=1.e-6,abs_tol=2.e-11)
    assert np.mean([j['mse'] for j in after])<=np.mean([j['mse'] for j in before])+1.e-10
    for k in L.FIELDS:
        if k not in ('axis','color'):assert np.array_equal(current.content[k],edit.content[k])
    total=R.now()-t
    return current,trace,w,dict(prepare=prep,times=times,choice=choice,before=before,after=after,
        seconds=total,attempted=stats,initial=s.fingerprint,final=updated.fingerprint,
        overlap=int((w.max(0)>0).sum()),children=len(ids))

def history_ok(h,i):
    return len(h)==25 and i==min(range(25),key=lambda j:h[j]['objective']) and h[i]['mse']<=h[0]['mse']+1.e-15
