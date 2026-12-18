"""R44A projected source optimization on disjoint sets of new row IDs.

A forward callback computes a per-view scalar mean RGB error. Accumulate
one view at a time so a complete differentiable tape need not be retained.
The parent is never handed to the Adam optimizer.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from . import r44_layer as L
BUDGETS=(10160,25401,50803)
@dataclass(frozen=True)
class Phase:
    name:str
    dim:int
    step:float
    reg:float
    radius:float
    iterations:int=24
AXIS=Phase('axis',2,.025,.006,.20)
COLOR=Phase('color',3,.020,.003,.15)

def budgets(cap):
    assert cap in BUDGETS
    return cap//2,cap-cap//2

def lookup(state,uid):
    """Resolve original IDs after a preceding batch may have replaced rows."""
    ids=state.ids['uid'];uid=np.asarray(uid)
    assert uid.ndim==1 and uid.dtype.kind in 'iu' and len(np.unique(uid))==len(uid)
    order=np.argsort(ids);keys=ids[order];j=np.searchsorted(keys,uid)
    assert np.all(j<len(ids)) and np.array_equal(keys[j],uid)
    return order[j]

def adjustable(s,edit,out):
    assert edit.source==s.fingerprint and edit.kind in (L.REPLACE,L.GROW)
    n=len(edit.content['xyz'])
    assert len(out.ids['uid'])==len(s.ids['uid'])+len(edit.rows)
    uid=np.arange(n,dtype='i8')+s.next_id
    rows=lookup(out,uid)
    assert np.all(out.ids['layer'][rows]==edit.kind)
    for k in L.FIELDS:assert out.field[k][rows].tobytes()==edit.content[k].tobytes()
    return rows

def bounds(x,h):
    low=(x.double()-h.radius).to(x.dtype);high=(x.double()+h.radius).to(x.dtype)
    if h.name=='axis':
        low=low.clamp_min(0.);high=high.clamp_max(.86)
    # Round inward whenever float32 subtraction would exceed the declared box.
    low=torch.where(x.double()-low.double()>h.radius,torch.nextafter(low,x),low)
    high=torch.where(high.double()-x.double()>h.radius,torch.nextafter(high,x),high)
    assert (x.double()-low.double()).max()<=h.radius and (high.double()-x.double()).max()<=h.radius
    assert torch.all(low<=x) and torch.all(high>=x)
    return low,high

def optimize(h,start,loss,labels):
    assert h in (AXIS,COLOR) and not start.requires_grad and start.ndim==2
    assert start.shape[1]==h.dim and len(start)>0 and torch.isfinite(start).all()
    assert labels and len(set(labels))==len(labels)
    groups=tuple(dict.fromkeys(x.split('-')[0] for x in labels))
    x=start.detach().clone().requires_grad_(True);lo,hi=bounds(start,h)
    adam=torch.optim.Adam([x],lr=h.step,eps=1.e-8,foreach=False,fused=False)
    count=len(labels);history=[];selected=None;best=math.inf;source=x.detach().clone()
    for it in range(h.iterations+1):
        adam.zero_grad(set_to_none=True)
        values=[];lr=0.
        if it<h.iterations:
            lr=h.step*(.55+.45*math.cos(math.pi*it/(h.iterations-1)))
            adam.param_groups[0]['lr']=lr
        with torch.set_grad_enabled(it<h.iterations):
            for j in range(count):
                term=loss(j,h.name,x)
                assert term.ndim==0
                values.append(term.detach())
                if it<h.iterations: (term*(1.e5/count)).backward()
            penalty=(x-start).square().mean()*h.reg
            if it<h.iterations:(penalty*1.e5).backward()
        with torch.no_grad():
            v=torch.stack(values).double()
            assert torch.isfinite(v).all() and v.min()>=0
            mse=float(v.mean());p=float(penalty)
            obj=mse+p;assert math.isfinite(obj)
            if obj<best:
                selected=it;best=obj;source.copy_(x)
            moved=(x.double()-start.double()).abs()
            q=dict(phase=h.name,step=it,lr=lr,mse=mse,penalty=p,objective=obj,chosen_at=selected,
                  shift=float(moved.mean()),largest=float(moved.max()),
                  boundary=float(((x==lo)|(x==hi)).float().mean()),
                  moved=int((moved.amax(1)>0).sum()),grad_max=None,grad_rms=None)
            for k in groups:q['mse_'+k]=float(v[[i for i,l in enumerate(labels) if l.split('-')[0]==k]].mean())
            if it<h.iterations:
                assert x.grad is not None and torch.isfinite(x.grad).all()
                q['grad_max']=float(x.grad.abs().max())/1.e5
                q['grad_rms']=float(x.grad.double().square().mean().sqrt())/1.e5
                adam.step()
                x.clamp_(lo,hi)
            history.append(q)
    assert len(history)==25 and selected is not None and best<=history[0]['objective']
    assert torch.all(source>=lo) and torch.all(source<=hi)
    assert history[selected]['mse']<=history[0]['mse']+1.e-15
    return source,history,selected

def replace_values(edit,phase,x):
    content={**edit.content,phase.name:x.detach().cpu().contiguous().numpy().copy()}
    return L.updated(edit,content)
