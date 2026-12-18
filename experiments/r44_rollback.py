"""Whole-task rollback on the exact current CUDA rendering. No score data.
Collect only failed rays, retaining ordered, suppressed and low-pass participants.
The footprint query is an attribution device. Acceptance always uses a fresh
full render against the original frozen parent, not a linearized estimate.
"""
from types import SimpleNamespace
import numpy as np
import torch
from . import r44_guard as G,r44_signedgpu as J
from .r44_signedgpu import R,L,P,rec,sh
O=J.O

@torch.no_grad()
def sparse(drv,prior,children,v,owner,mask,count):
    assert mask.any() and mask.shape==(v.height,v.width)
    assert owner.ndim==1 and len(owner)==len(prior.obj['xyz'])+len(children['xyz'])
    g=J.combined(prior,v,children)
    cam=R.calibration(v.k,v.e,v.height,v.width)
    _,_,ranges,indices,geom=O.forward(cam,g)
    who=J.I(owner);alltasks=who.new_zeros((count,)).bool()
    pix=J.I(np.flatnonzero(mask))
    assert len(pix)==mask.sum()
    unknown=events=0
    for chunk in pix.split(65536):
        n=len(chunk);buf=g[0].new_empty(n,9);size=who.new_empty(n)
        args=(chunk,ranges,indices,geom['plane'],geom['center'],geom['rgba'],g[3],g[4])
        stub=buf.new_zeros(1)
        drv('collect',n,*args,size,size,stub,stub,stub,buf,size,v.width,n,0)
        m=int(size.long().sum());assert 0<=m<2**30 and int(size.min())>=0
        if not m:unknown+=n;continue
        ptr=torch.nn.functional.pad(size.cumsum(0,dtype=torch.int32),(1,0))
        ids=who.new_empty(m);a,z,d=(buf.new_empty(m) for _ in range(3))
        drv('collect',n,*args,ptr,ids,a,z,d,buf,size,v.width,n,1)
        assert torch.equal(ptr.diff(),size)
        assert int(ids.min())>=0 and int(ids.max())<len(who)
        assert torch.isfinite(buf).all() and bool((a>0).all())
        yes=(who[ids.long()]>=0)
        sums=torch.nn.functional.pad(yes.cumsum(0,dtype=torch.int32),(1,0))
        missing=sums[ptr.long()].diff()==0
        unknown+=int(missing.sum())
        out=J.conflicts(drv,dict(ptr=ptr,ids=ids),who,torch.ones_like(missing),count)
        # If a non-empty slice contains a footprint, it must be credited.
        assert bool(out.any())==bool(yes.any())
        if bool(yes.any()):assert bool(out[who[ids[yes].long()].long()].all())
        alltasks|=out;events+=m
    return sh.numpy(alltasks),unknown,events

def working(state):
    return SimpleNamespace(s=state,obj=R.gpu(state))
def steps(base,views):
    if views is not None:return views
    return R.cameras(base)

def brief(v,r,strict,bad):
    z=r['stable'];b=r['whole']
    return dict(view=v.key,role=v.role,strict=bool(strict),bad=int(bad.sum()),passed=r['passed'],
        mask_sha=R.digest(np.packbits(bad)),stable=z['pixels'],ids=z['identity_changes'],
        z=z['z_changes'],hits=z['hit_flips'],alpha=z['maxima']['alpha'],rgb=z['maxima']['rgb'],
        gained=b['gained'],lost=b['lost'],swapped=b['swaps'],all_z=b['z_changes'],
        all_alpha=b['maxima']['alpha'],all_rgb=b['maxima']['rgb'])

@torch.no_grad()
def verify(base,trial,stable,hidden,views=None):
    out=[]
    for v in steps(base,views):
        strict=hidden and v.role=='source'
        a=R.cpu(R.render(base.obj,v));b=R.cpu(R.render(trial.obj,v))
        bad,r=G.mask(a,b,base.s,trial.s,stable,strict)
        row=brief(v,r,strict,bad)
        row.update(view_sha=L.digest(b),old_sha=L.digest(a))
        out.append(row)
    assert out and len(out)==len({r['view'] for r in out})
    return out

@torch.no_grad()
def protect(drv,base,prior,e,stable,views=None,limit=8,exclude=()):
    assert 1<=limit<=16 and e.source==prior.s.fingerprint
    assert stable.shape==base.s.ids['uid'].shape and stable.any()
    hidden=e.kind==L.HIDDEN
    drop=set(map(int,exclude))
    if e.kind==L.REPLACE:
        # Lock immutable original stable centres even if all footprints are out of view.
        frozen=base.s.ids['uid'][stable]
        hits=np.isin(prior.s.ids['uid'][e.rows],frozen)
        drop.update(map(int,e.tasks[hits]))
    initial=sorted(drop);history=[];changes=[]
    for j in range(limit):
        tasks,who,child=G.active(prior.s,e,drop)
        if not len(tasks):break
        candidate,book=L.apply(prior.s,e,drop)
        trial=working(candidate)
        Y=sh.tensors({k:v[child] for k,v in e.content.items()})
        marked=np.zeros(len(tasks),bool);miss=0;rows=[]
        for v in steps(base,views):
            strict=hidden and v.role=='source'
            a=R.cpu(R.render(base.obj,v));b=R.cpu(R.render(trial.obj,v))
            bad,r=G.mask(a,b,base.s,trial.s,stable,strict)
            row=brief(v,r,strict,bad)
            row.update(iteration=j,actions=0,unattributed=0,events=0)
            if bad.any():
                affected,u,cnt=sparse(drv,prior,Y,v,who,bad,len(tasks))
                marked|=affected;miss+=u
                row.update(actions=int(affected.sum()),unattributed=u,events=cnt)
            rows.append(row)
        assert rows
        remove,reason=G.decide(marked,len(tasks),miss,j,limit)
        if reason=='pass':assert all(z['passed'] for z in rows)
        else:assert sum(z['bad'] for z in rows)>0
        removed=tasks[remove]
        changes.append(dict(iteration=j,proposed=len(tasks),removed=len(removed),
            reason=reason,implicated=int(marked.sum()),unattributed=miss,bad=sum(z['bad'] for z in rows),
            failures=sum(int(not z['passed']) for z in rows),rejected=removed.tolist()))
        history+=rows
        drop.update(map(int,removed))
        del Y,trial,candidate
        if reason!='remove':break
    result,stats=L.apply(prior.s,e,drop)
    final=verify(base,working(result),stable,hidden,views)
    # No usable edit can escape a failed case. The prior must itself still pass.
    if not all(r['passed'] for r in final):
        changes.append(dict(iteration=len(changes),reason='verification',rejected=sorted(set(map(int,e.tasks))-drop)))
        drop=set(map(int,e.tasks))
        result,stats=L.apply(prior.s,e,drop)
        final=verify(base,working(result),stable,hidden,views)
        assert result is prior.s and all(r['passed'] for r in final)
    assert stats['accepted']==int((~np.isin(e.tasks,sorted(drop))).sum())
    return result,dict(initial=initial,dropped=sorted(drop),history=history,rounds=changes,stats=stats,
        final=final,complete=bool(hidden),field=result.fingerprint,original=base.s.fingerprint,prior=prior.s.fingerprint)
