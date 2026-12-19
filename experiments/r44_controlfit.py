"""Separate an unperturbed plateau from a known, controllable residual.
This adds a test only. It neither changes the original regression test nor
replaces its strict-improvement outcome."""
import argparse,re
import numpy as np
import torch
from . import r44_refit as F, r44_testreal as synthetic
from .r44_real import L,rec
from .r44_refit import R,T
def one(d,l,kind,perturb):
    x,rows=synthetic.invent(l)
    samples=list(zip(x.work,x.rgb))
    assert len(rows)>4
    before=x.s.fingerprint
    if kind=='replace':e=L.split(x.s,rows,rows,'Area')
    else:
        g=L.split(x.s,rows,rows,'Area')
        add={k:y[1::2].copy() for k,y in g.content.items()}
        add['color']=(add['color']*.7).astype('f4')
        add['axis']*=.5
        e=L.append(x.s,add,rows,rows)
    if perturb:
        c={k:v.copy() for k,v in e.content.items()}
        c['color']-=np.array([.11,.13,.09],dtype='f4')
        e=L.updated(e,c)
    q,trace,w,h=F.fit(x,e,samples)
    initial=trace[0]['mse'];selected=trace[25+h['choice']['color']]['mse']
    strict=selected<initial
    assert selected<=initial
    for j,stage in enumerate(('axis','color')):
        sub=trace[25*j:25*j+25]; chosen=h['choice'][stage]
        assert chosen==int(np.argmin([a['objective'] for a in sub]))
        assert all(a['phase']==stage for a in sub)
        print('FITSTAGE44',int(perturb),kind,l,stage,chosen,sub[0]['grad_max'],
              sub[0]['mse']-min(a['mse'] for a in sub),sub[0]['objective']-sub[chosen]['objective'],flush=True)
    if perturb:assert strict and h['choice']['color']!=0
    if not strict:
        assert h['choice']==dict(axis=0,color=0)
        assert h['initial']==h['final']
        assert all(a['grad_max']>0 for a in [trace[0],trace[25]])
        assert all(a['moved']>0 for a in [trace[1],trace[26]])
    assert h['overlap']>0 and len(trace)==50
    rec.table(d/'history.csv',trace)
    f=d/'actions.npz'
    sha=L.save_edit(f,q)
    copy=L.read_edit(f,sha)
    m,stats=L.apply(x.s,copy);assert m.fingerprint==h['final']
    test=F.evidence(m,np.arange(len(w.T),dtype='i8')+x.s.next_id,samples)
    # Visibility uses atomic reductions. Only classify strict support, report drift.
    assert np.array_equal(test.max(0)>0,w.max(0)>0)
    assert np.max(np.abs(test-w))<.0001
    no,_=L.apply(x.s,copy,exclude=rows)
    assert no is x.s and no.fingerprint==before
    base=R.gpu(no);assert all(torch.equal(x.obj[k],v) for k,v in base.items())
    p=trace[0]['mse'];r=trace[25+h['choice']['color']]['mse']
    print('FITTED44',int(perturb),kind,l,int(strict),stats['net'],h['overlap'],h['choice']['axis'],h['choice']['color'],p,r,flush=True)
    return dict(perturb=perturb,strict=strict,degree=l,kind=kind,trace=len(trace),weights=R.digest(w),actions=sha,
                max_replay_drift=float(np.max(np.abs(test-w))),**h)
def run(o):
    R.setup();R.renderer.check_id()
    d=rec.base(44)/'reports'/'synthetic-fit-audit'/o
    req=dict(tag=o,**R.meta(__file__,F.__file__,T.__file__,synthetic.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSED44FIT',o);return
    rec.put(d/'request.json',req)
    results=[one(d/f'{int(test)}-{k}-{l}',l,k,test)
             for test in (False,True) for l in range(4) for k in ('replace','append')]
    print('STRICT44',sum(r['strict'] for r in results[:8]),sum(r['strict'] for r in results[8:]),flush=True)
    rec.seal(d,req,sorted(f for f in d.rglob('*') if f.is_file()),cases=results)
    rec.verify(d,req)
    print('CERT44CONTROL',o,len(results),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    args=p.parse_args();assert re.fullmatch('[a-zA-Z0-9_-]+',args.tag);run(args.tag)
