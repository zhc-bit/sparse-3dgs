"""Synthetic true-rasterizer test, using exactly the same optimization and serialization."""
import argparse,re
import numpy as np
import torch
from . import r44_refit as F, r44_testreal as synthetic
from .r44_real import L,rec
from .r44_refit import R,T
def one(d,l,kind):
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
    q,trace,w,h=F.fit(x,e,samples)
    assert trace[0]['mse']>trace[25+h['choice']['color']]['mse']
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
    print('FITTED44',kind,l,stats['net'],h['overlap'],h['choice']['axis'],h['choice']['color'],p,r,flush=True)
    return dict(degree=l,kind=kind,trace=len(trace),weights=R.digest(w),actions=sha,
                max_replay_drift=float(np.max(np.abs(test-w))),**h)
def run(o):
    R.setup();R.renderer.check_id()
    d=rec.base(44)/'reports'/'synthetic-fit'/o
    req=dict(tag=o,**R.meta(__file__,F.__file__,T.__file__,synthetic.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSED44FIT',o);return
    rec.put(d/'request.json',req)
    results=[one(d/f'{k}-{l}',l,k) for l in range(4) for k in ('replace','append')]
    rec.seal(d,req,sorted(f for f in d.rglob('*') if f.is_file()),cases=results)
    rec.verify(d,req)
    print('CERT44FIT',o,len(results),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    args=p.parse_args();assert re.fullmatch('[a-zA-Z0-9_-]+',args.tag);run(args.tag)
