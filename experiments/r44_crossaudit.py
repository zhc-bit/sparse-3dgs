"""Post-lock only: cross-check D1 and D2a on exactly the same 60444 proposals.
Nothing in this module writes any proposal or feeds a choice function except to test fit reproduction.
"""
import argparse,time,gc
import numpy as np
import torch
from . import r44_sidewrite as S,r44_nativeread as N
from .r44_sidewrite import P,W,R,rec,L
from .r44_pairgate import side,sh,rk,B

def directory(n,tag):
    return R.location(n,tag,'44D-crossover')

def regenerate(n,idx,z,h,arm,stage):
    fit=P.receipt(n,'pair1',arm,'fit')
    q=P.receipt(n,'pair1',arm,stage)
    assert np.array_equal(idx,fit['idx'])
    j=np.searchsorted(idx,q['idx'])
    assert np.array_equal(idx[j],q['idx'])
    k,e,frames,proof,_=P.actual(n,stage,arm)
    r=rec.verify(P.where(n,'pair1',arm,stage))
    assert r['request']['observations']==proof
    results=[]
    for i in range(0,len(idx),2048):
        ix=B.move(idx[i:i+2048])
        if arm=='D1':a=side.ideal(z[0][ix],k,e,frames)
        else:a=side.photo(z[0][ix],z[1][ix],k,e,frames)
        results.append({k:sh.numpy(v) for k,v in a.items()})
    a={k:np.concatenate([v[k] for v in results]) for k in results[0]}
    errors={}
    for name,x in a.items():
        assert np.isfinite(x).all()
        if not len(j):continue
        if x.dtype==bool:assert np.array_equal(x[j],q[name]),(arm,stage,name,int((x[j]!=q[name]).sum()))
        else:errors[name]=float(abs(x[j]-q[name]).max())
    if stage=='fit':accept=side.choose(idx,h,a,W.f.CAP)
    else:accept=a['yes']&fit['accept']
    assert np.array_equal(idx[accept],q['kept'])
    return dict(**a,selected=accept),dict(arm=arm,stage=stage,replayed=len(j),selected=int(accept.sum()),max_abs=errors)
def counts(n,tmp):
    rows=[];d,c,p,v=({k[2:]:x for k,x in tmp.items() if k.startswith(t+'_')} for t in ('d','c','p','v'))
    both=d['yes']&c['yes']
    groups=dict(all=np.ones_like(both),idealFit=d['selected'],idealCheck=c['selected'],photoFit=p['selected'],
        photoCheck=v['selected'],both=both,dualFit=d['dual'],dualBoth=d['dual']&c['dual'],singleBoth=both&~d['dual']&~c['dual'])
    groups.update({f'fit{x}check{y}':(d['a']==x)&(c['a']==y) for x in range(3) for y in range(3)})
    flags={}
    for label,a in zip(('d','c','p','v'),(d,c,p,v)):
        flags.update({label+'_'+k:x for k,x in a.items() if x.dtype==bool})
    flags.update(both=both,dualBoth=d['dual']&c['dual'],bothPhoto=p['yes']&v['yes'],
        fitOnly=d['yes']&~c['yes'],checkOnly=c['yes']&~d['yes'],conflict=d['conflict']|c['conflict'],
        occluded=d['occluded']|c['occluded'],same=(d['left']&c['left'])|(d['right']&c['right']),
        opposed=(d['left']&c['right'])|(d['right']&c['left']),intersect=c['selected']&v['selected'])
    for name,mask in groups.items():
        rows.append(dict(scan=n,group=name,rows=int(mask.sum()),N=int((tmp['kind'][mask]==0).sum()),
            tasks=len(np.unique(tmp['task'][mask])),parents=len(np.unique(tmp['id'][mask])),
            **{k:int((a&mask).sum()) for k,a in flags.items()}))
    assert sum(v['rows'] for v in rows if v['group'].startswith('fit'))==len(both)
    return rows

@torch.no_grad()
def audit(n,tag,book,pins):
    t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    d=directory(n,tag)
    o,h,z=W.source(n,'tasks1',book)
    idx=np.flatnonzero((h['task']>=0)&h['legal']&(h['kind']!=2)&h['visible'].any(0)).astype('i8')
    from . import r44_d1ref
    req=dict(scan=n,tag=tag,field=o['hash'],pins=pins,locks=N.PINS,score_only=True,**W.protocol(__file__,P.__file__,side.__file__,S.__file__,r44_d1ref.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    raw=dict(idx=idx,id=h['id'][idx],task=h['task'][idx],kind=h['kind'][idx])
    logs=[]
    for name,arm,stage in [('p','D2a','fit'),('v','D2a','check'),('d','D1','fit'),('c','D1','check')]:
        y,check=regenerate(n,idx,z,h,arm,stage)
        logs.append(check);raw.update({name+'_'+k:v for k,v in y.items()})
    rows=counts(n,raw)
    rk.pack(d/'cohort.npz',**raw)
    assert L.digest(raw)==L.digest(rk.arr(d/'cohort.npz'))
    rec.table(d/'counts.csv',rows)
    rec.seal(d,req,[d/'counts.csv',d/'cohort.npz'],logs=logs,seconds=time.monotonic()-t,
            peak=torch.cuda.max_memory_allocated(),digest=L.digest(raw))
    rec.verify(d,req)
    for q in rows[:6]:
        print('CROSS44D',n,*(q[k] for k in 'group rows both dualBoth conflict same opposed p_signal p_match p_yes v_yes bothPhoto intersect'.split()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='cross1')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True);a=p.parse_args()
    R.setup();r=N.all_locks(N.PINS)['confirmed1']['pin']
    book,pins=S.registered('pair1',r['D2a'],r['D1'])
    assert r==pins
    for n in a.scan:
        audit(n,a.tag,book,pins);gc.collect();torch.cuda.empty_cache()
