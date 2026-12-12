"""Evaluation only: does a visible one-sided test predict actual hidden extent?
Matched random expectation conditions on scan, camera, direction and exact pixel step.
"""
from pathlib import Path
import numpy as np
import argparse
from . import real_anchor_surface as io
from .r7_score import folder,NS,rays,measures,table
from .r8_recheck import tri,cast

def matched(group,keep,p):
    if not keep.any():return None,None
    v=np.bincount(group);t=np.bincount(group,weights=p)
    matched=float(np.mean(t[group[keep]]/v[group[keep]]))
    return float(p[keep].mean()),matched
def profile():
    root=folder('R10');d=root/'10B'
    lock=root/'6F10B/frozen.json';bank=io.read(lock)
    out=d/'replay';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    rows=[];select=[];sources={};hist=[]
    for n in NS:
        k=f'scan{n}';sd=d/k
        b=bank[k];q=io.read(sd/'sealed.json');ec=io.read(sd/'eval/complete.json')
        assert ec['bank']==io.sha(lock) and q['bank']==b
        r,gt,_,_,_=rays(n)
        with np.load(io.verified(sd/'eval/all.npz',ec['arrays'])) as h:
            np.testing.assert_array_equal(h['gt'],gt)
            pred={key:h[key] for key in ('direct','flat','plane','chosen')}
        with np.load(io.verified(sd/'tests.npz',q['tests'])) as h:
            extent=h['extent'];choice=h['use_plane'];length=h['length'];view=h['view'];dir=h['direction']
            reliability=h['error']
        baseline=b['direct']['faces'];missing=~np.isfinite(pred['direct'])
        cache={};sources[n]=dict(trials=q['tests'],arrays=ec['arrays'],maps=q['indices'])
        for j,arm in enumerate(['flat','plane','chosen']):
            m,s=tri(b[arm])
            z,f=cast(s,r)
            assert np.allclose(pred[arm],z,atol=1.e-3,rtol=0,equal_nan=True)
            active=missing&(f>=baseline)
            assert not np.any(missing&np.isfinite(z)&~active)
            with np.load(io.verified(sd/(arm+'-index.npz'),q['indices'][arm])) as h:
                take=h[arm];assert int(take.sum())==len(m.triangles)-baseline
                seed=h['seed'][take];band=h['level'][take]
            idx=np.full(len(r),-1,int);step=np.zeros(len(r),int)
            idx[active]=seed[f[active]-baseline];step[active]=band[f[active]-baseline]
            e=measures(gt,z)
            cache[arm]=(idx,step,e)
            ids=idx[active];h=step[active];err=e[active]
            group=(view[ids]*4+dir[ids])*16+h
            if arm=='chosen':assert np.all(h<=length[ids])
            for name,ok in [('all',np.ones(len(ids),bool)),('admit',h<=(extent[ids,j] if j<2 else length[ids])),
                            ('anymodel',h<=length[ids])]:
                val=dict(scan=n,arm=arm,policy=name,count=len(ids),used=int(ok.sum()),seeds=len(np.unique(ids[ok])))
                for cap in (5,20,50):
                    yes=err<=cap
                    a,b0=matched(group,ok,yes)
                    val.update({f'good{cap}':int((yes&ok).sum()),f'expected{cap}':float(b0*ok.sum()) if b0 is not None else 0.,
                        f'actual{cap}':a,f'random{cap}':b0})
                rows.append(val)
            for a in range(1,13):
                stepok=h==a
                adm=h<=(extent[ids,j] if j<2 else length[ids])
                hist.append(dict(scan=n,arm=arm,step=a,total=int(stepok.sum()),good=int((stepok&(err<=20)).sum()),
                    admitted=int((stepok&adm).sum()),admitted20=int((stepok&adm&(err<=20)).sum())))
            del m,s
        i,h,ea=cache['flat'];l,qh,eb=cache['plane']
        same=(i>=0)&(i==l)
        for part,keep in [('same',same),('same_step',same&(h==qh)),('different_depth',same&(np.abs(
               np.nan_to_num(pred['flat'])-np.nan_to_num(pred['plane']))>1.)),
               ('favored',same&(np.maximum(h,qh)<=length[i])),('hard20',same&((ea<=20)!=(eb<=20)))]:
            a=ea[keep];b0=eb[keep];c=choice[i[keep]]
            for model,x in [('flat',a),('plane',b0),('cv',np.where(c,b0,a)),('lower',np.minimum(a,b0))]:
                select.append(dict(scan=n,part=part,method=model,n=len(a),seeds=len(np.unique(i[keep])),
                    choose_plane=int(c.sum()),sum5=int((x<=5).sum()),sum20=int((x<=20).sum()),
                    sumL20=float(np.minimum(x,20).sum()),sumL200=float(np.minimum(x,200).sum())))
        print('scene',n,int(same.sum()),int((same&(h==qh)).sum()),flush=True)
    table(out/'coverage.csv',rows);table(out/'select.csv',select);table(out/'length.csv',hist)
    for arm in ['flat','plane','chosen']:
        for rule in ['all','admit','anymodel']:
            g=[x for x in rows if x['arm']==arm and x['policy']==rule]
            print('CV',arm,rule,*[round(sum(x[k] for x in g),2) for k in ('used','good5','expected5','good20','expected20')])
    for part in ['same','same_step','different_depth','favored','hard20']:
        vals=[]
        for method in ['flat','plane','cv','lower']:
            g=[x for x in select if x['part']==part and x['method']==method]
            cnt=sum(x['n'] for x in g)
            vals.extend([sum(x['sum20'] for x in g),round(sum(x['sumL200'] for x in g)/max(cnt,1),2)])
        print('SELECT',part,cnt,*vals)
    io.put(out/'verified.json',dict(code=io.sha(Path(__file__)),bank=io.sha(lock),sources=sources,
                    files={p.name:io.sha(p) for p in out.glob('*.csv')}))
if __name__=='__main__':profile()

