"""R11 scoring ONLY. Report input depth, matched parent harm, and coverage losses.
Predictions and export banks must be locked before accessing any GT.
"""
from pathlib import Path
import argparse,os,sys,hashlib,time
import numpy as np
from .r7_mesh import folder,NS,IDS
from .r7_score import summarise,measures,compare,aged
from .r6_weak_fast import table
from . import real_anchor_surface as io

def report(stage,parent):
    root=folder('R11'); d=root/stage/'paired';d.mkdir(exist_ok=True)
    bank=io.read(root/('6F'+stage)/'frozen.json')
    rows=[]
    for n in NS:
        key=f'scan{n}'
        here=root/stage/key/'eval'
        note=io.read(here/'complete.json')
        assert note['bank']==io.sha(root/('6F'+stage)/'frozen.json')
        with np.load(io.verified(here/'all.npz',note['arrays'])) as q:
            y=q['gt'];weak=q['weak'];p=q[parent];e=measures(y,p)
            assert len(y)==dict(zip(NS,[235653,208446,227972,176424]))[n]
            ok=e<=20;hit=np.isfinite(e)
            def mean(x):return float(x.mean())
            for arm in bank[key]:
                z=q[arm];new=measures(y,z);after=np.isfinite(new)
                gain=np.minimum(e,200)-np.minimum(new,200)
                delta=compare(e,new)
                masks=dict(miss=~hit,near=hit&(p<y-20),far=hit&(p>y+20),correct=ok)
                assert sum(m.sum() for m in masks.values())==len(y)
                terms={name+'_gain':float(gain[m].sum()/len(y)) for name,m in masks.items()}
                rows.append(dict(scan=n,parent=parent,arm=arm,n=len(y),L200=mean(np.minimum(new,200)),gain=mean(gain),
                    **delta,**terms,hit2miss=int((hit&~after).sum()),miss2hit=int((~hit&after).sum()),
                    old5loss=int(((e<=5)&(new>5)).sum()),new5gain=int(((e>5)&(new<=5)).sum()),
                    weakL=mean(np.minimum(new[weak],200)) if weak.any() else None))
    table(d/(parent+'-scenes.csv'),rows)
    vals=summarise(d/(parent+'-avg.csv'),['arm'],rows,['L200','gain','H','Hgood','weakL','miss_gain','near_gain','far_gain','correct_gain'])
    for v in vals:
        sub=[q for q in rows if q['arm']==v['arm']]
        assert len(sub)==4
        v.update(maxH=max(q['H'] for q in sub),wins=sum(q['gain']>0 for q in sub),
          loo=(sum(q['gain'] for q in sub)-max(q['gain'] for q in sub))/3.,
          hurt=sum(q['new']+q['lost'] for q in sub),rescue=sum(q['rescued'] for q in sub),
          hits_lost=sum(q['hit2miss'] for q in sub),holes_filled=sum(q['miss2hit'] for q in sub))
        print(v['arm'],*[round(v[k],6) for k in ['L200','gain','maxH','wins','hurt','rescue','near_gain','miss_gain','loo']])
    table(d/(parent+'-summary.csv'),vals)
    io.put(d/(parent+'-done.json'),dict(code=io.sha(Path(__file__)),bank=io.sha(root/('6F'+stage)/'frozen.json'),
           table=io.sha(d/(parent+'-scenes.csv'))))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['report'])
    a.add_argument('--stage',default='11B');a.add_argument('--parent',default='ov_union')
    p=a.parse_args()
    if not p.stage.isalnum() or not p.parent.replace('_','').isalnum():raise ValueError()
    report(p.stage,p.parent)

