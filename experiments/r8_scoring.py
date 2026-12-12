"""R8 scoring ONLY. Report input depth, matched parent harm, and coverage losses.
Predictions and export banks must be locked before accessing any GT.
"""
from pathlib import Path
import argparse,os,sys,hashlib,time
import numpy as np
from .r7_mesh import folder,NS,IDS
from .r8_chart import native
from .r7_score import summarise,measures,compare,aged
from .heldout_mesh_first_hit import pfm_source
from .r6_weak_fast import table
from . import real_anchor_surface as io

def inputs():
    r=folder('R8')
    bank=r/'6F8A/frozen.json'
    assert bank.is_file()
    d=r/'8A/input-eval'
    if (d/'done.json').exists():raise FileExistsError(d)
    d.mkdir(exist_ok=True)
    rows=[];gt={};seen={}
    for n in NS:
        base=io.read(r/f'8A/scan{n}/sealed.json')
        seen[n]=io.sha(r/f'native/scan{n}/sealed.json')
        assert seen[n]==base['source']
        for cid in IDS:
            y,h=pfm_source(folder('R1'),folder('R2')/'data/frozen-surface-truth',n,cid)
            gt[str((n,cid))]=h
            for size in (256,512,1024):
                v=native(n,cid,size);f=size//256
                label=np.repeat(np.repeat(y,f,0),f,1)
                valid=np.isfinite(label)&(label>0)
                prior=v['orig'];new=v['g']
                E=measures(label,1000.*prior);D=measures(label,1000.*new)
                hit=new>0;old=prior>0
                for name,m in [('all',np.ones_like(hit)),('new',hit&~old),('both',hit&old),('lost',~hit&old),
                         ('unfilled',~hit&~old),('new_high',hit&~old&(v['alpha']>.95))]:
                    sel=m&valid
                    rows.append(dict(scan=n,cid=cid,size=size,region=name,positions=int(m.sum()),
                                 valid_den=int(valid.sum()),**aged(sel,E,D),
                                 prior_sum=float(np.minimum(E[sel],200).sum()),trial_sum=float(np.minimum(D[sel],200).sum())))
        table(d/'individual.csv',rows)
    group=[]
    for size in (256,512,1024):
        for region in ['all','new','both','lost','unfilled','new_high']:
            g=[r for r in rows if r['size']==size and r['region']==region]
            rec={k:sum(v[k] for v in g) for k in list(g[0])[4:]}
            group.append(dict(size=size,region=region,**rec))
            if region in ['all','new','unfilled','both']:
                print(size,region,rec['positions'],rec['n'],rec['trial5'],rec['trial20bad'],rec['damaged'],rec['rescued'],
                    *(round(rec[k]/max(1,rec['n']),4) for k in ['prior_sum','trial_sum']))
    table(d/'summary.csv',group)
    io.put(d/'done.json',dict(code=io.sha(Path(__file__)),truth=gt,sealed=seen,summary=io.sha(d/'summary.csv')))
def report(stage,parent):
    root=folder('R8'); d=root/stage/'paired';d.mkdir(exist_ok=True)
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
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['inputs','report'])
    a.add_argument('--stage',default='8A');a.add_argument('--parent',default='connected')
    p=a.parse_args()
    if not p.stage.isalnum() or not p.parent.replace('_','').isalnum():raise ValueError()
    if p.mode=='inputs':inputs()
    else:report(p.stage,p.parent)

