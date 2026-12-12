"""R8 scoring ONLY. Report input depth, matched parent harm, and coverage losses.
Predictions and export banks must be locked before accessing any GT.
"""
from pathlib import Path
import argparse,os,sys,hashlib,time
import numpy as np
from .r7_mesh import folder,NS,IDS
from .r9_direct import readmap
from .r7_score import summarise,measures,compare,aged
from .heldout_mesh_first_hit import pfm_source
from .r6_weak_fast import table
from . import real_anchor_surface as io

def inputs():
    from scipy.stats import rankdata
    r=folder('R9')
    b=r/'6F9A/frozen.json'
    assert b.is_file()
    d=r/'9A/input-eval';d.mkdir(exist_ok=True)
    if (d/'done.json').exists():raise FileExistsError(d)
    rows=[];gt={};rank=[]
    for n in NS:
        for cid in IDS:
            y,h=pfm_source(folder('R1'),folder('R2')/'data/frozen-surface-truth',n,cid)
            gt[str((n,cid))]=h
            # The fixed 256-pixel reference is upsampled for diagnostics only.
            Y=np.repeat(np.repeat(y,2,0),2,1)
            valid=(Y>0)&np.isfinite(Y)
            v=readmap(n,cid)
            e=measures(Y,v['direct']*1000.)
            g=measures(Y,v['g']*1000.)
            from scipy.ndimage import maximum_filter,minimum_filter
            stable=valid&(maximum_filter(Y,5)-minimum_filter(Y,5)<=10.)
            for name in ['direct','first','middle','mid','high','nearest','scale3','median5','g','fuse','pure']:
                z=v[name];t=measures(Y,z*1000.)
                for tag,m in [('all',valid),('smooth',stable),('G_missing',valid&~np.isfinite(g)),('disagree',valid&(np.abs(v['direct']-v['g'])>.020)&(v['g']>0))]:
                    if not m.any():continue
                    rows.append(dict(scan=n,view=cid,arm=name,part=tag,n=int(m.sum()),L=float(np.minimum(t[m],200).mean()),
                        err5=float((t[m]>5).mean()),err20=float((t[m]>20).mean()),miss=float((~np.isfinite(t[m])).mean()),
                        win_G=float((t[m]<g[m]).mean()),gain_G=float((np.minimum(g[m],200)-np.minimum(t[m],200)).mean())))
            for tag,u in [('msc',v['scalediff']),('ref',v['refdiff']),('spread',v['spread']),('conf',-v['confidence']),
                    ('G_disagree',np.abs(v['direct']-v['g']))]:
                m=valid&np.isfinite(u)&np.isfinite(e)&((v['g']>0) if tag=='G_disagree' else True)
                aa=u[m];bb=e[m]>20
                bad=int(bb.sum());good=len(bb)-bad
                if not good or not bad:continue
                auc=float((rankdata(aa)[bb].sum()-bad*(bad+1)/2)/(bad*good))
                rank.append(dict(scan=n,cid=cid,method=tag,n=len(bb),bad=bad,auc=auc))
    table(d/'view.csv',rows);table(d/'risk.csv',rank)
    for q in summarise(d/'summary.csv',['arm','part'],rows,['n','L','err5','err20','miss','win_G','gain_G']):
        if q['part']=='all':print(q['arm'],*[round(q[k],5) for k in ('L','err5','err20','miss','gain_G')])
    for q in summarise(d/'auc.csv',['method'],rank,['auc']):print('AUC',q['method'],round(q['auc'],5))
    io.put(d/'done.json',dict(code=io.sha(Path(__file__)),truth=gt,bank=io.sha(b),summary=io.sha(d/'summary.csv'),auc=io.sha(d/'auc.csv')))
def report(stage,parent):
    root=folder('R9'); d=root/stage/'paired';d.mkdir(exist_ok=True)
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
    a.add_argument('--stage',default='9A');a.add_argument('--parent',default='ov_union')
    p=a.parse_args()
    if not p.stage.isalnum() or not p.parent.replace('_','').isalnum():raise ValueError()
    if p.mode=='inputs':inputs()
    else:report(p.stage,p.parent)

