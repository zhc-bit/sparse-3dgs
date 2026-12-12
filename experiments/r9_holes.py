"""Post-freeze audit of what becomes visible in the added layers.
All depth in mm. No per-pixel or per-face truth verdict returned to candidate code.
"""
import argparse,csv
import numpy as np
from pathlib import Path
from .r7_score import folder,measures,summarise,table,NS
from . import real_anchor_surface as io

def summary(stage,parent='direct'):
    root=folder('R9');d=root/stage;out=d/'holes'
    if (out/'verified.json').is_file():raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    locked=root/('6F'+stage)/'frozen.json'
    bank=io.read(locked);rows=[];zones=[];src={}
    for n in NS:
        k=f'scan{n}';v=d/k/'eval';rec=io.read(v/'complete.json')
        assert rec['bank']==io.sha(locked)
        u=root/'9A'/k/'opportunity'
        p=io.read(u/'checked.json')
        with np.load(io.verified(u/'profile.npz',p['arrays'])) as q:
            groups={'hidden_in_frame':(q['hidden']==q['fov'])&(q['fov']>0),'all3':q['hidden']==3,
                   'visible':q['visible']>0,'invisible3':q['fov']==0,'prior_alone':q['parent']<=20}
            base=q['direct']
        src[n]=dict(ref=p['arrays'],arms=rec['arrays'])
        with np.load(io.verified(v/'all.npz',rec['arrays'])) as q:
            y=q['gt'];b=q[parent]
            e=measures(y,b);hit=np.isfinite(e);old=e<=20
            if parent=='direct':np.testing.assert_array_equal(e,base)
            for arm in bank[k]:
                t=measures(y,q[arm]);now=np.isfinite(t)
                add=(~hit)&now
                loss=np.minimum(e,200)-np.minimum(t,200)
                stats=dict(scan=n,arm=arm,parent=parent,n=len(e),old_miss=int((~hit).sum()),post_miss=int((~now).sum()),
                   new_hit=int(add.sum()),new5=int((add&(t<=5)).sum()),new20=int((add&(t<=20)).sum()),
                   new50=int((add&(t<=50)).sum()),new_bad50=int((add&(t>50)).sum()),
                   dominated=int((hit&~now).sum()),good_lost=int((old&(t>20)).sum()),
                   old_badrescued=int(((e>20)&hit&(t<=20)).sum()),new200=int((add&(t>=200)).sum()),
                   L200=float(np.minimum(t,200).mean()),L50=float(np.minimum(t,50).mean()),L20=float(np.minimum(t,20).mean()),
                   L5=float(np.minimum(t,5).mean()),mean_gain=float(loss.mean()),old_gain=float(loss[hit].sum()/len(y)),
                   recovered=float(loss[add].sum()/len(y)),valid5_gain=int((t<=5).sum()-(e<=5).sum()),
                   count20_gain=int((t<=20).sum()-(e<=20).sum()))
                assert stats['new_hit']==stats['new_bad50']+stats['new50']
                rows.append(stats)
                for group,m in groups.items():
                    use=m&add
                    zones.append(dict(scan=n,arm=arm,part=group,missing=int((m&~hit).sum()),added=int(use.sum()),
                        good20=int((use&(t<=20)).sum()),good5=int((use&(t<=5)).sum()),
                        loss_gain=float(loss[use].sum()/len(y)),hit_change=float(loss[hit&m].sum()/len(y))))
    table(out/'scene.csv',rows);table(out/'groups.csv',zones)
    summary=summarise(out/'mean.csv',['arm'],rows,list(rows[0])[3:])
    totals=[]
    for rec in summary:
        name=rec['arm'];group=[q for q in rows if q['arm']==name]
        assert len(group)==4
        keys=['new_hit','new5','new20','new50','new_bad50','new200','dominated','good_lost','old_badrescued','valid5_gain','count20_gain']
        t={k:sum(q[k] for q in group) for k in keys}
        t.update(arm=name,P20=t['new20']/max(1,t['new_hit']),P5=t['new5']/max(1,t['new_hit']))
        totals.append(t)
        if name not in ('A0','clean','connected','ov_union','ov_union_safe','fullfuse512','bridge20','nearest','direct','close'):
            print(name,*[t[k] for k in ('new_hit','new5','new20','new_bad50','good_lost','valid5_gain','count20_gain')],
                      *[round(rec[k],4) for k in ('recovered','old_gain','L200','L20')])
    table(out/'sum.csv',totals)
    summarise(out/'groups_mean.csv',['arm','part'],zones,list(zones[0])[3:])
    io.put(out/'verified.json',dict(bank=io.sha(locked),code=io.sha(Path(__file__)),parent=parent,
      source=src,table=io.sha(out/'scene.csv'),total=io.sha(out/'sum.csv'),groups=io.sha(out/'groups.csv')))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',required=True);a.add_argument('--parent',default='direct')
    p=a.parse_args();assert p.stage.isalnum() and p.parent.replace('_','').isalnum();summary(p.stage,p.parent)

