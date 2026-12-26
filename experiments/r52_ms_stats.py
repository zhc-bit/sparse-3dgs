"""Development-only outcome analysis. Read all 24 locked endpoints, no hyperparameter selection."""
from pathlib import Path
import os,sys,json,csv,math
from statistics import mean
from collections import defaultdict
import r48_stats as A,r52_paired as T
from experiments import r43_record as R
from experiments.r43_record import sha,read
J=A.J
DEV=[24,37,40,106]
TAGS=['C','U70','F32','F63','B32','B63']
END=TAGS+['Old']
PAIRS=[(t,'C') for t in TAGS[1:]]+[(t,'F'+t[1:]) for t in TAGS if t.startswith('B')]+[(t,'U70') for t in TAGS[2:]]+[(t,'Old') for t in TAGS]
BASE=J/'results/MSA';OUT=J/'reports/MSA'
PROG=sha(Path(__file__).resolve())
def compact(dst,key,cols,rows,digits=6):
    lines=[','.join(cols)]
    for r in rows:
        def entry(x):
            if x is None:return ''
            if type(x)==float:
                assert math.isfinite(x)
                return format(x,'.%df'%digits)
            return str(x)
        lines.append(','.join(entry(r[k]) for k in cols))
    p=dst/(key+'.csv')
    with R.produce(p,'w') as f:f.write('\n'.join(lines)+'\n')
    print('MSA_PORT',key,len(rows),sha(p),flush=True)
def summaries(rows,groups,columns):
    bins=defaultdict(list)
    for row in rows:bins[tuple(row[k] for k in groups)].append(row)
    data=[]
    for g,v in bins.items():
        a=dict(zip(groups,g))
        for k in columns:
            vals=[t[k] for t in v if t.get(k) is not None and t[k]!='']
            a[k]=mean(float(x) for x in vals) if vals else None
        data.append(a)
    return data
def record(d,req,values):
    paths=[]
    for tag,rows in values.items():
        p=d/(tag+'.csv');R.table(p,rows);paths.append(p)
    p=d/'values.json';R.put(p,values)
    R.seal(d,req,paths+[p]+sorted((d/'short').glob('*.csv')))
    R.verify(d,req)
    print('MSA_SUMMARY',d.name,sha(d/'verified.json'),flush=True)
def qcheck(t):
    v,p=A.load(t,'dev')
    rows=A.table(J/f'results/{t}-score/dev/both.csv')
    for r in rows:
        x=v[int(r['scan']),r['tag']]
        x.update({k:float(r[k]) for k in ['fg_hit5','fg_miss_rate']})
    return v,p
def typical():
    raw,checksum=qcheck('MSA');ref,old=qcheck('48B')
    assert set(raw)=={(n,t) for n in DEV for t in TAGS}
    reg=read(BASE/'dev-sealed.json');measure=[];regions=[]
    for n in DEV:
        raw[n,'Old']=ref[n,'111']
        d=BASE/f'scan{n}';v=read(d/'sealed.json',reg[str(n)])
        for k,h in v['tables'].items():R.match(d/k,h)
        measure.extend(A.table(d/'motion.csv'));regions.extend(A.table(d/'regions.csv'))
    delta=read(J/'reports/48A-repeat.json')['delta']
    assert delta==.005
    keys=list(raw[DEV[0],'C'])
    scores=[dict(scan=n,tag=t,**raw[n,t]) for n in DEV for t in END]
    summary=summaries(scores,['tag'],keys)
    motion=summaries(measure,['tag'],[k for k in measure[0] if k not in ('scan','tag','trajectory')])
    regcols=[k for k in regions[0] if k not in ('scan','tag','region')]
    regstats=summaries(regions,['tag','region'],regcols)
    assert len(scores)==28 and len(measure)==24 and len(regions)==96
    main=[];detail=[]
    for x,y in PAIRS:
        out={};val=lambda t,k:[raw[n,t][k] for n in DEV]
        for k in keys:
            high=(k in ('F1','F5') or k.endswith(('_hit5','_psnr','_ssim')))
            b=T.dist(DEV,val(x,k),val(y,k),1 if high else -1)
            detail.append(dict(x=x,y=y,key=k,**b));out[k]=b
        u=out['keep'];diff=lambda k:out[k]['diff']
        pct=lambda k:100.*diff(k)/out[k]['mean_y']
        a=dict(x=x,y=y,gain=-u['diff'],wins=u['wins'],losses=u['losses'],median=-u['median'],worst=u['worst_loss'],
            worst_scene=u['worst_scene'],jack_min=-u['jack_high'],jack_max=-u['jack_low'],ci_min=-u['hi95'],ci_max=-u['lo95'],p=u['p_exact'],
            d2s=diff('d2s_keep'),s2d=diff('s2d_keep'),dF1=diff('F1'),dF5=diff('F5'),dCap=diff('cap20'),dRaw=diff('mean'),
            psnr=diff('whole_psnr'),fgpsnr=diff('fg_psnr'),L200_pct=pct('whole_L200'),fgL200_pct=pct('fg_L200'),
            hit_pp=100*diff('whole_hit5'),fg_hit_pp=100*diff('fg_hit5'),miss_pp=100*diff('whole_miss_rate'))
        a.update({'gain'+str(n):raw[n,y]['keep']-raw[n,x]['keep'] for n in DEV})
        a['primary']=a['gain']>=delta and a['wins']>=3 and a['jack_min']>0 and a['worst']<=.02
        a['protection']=a['s2d']<=.005 and a['dF1']>=-.2 and a['L200_pct']<=1 and min(a['psnr'],a['fgpsnr'])>=-.05
        a['numeric']=a['primary'] and a['protection']
        print('MSA_PAIR',x,y,*[round(a[k],6) for k in ('gain','wins','dF1','s2d','L200_pct','hit_pp','psnr','fgpsnr')],int(a['numeric']),flush=True)
        main.append(a)
    for r in summary:
        print('MSA_AVG',r['tag'],*[round(r[k],6) for k in ('keep','d2s_keep','s2d_keep','F1','F5','cap20','mean','whole_L200','whole_hit5','fg_psnr')],flush=True)
    dst=OUT/'score';small=dst/'short'
    for key,cols,rows in [
        ('geo','scan tag keep d2s_keep s2d_keep F1 F5 cap20 mean',scores),
        ('rgb','scan tag whole_psnr fg_psnr whole_ssim fg_ssim whole_L200 whole_hit5 whole_miss_rate fg_L200 fg_hit5 fg_miss_rate',scores),
        ('effects','x y gain wins jack_min worst dF1 s2d L200_pct psnr fgpsnr hit_pp',main),
        ('train','tag parameters train_s peak paint_change last_photo low_fraction cosine avg_move accepted',motion),
        ('regions','tag region n move final valid accepted violated final_violated',regstats)]:
        compact(small,key,cols.split(),rows)
    record(dst,dict(program=PROG,seal=sha(BASE/'dev-sealed.json'),input=checksum,base=old,paired=sha(Path(T.__file__)),delta=delta,
        signs='x relative to y. gain = CD(y)-CD(x); all other contrasts x-y; F1,F5 and hit_pp in pp; percentage changes for L200.',
        rule='numerical checks only. Also inspect reliable dropout and per-ray transitions. No independent efficacy claim.'),
        dict(scene=scores,means=summary,comparisons=main,detail=detail,motion=measure,regions=regions,training=motion,regstats=regstats))
if __name__=='__main__':
    assert sys.argv[1:]==['summary'];typical()
