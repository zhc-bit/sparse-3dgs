"""R50 fixed scene-wise comparisons, ground truth enters only after sealing."""
from pathlib import Path
import sys,os,csv
import numpy as np
import r48_stats as S,r49_decide as D,r49_rays as V
from r48_stats import J,R,table,avg,sets
ROOT=J/'results/50C'
VERSION=R.sha(Path(__file__).resolve())
def order(group):
    tags=R.read(ROOT/(group+'.json'))['arms']
    plans=[('50C',{a:a for a in tags}),('48B',{'111':'K5'})]
    pairs=[('F0',a) for a in tags if a!='F0']+[(a,'F4') for a in tags[1:] if a!='F4']+[('K5','F4'),('K5','F0')]
    return plans,pairs,'F0'
def rays(group):V.run('50C',group,order(group))
def report(group):
    assert group in ('dev','six')
    out=J/'reports'/('50C-'+group)
    tags,pairs,ref=order(group)
    raw={};pins={}
    for t,p in tags:D.stack(t,group,raw,pins,p)
    arms=list(tags[0][1])
    points=J/'reports/50C-rays'/group;R.verify(points)
    pins['ray']=R.sha(points/'verified.json')
    ns=sets[group]
    metric=lambda t:avg(raw[n,t]['keep'] for n in ns)
    data=table(points/'transition-mean.csv')
    def net(p,q,s='whole'):
        v,=[a for a in data if a['part']==s and a['tag']==q and a['parent']==p]
        assert int(v['scenes'])==len(ns)
        return float(v['net']),int(v['count_net'])
    if group=='dev':simple=min(['F1','F2','F3'],key=metric)
    else:simple=R.read(ROOT/'decision.json')['simple']
    records=[];times=[];budget=[]
    lock=R.read(ROOT/(group+'-sealed.json'))
    for n in ns:
        d=ROOT/f'scan{n}';f=R.read(d/'sealed.json',lock[str(n)])
        ts=table(R.match(d/'time.csv',f['time']))
        t={q['tag']:q for q in ts}
        assert set(arms)==set(t)
        ratio=float(t['F6']['total'])/float(t['F4']['total'])
        budget.append(dict(scan=n,F4=float(t['F4']['total']),F6=float(t['F6']['total']),ratio=ratio,steps=int(t['F6']['steps']),ok=abs(ratio-1)<=.05))
        for a in arms:
            q=f['traces'][a];m=d/('move-'+q['path']);s=d/('snapshot-'+q['path'])
            R.match(m/'verified.json',q['movement']);R.match(s/'verified.json',q['measurement']);mv=R.verify(m);snap=R.verify(s)
            tr=table(m/'training.csv');end=int(t[a]['steps'])
            rr=[x for x in tr if int(x['step'])==end and int(x['cross'])==0];assert len(rr)==3
            last=table(m/'trace.csv')[-1];assert int(last['step'])==end
            records.append(dict(**t[a],photo=avg(float(x['photo']) for x in rr),training_psnr=avg(float(x['psnr']) for x in rr),
                saturation=float(last['sat']),temporary=mv['temporary'],average_move=mv['move']['mean'],change=float(t[a]['direct'])))
    for a in arms:
        x=[r for r in records if r['tag']==a];assert len(x)==len(ns)
        mean=dict(tag=a,**{k:avg(float(r[k]) for r in x) for k in x[0] if k not in ('tag','scan','front_excluded')})
        print('FIT',a,*[round(mean[k],6) for k in ['total','motion','training_psnr','photo','saturation','average_move','direct']],flush=True)
        times.append(mean)
    for r in budget:print('BUDGET',r['scan'],r['steps'],round(r['ratio'],5),r['ok'])
    for a,rows in [('compute',records),('cost',times),('budget',budget)]:R.table(out/(a+'.csv'),rows)
    results=D.save(out,group,raw,pins,pairs,dict(program=VERSION,simple=simple))
    comparator=list(dict.fromkeys([simple,'F6']+(['F3','uniform','shuffle'] if group=='dev' else [])))
    checks=[]
    for p in ['F0','K5',*comparator]:
        improvement,change=net(p,'F4')
        x=results[p,'F4'];checks.append(x['mean']>0 and improvement>0 and change>0)
        print('REL',p,round(x['mean'],7),round(improvement,6),change,round(net(p,'F4','stable_multi')[0],6),int(x['guards']),flush=True)
    candidate=bool(all(checks) and all(results[p,'F4']['joint_numeric_only'] for p in ('F0','K5')))
    print('F4_REVIEW',group,simple,candidate,flush=True)
    if group=='dev':
        R.put(ROOT/'decision.json',dict(program=VERSION,simple=simple,dev=R.sha(ROOT/'dev-sealed.json'),report=R.sha(out/'verified.json'),
             numeric=candidate,needs_budget_matched=not all(x['ok'] for x in budget),advance=False,review='Review local loss, timing and six without retuning; no promotion on development alone'))
def eth():
    import r48_ethread as E
    root=J/'results/50CETH'
    tags=R.read(root/'eth.json')['arms']
    pairs=[('F0',a) for a in tags if a!='F0']+[(a,'F4') for a in tags[2:]]
    E.execute(root,tags,pairs)
    src=J/'results/50CETH-score';seal=R.read(src/'sealed.json')
    rows=table(R.match(src/'scene.csv',seal['summary']))
    out=J/'reports/50ETH';records=[]
    for parent,arm in pairs:
        byscene=[]
        for n,p in seal['proof'].items():
            R.match(src/n/'verified.json',p);R.verify(src/n)
            def measure(a,m,k):return float(next(r[k] for r in rows if r['scene']==n and r['arm']==a and r['part']==m))
            delta=lambda m,k:measure(arm,m,k)-measure(parent,m,k)
            x=dict(parent=parent,arm=arm,scene=n,near=delta('near','hit5'),all5=delta('all','hit5'),psnr=delta('all','psnr'),coverage=delta('all','valid'),cap=delta('all','cap20'))
            byscene.append(x);records.append(x)
            if arm=='F4' and parent=='F0':print('ETH_ROW',n,*[round(x[k],7) for k in ('near','all5','psnr','coverage','cap')])
        st=S.stats([r['near'] for r in byscene]);p=avg(r['psnr'] for r in byscene)
        print('TRANSFER',parent,arm,round(st['mean'],7),st['wins'],round(st['loo_low'],6),round(p,6),st['mean']>=.2 and st['wins']>=5 and st['loo_low']>0 and p>=-.02)
    R.table(out/'paired.csv',records);R.seal(out,dict(version=VERSION,lock=R.sha(src/'sealed.json')),[out/'paired.csv'])
    print('LOCK50X',R.sha(out/'verified.json'))
if __name__=='__main__':
    if sys.argv[1]=='eth':eth()
    elif sys.argv[1]=='rays':rays(sys.argv[2])
    else:report(sys.argv[1])
