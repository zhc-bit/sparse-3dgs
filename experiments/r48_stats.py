"""Equal-scene analyses after seals. Improvements positive, adverse deltas signed."""
import os,sys,csv,json,math,itertools
from pathlib import Path
import numpy as np
from experiments import r43_record as R
J=R.checked(Path(os.environ['J']));HERE=Path(__file__).resolve()
DEV=[24,37,40,106];SIX=[55,63,65,69,83,97]
sets={'dev':DEV,'six':SIX,'all':DEV+SIX+[105,110,114,118,122]}
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def avg(x):return float(np.mean(list(x)))
def stats(x):
    x=np.array(x,dtype=float);assert x.ndim==1 and len(x)>=2 and np.isfinite(x).all()
    loo=(x.sum()-x)/(len(x)-1)
    sample=np.random.default_rng(520023).choice(x,(10000,len(x)),replace=True).mean(1)
    flip=np.array(list(itertools.product((-1,1),repeat=len(x))))
    p=float((abs((flip*x).sum(1))>=abs(x.sum())-1.e-13).mean())
    q=np.quantile(sample,[.025,.975,.05,.95])
    return dict(mean=avg(x),median=float(np.median(x)),wins=int((x>0).sum()),losses=int((x<0).sum()),worst=float(x.min()),loo_low=float(loo.min()),loo_high=float(loo.max()),ci_low=float(q[0]),ci_high=float(q[1]),eq_low=float(q[2]),eq_high=float(q[3]),sign_p=p)
metrics='keep d2s_keep s2d_keep F1 F5 mean cap20 d2s_bad s2d_bad whole_psnr whole_ssim fg_psnr fg_ssim whole_L5 whole_L200 whole_hit5 whole_miss_rate fg_L5 fg_L200'.split()
def load(task,group,mode='both'):
    d=J/'results'/(task+'-score')/group
    f=d/(mode+'.csv')
    plan=R.read(d/(mode+'-plan.json'))
    src=J/'results'/task
    pins=R.read(src/(group+'-sealed.json'),plan['source'])
    rows=table(f)
    for n in sets[group]:
        x=R.read(src/f'scan{n}/sealed.json',pins[str(n)])
        rr=table(d/f'{mode}-{n}.csv')
        assert rr==[r for r in rows if int(r['scan'])==n]
        assert [r['tag'] for r in rr]==plan['tags']
        for r in rr:
            a=r['tag'];p=d/a;v=R.read(src/f'scan{n}/{a}/verified.json',x['cells'][a])
            assert r['mesh']==v['mesh']['sha']
            q=p/f'fixed23/scan{n}/K5';u=R.read(q/'proof.json')
            z=R.read(q/'verified.json',u['verified'])['row']
            assert all(float(z[k])==float(r[k]) for k in metrics[:9]) and z['mesh']==r['mesh']
            R.verify(p/f'views/scan{n}')
    return {(int(r['scan']),r['tag']):{k:float(r[k]) for k in metrics} for r in rows},R.sha(f)
def comp(ns,raw,parent,arm):
    v=lambda a,k:np.asarray([raw[n,a][k] for n in ns])
    x=lambda k:v(arm,k)-v(parent,k)
    cd=-x('keep');s=stats(cd)
    q=dict(parent=parent,arm=arm,**s)
    for k in metrics[1:]:q['uncapped_change' if k=='mean' else k]=avg(x(k))
    assert abs(q['mean']-avg(cd))<1e-12
    q['L200_pct']=100*q['whole_L200']/avg(v(parent,'whole_L200'))
    q['fgL200_pct']=100*q['fg_L200']/avg(v(parent,'fg_L200'))
    q['max_regress_scan']=int(ns[int(np.argmin(cd))])
    delta=R.read(J/'reports/48A-repeat.json')['delta']
    q['enough']=s['mean']>=delta and s['wins']>={4:3,6:4,15:10}[len(ns)] and s['loo_low']>0
    q['guards']=q['s2d_keep']<=.005 and q['F1']>=-.2 and q['L200_pct']<=1 and q['whole_psnr']>=-.05 and q['fg_psnr']>=-.05 and s['worst']>=-.02
    q['joint_numeric_only']=q['guards'] and q['enough']
    return q
def report(task,group):
    ns=sets[group];raw,h=load(task,group)
    out=J/f'reports/{task}-{group}-v2'
    pins={task:h}
    if task=='48C':
        parent,h=load('48B',group);pins['48B']=h
        for n in ns:raw[n,'111']=parent[n,'111']
    arms=list(dict.fromkeys(a for n,a in raw))
    results=[];tests=[];paired=[]
    for a in arms:
        q={k:avg(raw[n,a][k] for n in ns) for k in metrics}
        results.append(dict(tag=a,**q));print('AVG',a,*[round(q[k],6) for k in ('keep','s2d_keep','F1','whole_L200','whole_psnr','fg_psnr')])
    pairs=[(a,'111') for a in arms if a!='111']
    if task=='48B':
        for i in range(3):
            for a in arms:
                if a[i]=='0':
                    b=a[:i]+'1'+a[i+1:]
                    if (a,b) not in pairs:pairs.append((a,b))
        for n in ns:
            z=lambda a:raw[n,a]['keep']
            paired.append(dict(scan=n,motion=z('011')-z('111'),target=z('101')-z('111'),position=z('110')-z('111'),total=z('000')-z('111'),interaction=(z('010')-z('011'))-(z('110')-z('111'))))
        R.table(out/'primary.csv',paired)
        for k in list(paired[0])[1:]:
            s=stats([r[k] for r in paired]);print('EFFECT',k,*[round(s[z],7) for z in ('mean','wins','worst','loo_low','loo_high')])
    else:
        t=[]
        for n in ns:t.extend(table(J/f'results/48C/scan{n}/training.csv'))
        R.table(out/'training.csv',t)
        for a in ['signed','free','abs','shift']:
            a0=[r for r in t if r['tag']==a]
            print('TRAIN',a,*[round(avg(float(r[k]) for r in a0),5) for k in ('train_psnr','mean','p95','seconds','peak','params')])
    for u,v in pairs:
        q=comp(ns,raw,u,v);tests.append(q)
        if v=='111':print('GATE',u,round(q['mean'],7),q['wins'],q['max_regress_scan'],int(q['enough']),int(q['guards']),*[round(q[k],5) for k in ('s2d_keep','F1','L200_pct','whole_psnr','fg_psnr')])
    R.table(out/'mean.csv',results);R.table(out/'effects.csv',tests)
    R.table(out/'paired.csv',[dict(scan=n,tag=a,**raw[n,a]) for n,a in raw])
    R.seal(out,dict(task=task,group=group,program=R.sha(HERE),inputs=pins,convention='gain=parent_CD-arm_CD, other columns arm-parent; numeric guards also require inspection for persistent loss of reliable surfaces'),[p for p in out.glob('*.csv')])
    print('REPORT',task,group,R.sha(out/'verified.json'))
if __name__=='__main__':report(*sys.argv[1:])
