"""Paired, scene-balanced launch decision on the locked development set.
No model or measurement is modified here. The six-scene path cannot choose an arm.
"""
from r48_stats import *
import r48_stats as A,r49_init as I
VERSION=R.sha(Path(__file__).resolve())
def guardline(q):
    print('PAIR',q['parent'],q['arm'],round(q['mean'],7),q['wins'],q['max_regress_scan'],*[round(q[s],5) for s in ['worst','loo_low','s2d_keep','F1','L200_pct','whole_psnr','fg_psnr']],int(q['enough']),int(q['guards']),flush=True)
def desc(ns,raw,arms):
    out=[]
    for a in arms:
        z=dict(tag=a,**{k:avg(raw[n,a][k] for n in ns) for k in metrics})
        print('MEAN',a,*[round(z[k],6) for k in ('keep','d2s_keep','s2d_keep','F1','whole_L200','whole_psnr','fg_psnr')],flush=True)
        out.append(z)
    return out
def stack(task,group,raw,pins,renames=None):
    data,h=load(task,group);pins[task]=h
    if renames is None:renames={a:a for n,a in data}
    for n in sets[group]:
        for a,b in renames.items():
            assert (n,b) not in raw and (n,a) in data
            raw[n,b]=data[n,a]
def save(out,group,raw,pins,pairs,extra):
    arms=list(dict.fromkeys(a for n,a in raw))
    ns=sets[group];tests=[]
    values=desc(ns,raw,arms)
    for p,a in pairs:
        q=comp(ns,raw,p,a);tests.append(q)
        assert abs(q['mean']-avg(raw[n,p]['keep']-raw[n,a]['keep'] for n in ns))<1e-12
        guardline(q)
    R.table(out/'mean.csv',values);R.table(out/'effects.csv',tests)
    R.table(out/'paired.csv',[dict(scan=n,tag=a,**q) for (n,a),q in raw.items()])
    request=dict(group=group,sources=pins,code=VERSION,stats=R.sha(Path(A.__file__)),extra=extra)
    R.seal(out,request,sorted(out.glob('*.csv')));R.verify(out,request)
    print('REPORT',group,R.sha(out/'verified.json'))
    return {(r['parent'],r['arm']):r for r in tests}
def decide(group):
    assert group in ('dev','six')
    raw={};pins={};f=I.ROOT/'decision.json'
    stack('49C',group,raw,pins)
    stack('48B',group,raw,pins,{'111':'K5'})
    out=J/'reports'/('49C-'+group)
    if group=='dev':
        stack('49H',group,raw,pins)
        d=J/'reports/49-direct/dev';R.verify(d);pins['direct']=R.sha(d/'verified.json')
        def cd(a):return avg(raw[n,a]['keep'] for n in DEV)
        strongest=min(I.STRONG,key=cd)
        full=table(d/'risk-summary.csv')
        risk=lambda method,n:float(next(r for r in full if r['method']==method and float(r['keep'])==n)['avg'])
        check=[risk('combined',n)<risk('cycle',n) for n in (.5,.75)]
        source=table(d/'depth-mean.csv')
        def val(a):return float(next(r for r in source if r['tag']==a and r['part']=='all' and r['stage']=='center')['avg'])
        pairs=[(a,'D7') for a in [*I.ARMS[:-1],'K5']]+[(a,'D8') for a in ['D7','K5','perm','shrink','count']]
        tests=save(out,group,raw,pins,pairs,dict(strong=strongest,ordered=I.STRONG))
        base=tests[strongest,'D7'];q=tests['D7','D8']
        controls=all(cd('D8')<cd(a) for a in ['perm','shrink','count'])
        # Failure against the original cycle score is reported. Never use a held
        # validation fold as the inference calibration for its own scene.
        candidate=q['joint_numeric_only'] and tests['K5','D8']['joint_numeric_only'] and controls and val('D8')<val('D7')
        result=dict(strong=strongest,code=VERSION,reason='minimum equal-scene CD on dev only; predeclared order breaks ties',input=R.sha(out/'verified.json'),
            D8=bool(candidate),safety_review=bool(candidate),strong_signal=base['joint_numeric_only'],controls=controls,ranking_checks=check,
            primary_pass=q['joint_numeric_only'],K5_pass=tests['K5','D8']['joint_numeric_only'],delta_mm=R.read(J/'reports/48A-repeat.json')['delta'])
        if candidate:raise RuntimeError('Needs multiview reliability and stratum direction review before promotion')
        R.put(f,result)
        print('DECISION',strongest,result['D8'],result['primary_pass'],result['K5_pass'],controls,check,R.sha(f),flush=True)
    else:
        sel=R.read(f);assert not sel['D8']
        strongest=sel['strong']
        tests=save(out,group,raw,pins,[(strongest,'D7'),('K5','D7')],dict(decision=R.sha(f)))
        q=tests[strongest,'D7']
        print('STRONG_NUMERIC',strongest,sel['strong_signal'],q['joint_numeric_only'],flush=True)
if __name__=='__main__':decide(sys.argv[1])
