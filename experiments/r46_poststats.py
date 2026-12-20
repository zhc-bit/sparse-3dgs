"""46D3. Aggregate wall clock, integrated GPU use and model costs, preserving repeated-measures design.
Each independent scene has the same weight. Never use a timing median as the quality-assessed prediction.
"""
from . import r46_rebuilt as D,r46_rebuiltviews as V
from . import r46_postaudit as audit
from .r46_rebuilt import G,rec,SIX,Path,np,time,argparse,ARMS,COHORT,COMMIT,csv
from statistics import mean,median
from math import isfinite,prod
import itertools
TRIAL={'cold':((1,'cold'),(2,'cold'),(3,'cold')),'resident':tuple((3,f'warm{i}') for i in (1,2,3))}
EVAL={'KX':'K','NativeX':'Native'}
COST=['field','common','official','end','ext_field','ext_volume','points','vertices','live','delta_live',
      'device_MiB','torch_MiB','samples','model_bytes','bytes_ext','busy_estimate','util','sfm_changes',
      'z_mae','z_peak','disp_mae','disp_peak','time_grid','time_official','time_add','time_extract','busy_fraction']
FLAGS=['model','mesh','median','layer','anchors','depth','disparity','initial','official_exact']
def reader(d):
    with d.open() as f:return list(csv.DictReader(f))
def scalar(v):return v not in ('',None,'None')
def keys(z):return (int(z['scan']),z['arm'],int(z['launch']),z['part'])
def count(v):return len(set(v))
def first(root,book,cases):
    rows=[];stages=[]
    for n,a in itertools.product(cases,ARMS):
        x,pin=audit.obtain(n,a,root[str(n)])
        u,v=audit.one(COHORT,n,a,1,root,book,x,pin);r,=u
        assert r['run']==COMMIT
        dest=D.root('cold2')/f'scan{n}'/a
        q=rec.verify(dest);r0,=reader(dest/'timing.csv');assert q['request']['entry']['monitor']==r0['seal']==r['seal']
        assert all(r0[t]==('' if x is None else str(x)) for t,x in r.items())
        rows+=u;stages+=v
    return rows,stages
def ingest(sources):
    records=[];stages=[];proof={}
    for group,nums in sources:
        d=rec.checked(rec.base(46)/'results/46D-times'/group);doc=rec.verify(d);q=doc['request']
        assert q['tag']==COHORT and q['inputs']==G.ROOT and q['move']==audit.Z.PINS
        assert q['code']['r46_postaudit.py']==rec.sha(Path(audit.__file__))
        raw=reader(d/'observations.csv');assert len(raw)==q['rows']==len(nums)*24
        phases=reader(d/'stages.csv')
        assert {int(v['scan']) for v in raw}==set(nums)
        assert {v['seal'] for v in raw}==set(q['timing']) and len(q['timing'])==len(nums)*12
        records+=raw;stages+=phases;proof[group]=rec.sha(d/'verified.json')
    return records,stages,proof
def normalize(raw,phases,cases,firstonly):
    states=['cold'] if firstonly else list(TRIAL);subset={s:TRIAL[s][:1 if firstonly else 3] for s in states}
    expect={(n,m,j,p):s for n,m,s in itertools.product(cases,ARMS,states) for j,p in subset[s]}
    assert set(map(keys,raw))==set(expect)==set(map(keys,phases)) and len(raw)==len(expect)
    devices={};runs={};processes=[]
    for r in raw:
        k=keys(r);n,arm,launch,part=k
        assert r['state']==expect[k] and str(r['exclusive'])=='True' and r['prefix']==COHORT
        assert r['run']==COMMIT or (launch in (2,3) and r['run']==audit.POST)
        gpu=int(r['device'])
        assert gpu==(0 if n in (55,65,83) else 1) and devices.setdefault(gpu,r['gpu'])==r['gpu']
        d=rec.checked(audit.LAB/f'{COHORT}-{n}-{arm}-c{launch}')
        a=rec.read(d/'monitor.json',r['seal'])
        assert a['request']['arm']==arm and a['request']['scan']==n and a['exclusive'] and not a['errors']
        assert a['request']['hardware']==r['gpu'] and a['request']['commit']==r['run']
        audit.protocol_check(d,a['request'],a,launch)
        assert a['request']['worker']==r['worker'] and a['request']['monitor']==r['monitor']
        w,=[x for x in a['records'] if x['part']==part]
        for u in w:
            if u=='stages':continue
            if w[u] is None:assert not scalar(r[u])
            elif isinstance(w[u],(float,int)):assert (float(r[u])==float(w[u]) if u!='exclusive' else str(r[u])=='True')
        if part=='cold':
            processes.append(dict(scan=n,arm=arm,launch=launch,seal=r['seal'],device=gpu,hardware=r['gpu'],
                pid=a['driver_worker'],pids=' '.join(map(str,a['pids'])),process_seconds=a['process_wall'],nparts=len(a['records'])))
        sub=[x for x in phases if keys(x)==k];assert len(sub)==len(w['stages'])
        assert count(x['stage'] for x in sub)==len(sub)
        elapsed=0.;gpu_seconds=0.
        for row,b in zip(sub,w['stages']):
            assert row['stage']==b['stage']
            assert all(float(row[t])==b[t] for t in ['wall','busy_estimate','centres'])
            elapsed+=float(row['wall']);gpu_seconds+=float(row['busy_estimate'])
            if row['stage'] in ('field','common'):assert abs(elapsed-float(r[row['stage']]))<.0001
        assert abs(elapsed-float(r['end']))<.0001 and abs(gpu_seconds-float(r['busy_estimate']))<.0001
        assert 0<=gpu_seconds<=elapsed+.0001
        dt=dict(time_grid=float(r['common'])-float(r['field']),busy_fraction=gpu_seconds/elapsed)
        if arm[0]=='M':dt.update(time_official=float(r['official'])-float(r['field']))
        else:dt.update(time_add=float(r['ext_field'])-float(r['common']),time_extract=float(r['ext_volume'])-float(r['ext_field']))
        assert min(dt.values())>=0.
        measured=rec.read(d/part/'verified.json',a['receipts'][part+'/verified.json'])
        p=measured['result'];dt.update(mesh_bytes=p['mesh_bytes'])
        if arm[0]=='M':dt.update(native_mesh_bytes=p['native_mesh_bytes'])
        else:dt.update(cloud_bytes=p['extension']['volume']['bytes'])
        assert p['model']==r['model_sha'] and p['mesh']==r['mesh_sha']
        r.update(dt)
        for col in COST+FLAGS:
            if scalar(r.get(col)):r[col]=float(r[col]);assert isfinite(r[col])
        runs[k]=r
    assert len(devices)==len(set(devices.values()))
    assert len(processes)==count(x['seal'] for x in raw)
    return runs,states,processes
def describe(vals):
    return dict(mean=mean(vals),median=median(vals),lo=min(vals),hi=max(vals),span=max(vals)-min(vals))
def analyze(runs,states,phases,cases):
    cells=[];st=[];summaries=[];differences=[];comparisons=[];rates=[];aggregates=[]
    for n,m,s in itertools.product(cases,ARMS,states):
        group=[x for (i,k,j,p),x in runs.items() if (i,k,x['state'])==(n,m,s)]
        assert len(group) in (1,3)
        q=dict(scan=n,arm=m,state=s,runs=len(group),field_hashes=count(x['model_sha'] for x in group),
               common_hashes=count(x['mesh_sha'] for x in group))
        for metric in COST+['mesh_bytes','native_mesh_bytes','cloud_bytes']:
            vals=[float(x[metric]) for x in group if scalar(x.get(metric))]
            if not vals:continue
            assert len(vals)==len(group)
            q[metric]=median(vals);cells.append(dict(scan=n,arm=m,state=s,metric=metric,**describe(vals)))
        for col in FLAGS:
            vals=[x[col] for x in group if scalar(x.get(col))]
            if vals:q['exact_'+col]=int(sum(vals))
        summaries.append(q)
        part=[x for x in phases if (int(x['scan']),x['arm'],x['state'])==(n,m,s)]
        for name in sorted(set(x['stage'] for x in part)):
            y=[x for x in part if x['stage']==name];assert len(y)==len(group)
            st.append(dict(scan=n,arm=m,state=s,stage=name,**describe([float(x['wall']) for x in y]),
                           gpu=median(float(x['busy_estimate']) for x in y)))
    for m,s in itertools.product(ARMS,states):
        batch=[x for x in summaries if (x['arm'],x['state'])==(m,s)]
        assert len(batch)==len(cases)
        q=dict(arm=m,state=s,scenes=len(cases))
        for col in batch[0]:
            if col in ('arm','state','scan','runs'):continue
            v=[x[col] for x in batch]
            q[col]=sum(v) if col.startswith('exact_') else mean(v)
        raw=[x for x in runs.values() if x['arm']==m and x['state']==s]
        assert len(raw)==q['scenes']*batch[0]['runs']
        q['peak_max']=max(x['device_MiB'] for x in raw);aggregates.append(q)
        for metric in ('field','common','official','ext_field','ext_volume','end'):
            if metric not in q:continue
            z=[x[metric] for x in batch]
            spread=[x['span'] for x in cells if (x['arm'],x['state'],x['metric'])==(m,s,metric)]
            rates.append(dict(arm=m,state=s,metric=metric,scenes=len(z),**describe(z),max_within=max(spread),mean_within=mean(spread)))
    for s in states:
        for slow,fast,var in [('M0','K','field'),('M0','K','common'),('M1','K','field'),('M1','K','common'),
              ('M0','Native','field'),('M0','Native','common'),('M1','Native','common'),('M0','M1','field'),
              ('Native','K','field'),('Native','K','common'),('K','K','ext_field'),('Native','Native','ext_field')]:
            ext=var=='ext_field';one=[]
            for n in cases:
                row={x['arm']:x for x in summaries if (x['scan'],x['state'])==(n,s)}
                a,b=(row[slow][var],row[fast]['field']) if ext else (row[slow][var],row[fast][var])
                u=dict(state=s,numerator=slow,denominator=fast,metric=var)
                one.append(dict(scan=n,**u,a=a,b=b,ratio=a/b,delta=a-b))
            differences+=one
            vals=[x['ratio'] for x in one]
            comparisons.append(dict(**u,scenes=len(vals),ratio_of_means=mean(x['a'] for x in one)/mean(x['b'] for x in one),
                geomean=prod(vals)**(1./len(vals)),wins=sum(v>1 for v in vals),**describe(vals)))
    return dict(by_metric=cells,stages=st,scene=summaries,contrast=differences,ratios=comparisons,rates=rates,overall=aggregates)

def main(k):
    scans={'Zero':(55,65,83),'One':(63,69,97)}
    testing=k.phase=='test';firstonly=k.phase in ('first','test')
    if firstonly:
        bank,book=audit.bank()
        cases=[55,63] if testing else list(SIX)
        raw,steps=first(bank,book,cases);proof={'models':[r['seal'] for r in raw]}
    else:
        groups=list(scans) if k.phase=='all' else [k.phase]
        cases=sorted(v for j in groups for v in scans[j])
        raw,steps,proof=ingest([('measured'+slot,scans[slot]) for slot in groups])
    runs,states,pids=normalize(raw,steps,cases,firstonly)
    metrics=analyze(runs,states,steps,cases)
    for a in metrics['overall']:
        print('D3_SPEED',a['arm'],a['state'],a['scenes'],*(round(a[c],4) for c in ('field','common','end','peak_max','busy_fraction')),flush=True)
    assert len(metrics['overall'])==len(ARMS)*len(states)
    if testing:
        assert not k.seal and not k.output;return
    assert k.output.isalnum() and len(k.seal)==64
    locks=D.locked('cold2',k.seal)
    for n in cases:
        for a in ARMS:
            assert locks[str(n)][a]['monitor']==runs[n,a,1,'cold']['seal']
    request=dict(phase=k.phase,first=k.seal,proof=proof,commit_clock=COMMIT,commit_guard=audit.POST,output=k.output,
        scans=cases,records=len(raw),processes=len(pids),**G.protocol(__file__,D.__file__,V.__file__,audit.__file__))
    d=rec.checked(rec.base(46)/'results/46D-distribution'/k.output)
    rec.put(d/'request.json',request);files=[d/'request.json']
    for n,vals in dict(**metrics,measurements=list(runs.values()),processes=pids).items():files.append(V.union(d,n,vals))
    rec.seal(d,request,files);rec.verify(d,request)
    print('D3_DISTRIBUTION',len(raw),len(pids),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    k=argparse.ArgumentParser()
    k.add_argument('phase',choices=['first','test','Zero','One','all']);k.add_argument('--seal');k.add_argument('--output')
    assert __debug__;main(k.parse_args())
