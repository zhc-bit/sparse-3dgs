"""Exploratory, post hoc analysis of the native TensorBoard traces.
Examples: python -Bu r173_windows.py --official 24 37 40 55 63 65 69 83 --d0
Uses the pinned loss reader to re-establish source provenance and CRCs.
No training, smoothing or change to DP-GS. Rows are not independent samples.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import time

HERE = Path(__file__).absolute()
EVENTS = "64f5028fff84e12ed86a280c049f0dc51e8c3b8f08032cc911864d0a3d34514c"
SCANS = (24,37,40,55,63,65,69,83,97,105,106,110,114,118,122)
D0 = (122,65,83,110,40)
MED = statistics.median


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def path(parent, p):
    need(p.is_absolute() and parent in p.parents and not p.is_symlink() and p.resolve()==p,p)
    return p


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def capture(j, ev, arm, scans, out):
    argv=[sys.executable,'-Bu',str(ev),'--arms',arm,'--scans',*map(str,scans),'--strict']
    log=out/f'{arm}.log'
    with log.open('xb') as f:
        subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,check=True)
    first=log.read_text().splitlines()[0].split(' ',1)
    need(len(first)==2 and first[0]=='EVENTS','report location')
    d=path(j/'out/R173/events',Path(first[1]))
    index=path(d,d/'index.json')
    r=load(index)
    need(r['root']==str(j) and r['script']==EVENTS and r['arms']==[arm] and r['scans']==scans
         and r['totals']=={'audited':len(scans)},'full event coverage')
    for n in scans:
        ref=r['reports'][str(n)]
        item=path(d,d/f'scan{n}.json')
        need(ref['file']==item.name and sha(item)==ref['sha256'],'event report')
        metadata=load(item)['arms'][arm]
        data=path(d,d/f'scan{n}-{arm}.f32le')
        desc=metadata['binary']
        buf=data.read_bytes()
        need(metadata['status']=='audited' and data.name==desc['file'] and len(buf)==desc['bytes']==80000
             and hashlib.sha256(buf).hexdigest()==desc['sha256'],'trace digest')
        vals=struct.unpack('<20000f',buf)
        yield n,dict(path=str(index),index=sha(index),raw=desc),vals[:10000],vals[10000:]


def windowed(x,t):
    # t is the last displayed step before an edit. 0-based x[t] is step t+1.
    base=MED(x[t-30:t])
    need(base>0,'zero reference median')
    return dict(before=base, last=x[t-1], one=x[t], two=x[t+1], three=x[t+2],
                max3=max(x[t:t+3]), median3=MED(x[t:t+3]),
                ratio=max(x[t:t+3])/base, median_ratio=MED(x[t:t+3])/base,
                max20=max(x[t:t+20]), median20=MED(x[t:t+20]))


def summarize(rows):
    if not rows:
        return dict(count=0)
    return dict(count=len(rows), median_peak_ratio=MED(r['ratio'] for r in rows),
                median_ratio=MED(r['median_ratio'] for r in rows),
                peak_ratio=max(r['ratio'] for r in rows),
                max3=max(r['max3'] for r in rows), at_least_10x=sum(r['ratio']>=10 for r in rows),
                at_least_30x=sum(r['ratio']>=30 for r in rows))


def analyze(arm,n,x,loss):
    need(len(x)==len(loss)==10000 and all(math.isfinite(v) and v>=0 for v in x),'L1 data')
    failures=[k for k,z in enumerate(loss,1) if not math.isfinite(z)]
    rows=[]
    for t in range(3100,10000,100):
        for lag in (0,30,60):
            k=t+lag
            row=dict(arm=arm,scan=n,block=t,offset=lag,prop=t>=4000,
                     clean3=not failures or k+3<failures[0],clean20=not failures or k+20<failures[0],
                     **windowed(x,k))
            rows.append(row)
    primary=[r for r in rows if r['prop'] and r['clean3']]
    groups={str(lag):summarize([r for r in primary if r['offset']==lag]) for lag in (0,30,60)}
    events=[]
    for i in failures:
        t=(i-1)//100*100
        item=dict(step=i,offset=i-t,kind=str(loss[i-1]),L1=x[i-1],
                  earlier_total=loss[i-2] if i>1 and math.isfinite(loss[i-2]) else None,
                  next_total=loss[i] if i<len(x) and math.isfinite(loss[i]) else None)
        if t>=3100:
            # Never condition the primary precursor measurement on any step at or after i.
            prior=x[t:i-1]
            base=MED(x[t-30:t])
            item.update(boundary=t,pre=base,pre_fault_count=len(prior),
                        last=x[t-1],first_before=prior[0] if prior else None,
                        peak_before=max(prior,default=None),peak_at=t+1+prior.index(max(prior)) if prior else None,
                        ratio_before=max(prior)/base if prior else None,
                        previous_failure=next((j for j in reversed(failures) if j<i),None),
                        at_least_10x=[t+1+k for k,v in enumerate(prior) if v>=10*base])
        events.append(item)
    return dict(arm=arm,scan=n,groups=groups,events=events),rows


def write_csv(out,rows):
    with out.open('x',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official',type=int,nargs='+',choices=SCANS)
    parser.add_argument('--d0',action='store_true')
    parser.add_argument('--d1',type=int,nargs='+',choices=D0)
    a=parser.parse_args()
    v,j,ev=(Path(os.environ[k]) for k in ('V','J','EV'))
    need(__debug__ and v.name=='VRLab' and Path('/XYAIFS00/HOME') in v.parents
         and j.parent==v and j.resolve(strict=True)==j and path(j,HERE).is_file() and
         sha(path(j,ev))==EVENTS,'root or code')
    out=path(j,j/'out/R173/windows'/str(time.time_ns()))
    out.mkdir(parents=True)
    print('WINDOWS',out,flush=True)
    results=[]; rows=[]
    for arm,scans in [('D0',list(D0) if a.d0 else []),('official',a.official),('D1',a.d1)]:
        if not scans:
            continue
        need(len(scans)==len(set(scans)),'duplicate')
        for n,proof,x,loss in capture(j,ev,arm,scans,out):
            record,seq=analyze(arm,n,x,loss)
            results.append(dict(record,proof=proof))
            rows.extend(seq)
            for f in record['events']:
                print('BAD',arm,n,f['step'],f['offset'],*[round(f[k],7) if f.get(k)!=None else '-' for k in
                      ('pre','last','first_before','peak_before','peak_at','ratio_before')],flush=True)
    need(results,'no runs selected')
    write_csv(out/'windows.csv',rows)
    groups={}
    for arm in ('D0','official','D1'):
        runs=[r for r in results if r['arm']==arm]
        if not runs:
            continue
        for phase in (True,False):
            group={}
            for lag in (0,30,60):
                data=[r for r in rows if r['arm']==arm and r['prop']==phase and r['clean3'] and r['offset']==lag]
                stats=summarize(data)
                group[lag]=stats
                if stats['count']:
                    print(arm,'post4000' if phase else 'prior',lag,'n',stats['count'],'ratio',
                          round(stats['median_peak_ratio'],3),'med',round(stats['median_ratio'],3),
                          '10x',stats['at_least_10x'],'30x',stats['at_least_30x'],flush=True)
            groups[f'{arm}-{phase}']=group
    report=dict(code=sha(HERE),request=sys.argv,reader=EVENTS,runs=results,groups=groups,
           notes=['Post hoc, descriptive. Each offset is a within-trajectory diagnostic, not an independent replicate.',
                  'Ratio = max L1 over next 3 steps / previous 30-step L1 median. Controls offset by 30 or 60.',
                  'Group summaries exclude any triple that contains or follows the first nonfinite total loss.',
                  'Before-event max is strictly pre-event. A later failure is not independent of the earlier one.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/'manifest.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir()},indent=2))
    print('SAVED',len(results),len(rows),sha(out/'manifest.json'))


if __name__=='__main__':
    main()
