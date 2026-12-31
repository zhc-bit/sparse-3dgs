"""R186/189 full Pile timing audit. Python 3.9+, standard library only.

$MP -Bu "$R/r186_perf.py"                    # collect paSCAN-N, pnSCENE-N, bSCENE
$MP -Bu "$R/r186_perf.py" --log "$R/r186/bTruck.log"
Use --attempt DIR for a receipt without a log. Never count a resumed partial
attempt as a complete timed build. No scoring, training changes or model copies.
"""
import argparse
import ast
import csv
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics as stats
import sys
import time

BASE = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
R = BASE/'final-31184330'
SCENES = ('Barn','Caterpillar','Ignatius','Truck')
DEV = ('24','37','40','106')
GIB = 1 << 30
DTU = re.compile(r'out/R177/scan(\d+)-n(3|5|10)/(nearest|information)/attempt-\d+')
TNT = re.compile(r'out/R(182|185|189)(?:-Pile)?/('+'|'.join(SCENES)+r')/attempt-\d+')
DONE = re.compile(r'\bDONE(181|182|185|189)\s+(?:(\w+)\s+)?(/\S+)\s+([a-f0-9]{64})\s+(\S+)\s+(\{[^{}]*\})')
START = re.compile(r'\bATTEMPT(?:182|185|189)?\s+(/\S+)')
STAGE = re.compile(r'\bSTAGE(?:182|185|189)?\s+(\w+)\s+([\d.]+)\s*(.*)')
STEPS = ('weights','front','motion','measure_and_solve','checkpoint','optics','appearance_mesh','verified')
LABELS = ('through_weights_s','front_s','motion_s','measure_s','checkpoint_s','optics_s','appearance_mesh_s','verify_s')
METRICS = ('seconds','wall_s','allocated_gib','reported_gib','reserved_gib','rss_gib',
           'da3_gib','mesh_s','post_s','inputs_s','engine_s','weights_s',
           'post_weights_to_mesh_s','post_weights_to_finish_s','appearance_s','opt_and_fit_s') + LABELS


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def safe(path):
    p = Path(path).absolute()
    need(R in p.parents and p == p.resolve() and '..' not in p.parts,('path',p))
    return p


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check_bytes(p,digest):
    data = safe(p).read_bytes()
    need(sha(data)==digest,('SHA-256 mismatch',p))
    return data


def identity(d):
    s = safe(d).relative_to(R).as_posix()
    m = DTU.fullmatch(s)
    if m:
        return 'DTU',m[1],int(m[2]),m[3],'181'
    m = TNT.fullmatch(s)
    need(m,('unknown attempt',s))
    return 'TNT',m[2],{'182':10,'185':5,'189':20}[m[1]],'nearest' if m[1]=='185' else 'nearest-cycle',m[1]


def side(log,dtumatch):
    if log is None:
        return None,None
    status,times = (safe(log.with_suffix(ext)) for ext in ('.exit','.t'))
    code = int(status.read_text().strip()) if status.is_file() else None
    if not times.is_file() or (code!=0 and not (code is None and dtumatch)):
        return code,None
    # A pre-run nvidia-smi sample is recorded between the two date lines on DTU.
    stamps = [v.strip() for v in times.read_text().splitlines()
              if re.fullmatch(r'[0-9]{10}\.[0-9]+',v.strip())]
    if len(stamps)!=2:
        return code,None
    elapsed = float(Decimal(stamps[1])-Decimal(stamps[0]))
    need(math.isfinite(elapsed) and elapsed>0,'invalid wall clock')
    return code,elapsed


def logs(log):
    raw = safe(log).read_bytes()
    current = None
    records = {}
    for line in raw.decode('utf-8','replace').splitlines():
        a,b,c = START.search(line),DONE.search(line),STAGE.search(line)
        if a:
            current = Path(a[1])
            records.setdefault(current,dict(stages={},log_sha=sha(raw)))
        if c and current is not None:
            row = records[current]
            row['stages'][c[1]] = float(c[2])
            if c[1]=='front':
                peak = re.search(r"""['"]peak['"]\s*:\s*(\d+)""",c[3])
                if peak:
                    row['front_peak'] = int(peak[1])
        if b:
            dest = Path(b[3])
            row = records.setdefault(dest,dict(stages={},log_sha=sha(raw)))
            row.update(round=b[1],scene=b[2],pin=b[4],seconds=float(b[5]),peaks=ast.literal_eval(b[6]))
            current = None
    need(records,'no ATTEMPT or DONE record')
    return records


def measure(d,row,log,single):
    dataset,scene,n,strategy,rev = identity(d)
    need(row.get('round',rev)==rev and row.get('scene') in (None,scene),'wrong DONE')
    code,wall = side(log,dataset=='DTU' and 'pin' in row and safe(d/'complete.json').is_file()) if single else (None,None)
    need(code in (0,None),('exit',code))
    pin = row.get('pin')
    receipt = safe(d/'complete.json')
    stages = row.get('stages',{})
    da3 = row.get('front_peak',0)
    device,mesh,seen,peak_samples = 'unrecorded',None,0,0
    if log:
        if log.name.startswith('pa'):
            need(log.stem==f'pa{scene}-{n}' and dataset=='DTU','DTU log name mismatch')
        elif log.name.startswith('pn'):
            need(log.stem==f'pn{scene}-{n}' and dataset=='TNT' and n in (5,10),'TNT log name mismatch')
        elif log.name.startswith('b') and dataset=='TNT':
            need(log.stem=='b'+scene and n==20,'TNT20 log name mismatch')
        if dataset=='TNT' and (log.name.startswith('b') or log.name.startswith('pn')):
            need(code==0,'missing zero exit status')
        need(pin,'awaiting DONE')
    times = {}
    if receipt.is_file():
        payload = receipt.read_bytes()
        need(pin is None or pin==sha(payload),'DONE / complete.json digest disagreement')
        label = 'receipt_sha' if pin else 'receipt_unpaired'
        pin = sha(payload)
        p = json.loads(payload)
        c = p['config']
        need(not p.get('parents') and not any(k.startswith('resumed_') for k in stages),'resumed build')
        need(c['N']==c['sources']==n and c['optics']=='Pile' and c['steps']==60*n
             and c['fit']==[48,24] and p['points']==n*672*504 and p['proof']['fit']['steps']==24
             and len(p['proof']['fit']['cameras'])==n and str(c.get('scene',c['scan']))==scene,
             'incomplete or inconsistent Pile configuration')
        if dataset=='DTU':
            need(c['strategy']==strategy,'DTU strategy')
        strategy = c['strategy']
        peaks,seconds,device = p['peaks'],float(p['seconds']),p['device']
        if 'peaks' in row:
            need(peaks==row['peaks'] and abs(seconds-row['seconds'])<1.e-5,'DONE numbers disagree')
        times = p['proof']['times']
        mesh = times['mesh']
        files = p['files']
        if 'events.jsonl' in files and safe(d/'events.jsonl').is_file():
            events = [json.loads(x) for x in check_bytes(d/'events.jsonl',files['events.jsonl']).splitlines() if x]
            need(events and events[-1]['stage']=='finish' and not any(
                x['stage'].startswith('resumed_') for x in events),'partial or resumed events')
            stages = {x['stage']:float(x['elapsed']) for x in events}
            seen = max(int(x.get('allocated',0)) for x in events)
            for x in events:
                if x['stage']=='front':
                    da3 = max(da3,int((x.get('detail') or {}).get('peak',0)))
        if 'sensors.csv' in files and safe(d/'sensors.csv').is_file():
            data = check_bytes(d/'sensors.csv',files['sensors.csv']).decode('utf-8-sig')
            samples = [int(i['peak']) for i in csv.DictReader(data.splitlines())]
            peak_samples = len(samples)
            da3 = max([da3]+samples)
    else:
        need(pin and 'seconds' in row and 'peaks' in row,'no complete.json or DONE')
        need(not any(k.startswith('resumed_') for k in stages),'resumed log')
        peaks,seconds,label = row['peaks'],row['seconds'],'log_only'
    need(math.isfinite(seconds) and seconds>0 and 0<peaks['allocated']<=peaks['reserved'],'invalid timing or peak')
    acc = max(peaks['allocated'],da3,seen)
    record = dict(dataset=dataset,scene=scene,views=n,strategy=strategy,round=rev,device=device,
                  evidence=label,seconds=seconds,wall_s=wall,exit=code,
                  allocated_gib=acc/GIB,reported_gib=peaks['allocated']/GIB,
                  allocated_bytes=acc,reported_bytes=peaks['allocated'],
                  reserved_gib=peaks['reserved']/GIB,rss_gib=peaks['rss_kib']/2**20,
                  da3_gib=da3/GIB if da3 else None,da3_samples=peak_samples,mesh_s=mesh,
                  complete_sha=pin,attempt=str(d),log=str(log) if log else '',log_sha=row.get('log_sha'))
    prev = 0.
    for step,label in zip(STEPS,LABELS):
        point = stages.get(step)
        record[label] = round(point-prev,9) if point is not None and prev is not None else None
        prev = point
    record['post_s'] = seconds-prev if prev is not None else None
    def gap(first,last):
        if first in stages and last in stages:
            need(stages[last]+.001>=stages[first],('stage order',first,last))
            return max(0.,stages[last]-stages[first])
    if dataset=='DTU':
        record.update(inputs_s=gap('setup','input'),engine_s=stages.get('setup'),
                      weights_s=gap('input','weights'))
    else:
        record.update(inputs_s=stages.get('input'),engine_s=gap('input','setup'),
                      weights_s=gap('setup','weights'))
    record.update(post_weights_to_mesh_s=gap('weights','appearance_mesh'),
                  post_weights_to_finish_s=gap('weights','finish'),
                  appearance_s=times.get('fit'),
                  opt_and_fit_s=times['operators']+times['fit'] if times else None)
    return record


def summarize(rows):
    groups = {}
    keys = ('dataset','views','strategy','device','evidence')
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for key,items in sorted(groups.items()):
        target = DEV if key[0]=='DTU' else SCENES
        scene_ids = sorted(set(r['scene'] for r in items))
        group = dict(zip(keys,key))
        group.update(builds=len(items),scenes=len(scene_ids),names=scene_ids,
                     exact_four=set(scene_ids)==set(target),missing=sorted(set(target)-set(scene_ids)))
        for name in METRICS:
            x = [r[name] for r in items if r.get(name) is not None]
            v = [[r[name] for r in items if r['scene']==s and r.get(name) is not None] for s in scene_ids]
            means = [stats.mean(t) for t in v if t]
            # Means weight each scene once; maxima include all repetitions.
            group[name] = dict(n=len(x),scenes=len(means),mean=stats.mean(means) if means else None,
                               sd=stats.stdev(means) if len(means)>1 else None,
                               median=stats.median(means) if means else None,
                               min=min(x) if x else None,max=max(x) if x else None)
        yield group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log',type=Path,nargs='+')
    parser.add_argument('--attempt',type=Path,nargs='+')
    a = parser.parse_args()
    need(Path(os.environ['V'])==BASE and Path(os.environ['R'])==R and R.resolve()==R and
         safe(__file__).parent==R,'workspace')
    home = safe(R/'r186')
    home.mkdir(exist_ok=True)
    selected = set(a.log or [])
    if not selected and not a.attempt:
        selected = {home/f'pa{s}-{n}.log' for n in (3,5) for s in DEV} | {home/f'b{s}.log' for s in SCENES}
        selected.update(home/f'pn{s}-{n}.log' for n in (5,10) for s in SCENES)
    candidates,skips = {},[]
    for log in sorted(selected):
        try:
            data = logs(log)
            for d,row in data.items():
                if d not in candidates or ('pin' in row and 'pin' not in candidates[d][0]):
                    candidates[d] = (row,log,len(data)==1)
        except Exception as err:
            skips.append([str(log),str(err)])
    for d in a.attempt or []:
        candidates.setdefault(d,({},None,True))
    rows = []
    for d,args in sorted(candidates.items()):
        try:
            row = measure(d,*args)
            rows.append(row)
            print('OBS186',row['dataset'],row['scene'],row['views'],row['evidence'],
                  row['seconds'],row['wall_s'],row['allocated_gib'],row['reported_gib'],flush=True)
        except Exception as err:
            skips.append([str(d),str(err)])
    summary = list(summarize(rows))
    out = safe(home/f'perf-{time.time_ns()}')
    out.mkdir()
    def table(name,data):
        with (out/name).open('x',newline='') as s:
            if data:
                f = csv.DictWriter(s,fieldnames=list(data[0]))
                f.writeheader()
                f.writerows(data)
    table('per_scene.csv',rows)
    flat = [{**{k:v for k,v in g.items() if k not in METRICS},
             **{f'{k}_{p}':v for k in METRICS for p,v in g[k].items()}} for g in summary]
    table('groups.csv',flat)
    for g in summary:
        print('GROUP186',g['dataset'],g['views'],g['strategy'],g['device'],g['evidence'],g['names'],
              'n',g['builds'],'seconds',g['seconds']['mean'],'sd',g['seconds']['sd'],
              'wall_s',g['wall_s']['mean'],'nwall',g['wall_s']['scenes'],
              'GiB_mean_max',g['allocated_gib']['mean'],g['allocated_gib']['max'],flush=True)
        print('PARTS186',g['dataset'],g['views'],{k:round(g[k]['mean'],4) for k in (
              'inputs_s','engine_s','weights_s','front_s','motion_s','measure_s','checkpoint_s',
              'optics_s','appearance_mesh_s','mesh_s','post_weights_to_mesh_s','post_weights_to_finish_s')
              if g[k]['mean'] is not None},flush=True)
    for skipped in skips:
        print('SKIP186',*skipped,flush=True)
    policy = dict(seconds='driver start to result hashes; excludes external evaluation and video',
                  wall_s='two stamps and exit=0 for one attempt; DTU also accepts a missing exit with DONE (exit=null)',
                  allocated_gib='max of PyTorch allocated, DA3 recorded peaks and event allocation snapshots; not nvidia-smi',
                  reported_gib='complete.peaks.allocated since last reset; DA3 uses internal peak resets',
                  reserved_gib='reported peak reserved since last reset',
                  evidence='groups separate DONE only, receipt only and SHA256 receipt matching DONE',
                  means='scene-balanced after averaging identical scene repeats; SD across scene means',
                  note='through_weights includes setup, input and model loading; appearance_mesh contains mesh_s; post includes hashes',
                  weights_s='DTU input to weights; TNT setup to weights. Includes setup of weights and bookkeeping.',
                  post_weights_to_mesh_s='weights ready through appearance_mesh; excludes world-frame transform and final validation; not a resident-process benchmark',
                  post_weights_to_finish_s='weights ready to final verification including TNT world transform but excluding final file hashing')
    p = dict(driver=sha(Path(__file__).read_bytes()),policy=policy,groups=summary,rows=rows,skipped=skips)
    with (out/'summary.json').open('x') as f:
        json.dump(p,f,sort_keys=True,indent=2,allow_nan=False)
    print('DONE186_PERF',out,sha((out/'summary.json').read_bytes()),flush=True)
    if not rows:
        sys.exit(2)


if __name__=='__main__':
    main()

