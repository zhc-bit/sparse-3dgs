"""Post-freeze DTU Pile comparisons. Run python -Bu "$R/r181_table.py" with R and PA exported.
F1/F5 source values already represent percentages. Gains are positive for improvements.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np

V = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
DEV = (24,37,40,106)
OTHER = (55,63,65,69,83,97,105,110,114,118,122)
SCANS = DEV+OTHER
TEST = [1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47]
CAMERAS = [22,25,28,4,38]
SEED,COUNT = 173180,100000
GEOM = ('keep','d2s_keep','s2d_keep','F1','F5','cap20')
VIEW = ('fg_psnr','whole_psnr','fg_L20','whole_L20')
KEYS = GEOM+VIEW
POSITIVE = {'F1','F5','fg_psnr','whole_psnr'}
INPUTS = {}


def need(check,msg):
    if not check:
        raise ValueError(str(msg))


def read(p,pin=None):
    need(p.resolve()==p and '..' not in p.parts,('unsafe input',p))
    b = p.read_bytes()
    h = hashlib.sha256(b).hexdigest()
    need(pin is None or h==pin,('source checksum mismatch',p))
    need(INPUTS.setdefault(str(p),h)==h,('source changed while reading',p))
    if p.suffix=='.json':
        return json.loads(b)
    return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))


def one(p,n,pin=None):
    data = read(p,pin)
    need(len(data)==1 and int(data[0]['scan'])==n,('scene identity or row count',p))
    return data[0]


def checked(row):
    values = {key:float(row[key]) for key in KEYS}
    need(np.isfinite(list(values.values())).all(),'nonfinite value')
    need(abs(values['keep']-(values['d2s_keep']+values['s2d_keep'])/2)<1e-8,'CD definition')
    need(0<=values['F1']<=values['F5']<=100.000001,'F1,F5 require percentage inputs')
    need(all(0<=values[k]<=20.000001 for k in ('fg_L20','whole_L20','cap20')),'L20 or cap20 out of range')
    return values


def verify_metrics(d,n,row):
    """L20 = mean of the 25 per-camera depth scores. Never substitute surface cap20 or L200."""
    view = d/f'views/scan{n}'
    pin = row.get('retained',row.get('held_sha'))
    receipt = read(view/'verified.json',pin)
    need(receipt['request']['test']==TEST,('held-out IDs',view))
    data = read(view/'metrics.csv',receipt['files']['metrics.csv'])
    need(len(data)==50,('held-out rows',view))
    for part in ('fg','whole'):
        cells = [x for x in data if x['part']==part]
        need(sorted(int(x['camera']) for x in cells)==TEST and
             all(int(x['scan'])==n for x in cells),('held-out identity',view))
        for key in ('L20','psnr'):
            label = part+'_'+key
            mean = statistics.fmean(float(x[key]) for x in cells)
            if label in row:
                need(abs(float(row[label])-mean)<1.e-7,('aggregate mismatch',view,label))
            row[label] = mean
    return receipt


def read3(pa,n,claims):
    p = pa/f'joint-{n}.csv'
    row = one(p,n,claims['items'][str(n)])
    need(row['tag']=='Pile','3-view method')
    stamp = verify_metrics(pa,n,row)
    need(stamp['request']['trial']['mesh']==row['mesh'] and
         stamp['request']['seal']==claims['request']['pin'],'three-view source')
    return checked(row),dict(joint=str(p),metrics=str(pa/f'views/scan{n}/metrics.csv'),mesh=row['mesh'])


def five_row(f,n):
    d = f.parent
    done = d/'both-done.json'
    cert = read(done) if done.exists() and f.name=='both-score.csv' else {}
    plan = read(d/'plan.json',cert.get('plan'))
    row = one(f,n,cert.get('csv'))
    need(plan['scan']==n and plan['test']==TEST and plan['cameras']==CAMERAS and
         plan['views']==plan['mesh_sources']==int(row['views'])==5 and
         plan['seed']==23 and plan['method']=='Pile' and
         plan['trial']['mesh']==row['mesh'] and Path(plan['mesh']).name=='surface_all.ply',
         ('five-view protocol',f))
    need(d.name==plan['source_pin'][:12],('source prefix',f))
    if 'model' in row:
        need(row['model']==plan['trial']['model'] and int(row['sources'])==5 and int(row['seed'])==23,
             ('field identity',f))
    return row,plan


def read5(root,n):
    folders = sorted((root/'scores').glob(f'*/scan{n}-n5/*/plan.json'))
    geo,views = [],[]
    for plan in folders:
        d = plan.parent
        if n in DEV:
            g = d/'geometry.csv'
            if g.is_file():
                geo.append(g)
            for name in ('held.csv','views-score.csv','both-score.csv'):
                if (d/name).is_file():
                    views.append(d/name)
                    break
        elif (d/'both-score.csv').is_file() and (d/'both-done.json').is_file():
            geo.append(d/'both-score.csv')
            views.append(d/'both-score.csv')
    result = []
    for g in geo:
        a,p = five_row(g,n)
        for h in views:
            b,q = five_row(h,n)
            if p['source_pin']!=q['source_pin'] or a['mesh']!=b['mesh']:
                continue
            need(p['trial']==q['trial'] and p['test']==q['test'],'cross-folder pairing')
            proof = read(g.parent/f'fixed23/scan{n}/K5/proof.json',a['proof_sha'])
            proof_row = read(g.parent/f'fixed23/scan{n}/K5/verified.json',proof['verified'])['row']
            need(proof_row['mesh']==a['mesh'] and all(abs(float(a[k])-proof_row[k])<1.e-9 for k in GEOM),
                 ('geometry proof mismatch',g))
            stamp = verify_metrics(h.parent,n,b)
            need(stamp['request']['seal']==q['source_pin'] and stamp['request']['trial']==q['trial'],
                 ('held-out proof mismatch',h))
            values = checked({**{k:a[k] for k in GEOM},**{k:b[k] for k in VIEW}})
            result.append((values,dict(geo=str(g),held=str(h),mesh=a['mesh'],pin=p['source_pin'])))
    if not result:
        return None
    need(all(x[0]==result[0][0] and x[1]['pin']==result[0][1]['pin'] for x in result),
         ('multiple distinct solutions; no best-score selection',n))
    return result[0]


def gain(t):
    return 1 if t in POSITIVE else -1


def stats(part,nums,raw):
    n = len(nums)
    idx = np.random.default_rng(SEED).integers(0,n,(COUNT,n),dtype=np.int16)
    table,leave = [],[]
    for k in KEYS:
        x,y = [np.array([raw[i][v][k] for i in nums],dtype=np.float64) for v in (3,5)]
        delta = gain(k)*(y-x)
        sample = delta[idx].mean(axis=1)
        loo = (delta.sum()-delta)/(n-1)
        q = np.quantile(sample,[.025,.05,.95,.975])
        rec = dict(split=part,n=n,metric=k,unit='%' if k in ('F1','F5') else 'dB' if 'psnr' in k else 'mm',
                   mean3=float(x.mean()),mean5=float(y.mean()),gain=float(delta.mean()),
                   gain_unit='pp' if k in ('F1','F5') else 'dB' if 'psnr' in k else 'mm',
                   lo90=float(q[1]),hi90=float(q[2]),lo95=float(q[0]),hi95=float(q[3]),
                   wins=int((delta>0).sum()),losses=int((delta<0).sum()),ties=int((delta==0).sum()),
                   min_loo=float(loo.min()),max_loo=float(loo.max()),
                   drop_for_min=nums[int(loo.argmin())],drop_for_max=nums[int(loo.argmax())])
        table.append(rec)
        leave.extend(dict(split=part,removed=i,n=n-1,metric=k,gain=float(z)) for i,z in zip(nums,loo))
        print('PAIR181',part,k,*[format(rec[t],'.7f') for t in
              ('mean3','mean5','gain','lo90','hi90','lo95','hi95')],rec['wins'],rec['losses'],rec['ties'],
              *[format(rec[t],'.7f') for t in ('min_loo','max_loo')],flush=True)
    return table,leave


def table(p,rows):
    with p.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def dump(p,obj):
    with p.open('x') as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def main():
    r = Path(os.environ['R'])
    pa = Path(os.environ['PA']).resolve(strict=True)
    need(r==V/'final-31184330' and r.resolve()==r and V in pa.parents and pa.resolve()==pa and
         Path(__file__).absolute().parent==r and __debug__,'workspace')
    d = r/'reports/R181-table'/f'snapshot-{time.time_ns()}'
    need(d.resolve()==d,'output path')
    d.mkdir(parents=True)
    print('TABLE181',d,flush=True)
    claims = read(pa/'scores.json')
    meta = claims['request']
    need(meta['arm']=='Pile' and meta['seed']==23 and meta['order']==list(SCANS) and
         meta['cameras']==TEST and meta['pin']=='552d9dbe63667d2cfe0739ff37195beae27ee27a05df82671258eea62d5f76e9',
         'old R168A reference')
    raw,files,errors = {},{},{}
    for n in SCANS:
        try:
            five = read5(r,n)
            if five is None:
                errors[n] = 'five-view result not sealed or unmatched'
                continue
            a,src = read3(pa,n,claims)
            b,ref = five
            raw[n] = {3:a,5:b}
            files[n] = {3:src,5:ref}
            print('SCAN181',n,a['keep'],b['keep'],a['keep']-b['keep'],flush=True)
        except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:
            errors[n] = repr(exc)
            print('INVALID181',n,repr(exc),flush=True)
    pairs = [dict(scan=n,metric=k,v3=raw[n][3][k],v5=raw[n][5][k],
             gain=gain(k)*(raw[n][5][k]-raw[n][3][k])) for n in raw for k in KEYS]
    summary,loo,waiting = [],[],{}
    for part,nums in [('other11',OTHER),('all15',SCANS)]:
        missing = [n for n in nums if n not in raw]
        if missing:
            waiting[part] = missing
            print('WAIT181',part,missing,flush=True)
        else:
            res,leave = stats(part,nums,raw)
            summary+=res
            loo+=leave
    outputs = {}
    for name,rows in [('paired.csv',pairs),('summary.csv',summary),('leave-one-out.csv',loo)]:
        if rows:
            table(d/name,rows)
            outputs[name]=hashlib.sha256((d/name).read_bytes()).hexdigest()
    receipt = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy=np.__version__,
        bootstrap=dict(seed=SEED,draws=COUNT,sampling='paired scenes with replacement; common draws within split',
                       quantiles=[.025,.05,.95,.975],rng='numpy.default_rng, int16'),
        geometry='keep, d2s_keep, s2d_keep and cap20 in mm; F1 and F5 in percent, gains in percentage points',
        views='25 held views per scene, foreground and whole separately; PSNR dB and L20 depth mm',
        gain='positive is better, 3-5 for errors and 5-3 for F-scores and PSNR',
        scope=dict(other11=list(OTHER),all15=list(SCANS)),verified=list(raw),inputs=INPUTS,
        pairs=files,waiting=waiting,errors=errors,outputs=outputs)
    dump(d/'receipt.json',receipt)
    print('END181',len(raw),d,hashlib.sha256((d/'receipt.json').read_bytes()).hexdigest(),flush=True)
    if waiting:
        sys.exit(2)


if __name__=='__main__':
    main()
