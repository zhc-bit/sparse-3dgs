"""Aggregate the fixed native meshes scored by DP-GS. Partial runs do not get means."""
import csv
import json
import os
import time
from pathlib import Path
from statistics import mean
from r183_dpgs import SCENES, ROOTS, sha, need, load, save


def collect(x, m, s):
    tag = m+'-'+s
    recs = list((x/'out'/m/s).glob('eval-*/receipt.json'))
    if not recs:
        return None
    need(len(recs)==1, 'ambiguous '+tag)
    receipt, = recs
    d = receipt.parent
    lines = (x/(tag+'.log')).read_text().splitlines()
    line, = [z for z in lines if z.startswith('R183_SCORE ')]
    need((x/(tag+'.exit')).read_text().strip()=='0' and line.split()[-2]==str(receipt),tag)
    obj = load(receipt, line.split()[-1])
    need(obj['method']==m and obj['scene']==s and obj['tau_m']==SCENES[s][1], tag)
    need(obj['converted']['roundtrip_max_error']==0.0,'nonzero readback error')
    sha(d/'result.csv', obj['result_sha256'])
    sha(d/'run.log', obj['log_sha256'])
    sha(Path(obj['mesh']), obj['seal']['mesh_sha256'])
    sha(Path(obj['source'])/'alignment.json', obj['alignment_sha256'])
    with (d/'result.csv').open() as f:
        nums, = list(csv.DictReader(f))
    p,r,h = [float(nums[k]) for k in ('precision','recall','fscore')]
    need([p,r,h]==[obj[k] for k in ('precision','recall','f1')] and
         p+r>0 and abs(2*p*r/(p+r)-h)<1.e-12,'wrong PRF')
    prior = Path(obj['source'])/'result.json'
    diff = ''
    if prior.is_file():
        diff = 100*(h-load(prior)['f1'])
    row = dict(method=m,scene=s,mm=obj['tau_m']*1000,precision=p,recall=r,f1=h,
               diff_pp_vs_r182=diff,vertices=obj['converted']['vertices'],faces=obj['converted']['faces'],
               input_sha256=obj['seal']['input_sha256'],gt_sha256=obj['truth_sha256'][s+'.ply'],
               receipt=str(receipt),receipt_sha256=sha(receipt))
    comparison = [obj['truth_sha256'],obj['seal']['input_sha256'],obj['original_to_official_colmap'],
                  obj['upstream'],obj['driver_sha256'],obj['numpy'],obj['python'],obj['tau_m']]
    return row, comparison


def main():
    root = Path(os.environ['R'])
    x = root/'protocol183'
    need(x.resolve()==x and root.parent in ROOTS,'workspace')
    methods = ['Pile','MAtCha'] if root.parent==ROOTS[0] else ['FatesGS']
    rows,summaries = [],{}
    for s in SCENES:
        ref = None
        for m in methods:
            data = collect(x,m,s)
            if data is None:
                continue
            row,key = data
            if ref is not None:
                need(key==ref,'input, transform, GT or software differs for '+s)
            ref = key
            rows.append(row)
            print('SCENE183',m,s,*['%.7f'%(100*row[k]) for k in ('precision','recall','f1')],
                  'delta_pp',row['diff_pp_vs_r182'])
    for m in methods:
        v = [r['f1'] for r in rows if r['method']==m]
        if len(v)==len(SCENES):
            summaries[m] = mean(v)
            print('MEAN183',m,'%.9f'%mean(v),'%.6f%%'%(100*mean(v)))
        else:
            print('PENDING183',m,len(v))
    if len(summaries)==2:
        v = {m:{r['scene']:r['f1'] for r in rows if r['method']==m} for m in methods}
        gains = [100*(v['Pile'][s]-v['MAtCha'][s]) for s in SCENES]
        print('PILE_MINUS_MATCHA_PP',*gains,'mean',mean(gains))
    out = x/'tables'/('snapshot-%d'%time.time_ns())
    out.mkdir(parents=True)
    if rows:
        with (out/'metrics.csv').open('x',newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    save(out/'summary.json',dict(means=summaries,rows=rows,script=sha(Path(__file__).absolute())))
    print('TABLE183',out,sha(out/'summary.json'))


if __name__=='__main__':
    main()
