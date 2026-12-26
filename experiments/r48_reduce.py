"""Reduce sealed 48D tables first over 25 cameras and then over scenes.
Keep raw denominators, do not count rays or views as independent samples.
"""
import os,sys,csv,math,time
from pathlib import Path
from collections import defaultdict
from statistics import mean
from experiments import r43_record as R
import r48_report as REP
J=REP.J;ROOT=J/'results/48D'
PROGRAM=R.sha(Path(__file__).resolve())
def avg(x):return mean(list(x))
def group(rows,fields):
    acc=defaultdict(list)
    for r in rows:acc[tuple(r[k] for k in fields)].append(r)
    return {k:(dict(zip(fields,k)),v) for k,v in acc.items()}
def score(raw,keys,metrics,avgkeys=(),keepcount=(),scale=100):
    ret=[]
    for k,(item,a0) in group(raw,keys).items():
        a=[r for r in a0 if int(r['n'])>0]
        d=dict(item,nonempty=len(a),n=sum(int(r['n']) for r in a))
        for t in metrics:
            d[t]=scale*avg(float(r[t])/int(r['n']) for r in a) if a else None
        for t in avgkeys:d[t]=avg(float(r[t]) for r in a) if a else None
        for t in keepcount:d['count_'+t]=sum(int(r[t]) for r in a)
        ret.append(d)
    return ret
def across(rows,keys):
    ret=[]
    for k,(item,a0) in group(rows,keys).items():
        a=[r for r in a0 if r['nonempty']]
        d=dict(item,scenes=len(a),cameras=sum(r['nonempty'] for r in a),n=sum(r['n'] for r in a))
        for t in a0[0]:
            if t not in keys+['scan','n','nonempty']:
                d[t]=sum(r[t] for r in a) if t.startswith('count_') else avg(r[t] for r in a) if a else None
        ret.append(d)
    return ret
def one(n,d,kind):
    src=d/f'scan{n}'
    zz=REP.table(src/'depth.csv');tr=REP.table(src/'transition.csv')
    key=['scan','kind','part','tag']
    a=score(zz,key,'cover hit1 hit5 early late miss bad20'.split(),['L5','L20','L200'],['hit5','miss','bad20'])
    tkeys='right fix loss net damage20 rescue20 lost_coverage added_coverage repair_early damage_early damage_late damage_miss'.split()
    b=score(tr,[*key,'parent'],tkeys,(),tkeys)
    idx={(r['part'],r['tag'],r['camera']):r for r in zz}
    assert len(idx)==len(zz)
    for r in tr:
        m,p,v=r['part'],r['parent'],r['camera'];a0=idx[m,p,v];a1=idx[m,r['tag'],v]
        assert int(a1['hit5'])-int(a0['hit5'])==int(r['net'])
        assert int(a0['n'])==int(a1['n'])==int(r['n'])
    for r in zz:
        if r['part']=='whole':
            values=[idx['gt_'+part,r['tag'],r['camera']] for part in ('outside','hidden','unknown','single','multi')]
            assert all(sum(int(t[h]) for t in values)==int(r[h]) for h in ['n','hit5','miss','bad20'])
    if kind=='stage':
        path=REP.table(src/'path.csv')
        pathkeys=list(path[0])[4:]
        c=score(path,['scan','part'],pathkeys,(),pathkeys)
        for r in c:
            for t in pathkeys:
                if t.startswith('last_'):r['frac_'+t]=r[t]/r['end_wrong']*100 if r['end_wrong'] else 0.
        return a,b,c
    photo=REP.table(src/'photo.csv')
    for r in photo:r['tag']=r.pop('arm');r['kind']=kind
    return a,b,score(photo,key,[],['psnr','ssim'])
def main(kind,split):
    assert kind in ('stage','field','mesh') and split in ('dev','six')
    base=ROOT/kind;scan=REP.sets[split];d=J/f'reports/48D-{kind}-{split}'
    lock=ROOT/f'{kind}-{split}.json';inputs=R.read(lock)
    assert set(inputs)==set(map(str,scan))
    req=dict(program=PROGRAM,lock=R.sha(lock),kind=kind,split=split)
    summaries=[[],[],[]]
    for n in scan:
        R.match(base/f'scan{n}/verified.json',inputs[str(n)]);R.verify(base/f'scan{n}')
        for x,y in zip(summaries,one(n,base,kind)):x.extend(y)
    for name,rows in zip(('depth','transition','path' if kind=='stage' else 'photo'),summaries):
        keys=['part'] if name=='path' else ['kind','part','tag']+(['parent'] if name=='transition' else [])
        m=across(rows,keys)
        R.table(d/(name+'.csv'),rows);R.table(d/(name+'-mean.csv'),m)
        if name=='path':
            for r in rows+m:
                if r['part']!='whole':continue
                print('PATH',r.get('scan','ALL'),*[round(r[t],3) for t in ('end_wrong','never_correct','frac_last_raw','frac_last_center','frac_last_motion','frac_last_solve','frac_last_fitted')])
        if name=='depth':
            for r in m:
                if r['part']!='whole':continue
                print('DEP',r['tag'],*[round(r[t],5) for t in ('hit5','miss','bad20','L5','L20','L200')])
        if name=='transition':
            for r in m:
                if (r['part']=='whole' and (kind=='stage' or r['tag']=='111')) or (r['part'] in ('gt_single','gt_multi') and r['parent'] in ('000','011','101','110') and r['tag']=='111'):
                    print('TR',r['part'],r['parent'],r['tag'],r['n'],*[round(r[t],4) for t in ('fix','loss','net','damage20','lost_coverage','added_coverage')])
            for r in rows:
                if r['part']=='whole' and int(r['scan']) in (83,106) and r['tag'] in ('111','fitted'):
                    print('FOCUS',r['scan'],r['parent'],*[round(r[t],4) for t in ('net','loss','damage20','damage_early','damage_late','damage_miss')])
    R.seal(d,req,sorted(d.glob('*.csv')));R.verify(d);print('REPORT',kind,split,R.sha(d/'verified.json'),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
