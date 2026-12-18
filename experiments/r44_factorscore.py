"""D2e locked factorial readout and attrition diagnostics, never called by a matcher."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from . import r44_tiltscore as D, r44_photopair as F, r44_factorjob as J
from . import r44_deeper as C, r44_window as W, r44_stereo as M, r44_stereoscore as E, r44_tilt as T
from .r44_photopair import LEVELS

def lock(root,h):
    assert M.sha(root)==h
    return json.loads(root.read_bytes())

def prepare(d,light,job,hl,hi,hfit,hcheck):
    assert D.PINS==J.PINS==tuple(M.sha(Path(m.__file__)) for m in (M,W,C))
    book=lock(d/'readout-run1.json',hl);extra=lock(light/'images.json',hi)
    assert extra['previous']==hl and extra['program']==M.sha(Path(F.__file__))
    first=lock(job/'fit.json',hfit);last=lock(job/'check.json',hcheck)
    assert first['job']==last['job']==M.sha(Path(J.__file__))
    assert first['phase']=='fit' and last['phase']=='check' and last['prior']==hfit
    assert tuple(first['cases'])==tuple(last['cases'])==LEVELS[1:-1]
    result={};where={}
    for k,v in [('000','clean'),('111','shift')]:
        where[k]=d/(v+'-run1');result[k]=D.locked(where[k],book['receipts'][v])
    for k in LEVELS[1:-1]:
        where[k]=job/k
        refs=last['cases'][k]
        assert {x:refs[x] for x in refs if x.endswith('-fit')}==first['cases'][k]
        result[k]=D.locked(job/k,refs)
        assert set(extra['cases'])==set(result[k]['a-fit']['cases'])
        for uuid,vals in extra['cases'].items():
            assert vals['shift'] in result['111']['a-fit']['cases']
            for role in ['donor','check']:
                h=vals['files'][k][role]
                assert h==M.sha(light/k/role/(uuid+'.npz'))==result[k]['a-check']['cases'][uuid][role]
                if role=='donor':assert h==result[k]['a-fit']['cases'][uuid]['donor']
    print('FACTOR_LOCKED',len(result),flush=True)
    truth={k:D.data(d/v,result[k],book['inputs'][v]) for k,v in [('000','clean'),('111','shift')]}
    return where,truth,extra

def attrition(path,k,row,cfg):
    f=row['case']+'.npz'
    fit=C.read(path/'b-fit'/f);check=C.read(path/'b-check'/f);final=C.read(path/'c-check'/f)
    valid=T.box(M.X,M.Y,cfg)[0];z=T.target_z(M.X,M.Y,cfg);prior=fit['assignment'][-1]
    choose=lambda a:W.select(a,prior[None])[0]
    right=valid&(abs(fit['z']-z)<=5);grid=valid&(abs(fit['grid']-z)<=5)
    at=choose(right)&(prior>=0);sel=choose(fit['z'])
    chain=[right.any(0),(right&fit['box']).any(0),(right&fit['m']).any(0),at,
           at&check['accept'][-2],at&check['accept'][-1],at&final['accept'][2],at&final['accept'][3]]
    for before,after in zip(chain,chain[1:]):assert not np.any(after&~before)
    stat={name:int(m.sum()) for name,m in zip(
        ['any_best','box','quality','selected','approved','neighbors','background','connected'],chain)}
    assert stat['connected']==row['hit5'] and int(valid.sum())==row['target']
    # Additional one-at-a-time views. These are diagnostics, not legal decision rules.
    pre=fit['box'][3:]&right[3:];loss=pre&(fit['cost'][3:]<=.32)
    unique=loss&(fit['margin'][3:]>=.035);contrast=unique&(fit['extra'][3:]<5)&(fit['texture'][3:]>=.15)
    assert np.array_equal(contrast,right[3:]&fit['m'][3:])
    low={'low_'+name:int(x.any(0).sum()) for name,x in zip(['box','cost','gap','texture'],(pre,loss,unique,contrast))}
    pred=final['accept'][3];dif=choose(grid)
    assert int((dif&pred).sum())==row['grid_hit5']
    return dict(subset=k,**{q:row[q] for q in ['pair','g','t','level','seed','target']},**stat,**low,
        grid_any=int(grid.any(0).sum()),grid_gain=int((pred&at&~dif).sum()),grid_loss=int((pred&~at&dif).sum()),
        supported_other=int(((right&check['ok']).any(0)&~chain[4]).sum()),
        rich_only=int((right[:3]&fit['m'][:3]).any(0).sum()),
        weak_only=int((right[3:]&fit['m'][3:]).any(0).sum()),
        exact_z_any=int((valid&(abs(fit['z']-z)<=1)).any(0).sum()))

def group(x):
    yield 'all'
    yield 'texture_'+x['t']
    yield 'shape_'+x['g']
    yield 'both_'+x['g']+'_'+x['t']
    yield 'seed_'+str(x['seed'])
    yield 'level_'+str(x['level'])
def aggregate(rows,chain):
    stat=[]
    fields=[k for k in chain[0] if k not in ('pair','g','t','level','seed','subset')]
    for groupname in sorted({q for x in chain for q in group(x)}):
        for k in LEVELS:
            sub=[x for x in rows if x['subset']==k and groupname in group(x) and x['arm']=='Joint']
            diag=[x for x in chain if x['subset']==k and groupname in group(x)]
            yes=[x for x in sub if x['present']];no=[x for x in sub if not x['present']]
            assert len(yes)==len(no)==len(diag)>0
            metric={f:sum(x[f] for x in yes) for f in ('correct','wrong_case','miss','emit','hit1','hit5','false','grid_hit1','grid_hit5')}
            assert metric['correct']+metric['wrong_case']+metric['miss']==len(yes)
            stat.append(dict(group=groupname,subset=k,pairs=len(yes),**metric,
                             empty_emit=sum(x['emit'] for x in no),empty_n=sum(x['n'] for x in no),
                             **{f:sum(x[f] for x in diag) for f in fields}))
    effects=[]
    for name in sorted({x['group'] for x in stat}):
        z={x['subset']:x for x in stat if x['group']==name}
        for j,factor in enumerate(('gain','bias','noise')):
            comparisons=[(k,k[:j]+'1'+k[j+1:]) for k in LEVELS if k[j]=='0']
            for metric in ['correct','wrong_case','empty_emit','hit1','hit5','approved','selected','quality','any_best']:
                change=[z[b][metric]-z[a][metric] for a,b in comparisons]
                effects.append(dict(group=name,factor=factor,endpoint=metric,pairs=z['000']['pairs'],
                    mean=sum(change)/len(change),contrasts=' '.join(a+'_'+b for a,b in comparisons),
                    **{'change'+str(i):v for i,v in enumerate(change)}))
    return stat,effects
def main():
    p=argparse.ArgumentParser()
    for key in ('data','light','jobs','out'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('prior','images','fits','checks','reference'):p.add_argument('--'+key,required=True)
    a=p.parse_args();d=M.ensure(a.data.resolve());out=M.ensure(a.out.resolve(),False)
    where,truth,extra=prepare(d,M.ensure(a.light.resolve()),M.ensure(a.jobs.resolve()),a.prior,a.images,a.fits,a.checks)
    original=d/'metrics-run1';prior=lock(original/'sealed.json',a.reference)
    assert prior['protocol']==a.prior and prior['files']['samples.csv']==M.sha(original/'samples.csv')
    with (original/'samples.csv').open(encoding='utf8') as f:
        old={(x['subset'],x['case'],x['arm']):x for x in csv.DictReader(f)}
    assert len(old)==960
    rows=[];chain=[]
    for k in LEVELS:
        ref='111' if k=='111' else '000';src=d/('shift' if ref=='111' else 'clean')
        raw=D.score(src,where[k],truth[ref])
        for x in raw:
            if k in ('000','111'):
                earlier=old[(x['subset'],x['case'],x['arm'])]
                assert all(str(x[t])==earlier[t] for t in ['n','emit','correct','hit1','hit5','grid_hit5','off_extent','at_other_z'])
            x['subset']=k;x.pop('other',None)
            if x['arm']=='Joint' and x['present']:
                with np.load(src/'truth'/(x['case']+'.npz'),allow_pickle=False) as f:
                    chain.append(attrition(where[k],k,x,f['cfg']))
        rows.extend(raw)
    assert len(chain)==384 and len(rows)==3840
    ix={(x['subset'],x['pair']):x for x in rows if x['arm']=='Joint' and x['present']}
    for pair in range(48):
        u=ix['000',pair]
        for k in LEVELS:
            v=ix[k,pair]
            assert all(u[f]==v[f] for f in ('pair','g','t','level','seed','target','opportunity'))
            assert (u['case'] if k!='111' else extra['cases'][u['case']]['shift'])==v['case']
    stats,effects=aggregate(rows,chain)
    out.mkdir(parents=True);files={}
    for name,x in [('cases',rows),('stages',chain),('totals',stats),('effects',effects)]:
        dest=out/(name+'.csv');E.write(dest,x);files[dest.name]=M.sha(dest)
    for x in stats:
        if x['group'] in ('all','shape_thin','texture_weak'):
            print('LIGHT44',*(x[f] for f in ('group','subset','correct','wrong_case','empty_emit','hit5','quality','selected','approved')))
    M.put(out/'sealed.json',dict(program=M.sha(Path(__file__)),prior=a.prior,reference=a.reference,images=a.images,
       fit=a.fits,check=a.checks,files=files))
    print('LIGHT_END44',len(rows),len(chain),M.sha(out/'sealed.json'))
if __name__=='__main__':main()
