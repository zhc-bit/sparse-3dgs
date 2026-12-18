"""D2d: score alternate cameras on fixed world coordinates, both subsets sealed first."""
from pathlib import Path
import argparse,csv,itertools,json
import numpy as np
from . import r44_stereo as M,r44_window as W,r44_deeper as C
from . import r44_stereoscore as E,r44_tilt as T
PINS=('550aeba891592619cd0cdabea4779dac61e4613975c44a8e3be334db9b225c35',
'e5a50520e21b62d7c4fa2178feaec8c12e66cd8042c6796a58c48ce8898bec14',
'6c0a49f6d29fe94bc284f74579f57db8f2bd0dbfdfcc03d1f64afd18b87ff5a5')
RECORDS=('a-fit','a-check','b-fit','b-check','c-fit','c-check')
def locked(folder,q):
    r=[M.locked,W.locked,C.locked]
    v={k:r[ord(k[0])-ord('a')](folder/k,q[k],k[2:]) for k in RECORDS}
    assert v['a-check']['fit']==q['a-fit']
    assert v['b-fit']['old']==q['a-fit'] and v['b-check']['old']==q['a-check']
    assert v['b-check']['first']==q['b-fit'] and v['c-fit']['base']==q['b-fit']
    assert v['c-check']['base']==q['b-fit'] and v['c-check']['validation']==q['b-check']
    assert v['c-check']['proposals']==q['c-fit']
    assert all(set(x['cases'])==set(v['a-fit']['cases']) for x in v.values())
    return v
def data(folder,proposals,h):
    assert M.sha(folder/'sealed.json')==h
    book=E.read(folder/'sealed.json')
    assert book['program']==M.sha(Path(T.__file__)) and book['pairs']==M.sha(folder/'pairs.csv')
    assert book['version']==2 and book['subset']==folder.name
    assert set(book['cases'])==set(proposals['c-fit']['cases'])
    for k,rec in book['cases'].items():
        d=rec['files']
        assert d['donor']==proposals['a-fit']['cases'][k]['donor']==proposals['a-check']['cases'][k]['donor']
        assert d['check']==proposals['a-check']['cases'][k]['check']
        assert all(M.sha(folder/rel/(k+'.npz'))==sha for rel,sha in d.items())
    return book
def metric(row,present,case,name,z,grid,mask,valid,target):
    assert mask.shape==z.shape==target.shape==M.X.shape and np.all(np.isfinite(z))
    assert ((z[mask]>=680)&(z[mask]<=820)).all()
    de=np.abs(z-target);sub=np.abs(grid-target)
    active=mask&valid;right=active&(de<=5);count=int(mask.sum());hit=int(right.sum())
    emit=int(count>=10);correct=int(present and emit and hit>=count*.80)
    return dict(pair=int(row['pair']),g=row['g'],t=row['t'],level=int(row['level']),seed=int(row['seed']),
      case=case,present=present,subset=row['subset'],arm=name,n=count,emit=emit,correct=correct,miss=int(present and not emit),
      wrong_case=int(emit and not correct),target=int(valid.sum()),hit1=int((active&(de<=1)).sum()),hit5=hit,
      other=0,false=count-hit,off_extent=int((mask&~valid).sum()),at_other_z=int((active&(de>5)).sum()),
      grid_hit1=int((active&(sub<=1)).sum()),grid_hit5=int((active&(sub<=5)).sum()),
      prec5=hit/count if count else None,rec5=hit/int(valid.sum()) if present else None,opportunity=int(row['overlap'])>=10)
def score(parent,results,d):
    with (parent/'pairs.csv').open(encoding='utf8') as f:pairs=list(csv.DictReader(f))
    out=[];keys=set()
    for r in pairs:
        pair=int(r['pair'])
        assert r['source_equal']=='1' and int(r['source_leak'])==0
        assert d['cases'][r['present']]['files']['source']==d['cases'][r['empty']]['files']['source']
        for yes,case in [(1,r['present']),(0,r['empty'])]:
            assert d['cases'][case]['present']==yes and d['cases'][case]['pair']==pair and case not in keys
            keys.add(case);f=case+'.npz'
            with np.load(parent/'truth'/f,allow_pickle=False) as s:
                cfg=s['cfg'];zref=T.target_z(M.X,M.Y,cfg)
                valid=T.box(M.X,M.Y,cfg)[0] if yes else np.zeros_like(M.X,dtype=bool)
                if yes:assert int(valid.sum())==int(r['n_grid'])
                assert np.all(s['layer'][:3]!=1)
            a=C.read(results/'a-fit'/f);ap=C.read(results/'a-check'/f)
            b=C.read(results/'b-fit'/f);bp=C.read(results/'b-check'/f)
            cp=C.read(results/'c-check'/f)
            assert np.array_equal(ap['accept'],bp['accept'][0])
            assert np.array_equal(bp['accept'][-1],cp['accept'][0])
            sel=b['assignment'][-1][None]
            z=W.select(b['z'],sel)[0];grid=W.select(b['grid'],sel)[0]
            orig=cp['accept'][0]
            assert np.array_equal(cp['accept'][1],C.component(orig,z)[0])
            assert np.array_equal(cp['accept'][2],orig&~cp['challenge'].any(0))
            assert np.array_equal(cp['accept'][3],C.component(cp['accept'][2],z)[0])
            out.append(metric(r,yes,case,'Base',a['z'],a['grid'],ap['accept'],valid,zref))
            for i,k in enumerate(C.ARMS):
                out.append(metric(r,yes,case,k,z,grid,cp['accept'][i],valid,zref))
    assert len(keys)==96 and len(out)==480
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--lock',required=True,type=Path)
    p.add_argument('--digest',required=True);p.add_argument('--tag',required=True)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();M.ensure(a.lock.resolve());out=M.ensure(a.out.resolve(),False)
    assert a.tag.isalnum() and M.sha(a.lock)==a.digest
    assert tuple(M.sha(Path(module.__file__)) for module in (M,W,C))==PINS
    book=E.read(a.lock);root=a.lock.resolve().parent
    conditions=('clean','shift')
    path={k:root/(k+'-'+a.tag) for k in conditions}
    # 12 proposal/check manifests verified before opening any evaluator-only file.
    locked_runs={k:locked(path[k],book['receipts'][k]) for k in conditions}
    scores={};stats=[]
    for k in conditions:
        truth=data(root/k,locked_runs[k],book['inputs'][k])
        print('D2D44',k,len(truth['cases']),flush=True)
        s=score(root/k,path[k],truth);scores[k]=s
        for label,rows in [('full',s),('observable',[x for x in s if x['opportunity']])]:
            print('TABLE44',k,label,flush=True)
            if not rows:continue
            stats.extend(dict(subset=k,pool=label,**x) for x in E.tables(rows))
    transitions=[]
    for item,alt in zip(scores['clean'],scores['shift']):
        for k in ['g','t','level','seed','arm','pair','present','opportunity']:assert item[k]==alt[k]
        transitions.append(dict(arm=item['arm'],pair=item['pair'],present=item['present'],g=item['g'],t=item['t'],
                clean_emit=item['emit'],shift_emit=alt['emit'],clean_ok=item['correct'],shift_ok=alt['correct'],
                clean_false=item['wrong_case'],shift_false=alt['wrong_case'],lost_hits=item['hit5']-alt['hit5']))
    out.mkdir(parents=True)
    files={}
    for key,rows in [('samples',scores['clean']+scores['shift']),('stats',stats),('paired',transitions)]:
        # No other-surface classification in the tilt experiment.
        for row in rows:
            row.pop('other',None);row.pop('empty_other',None)
        f=out/(key+'.csv');E.write(f,rows);files[f.name]=M.sha(f)
    M.put(out/'sealed.json',dict(program=M.sha(Path(__file__)),protocol=a.digest,files=files))
    print('D2D_END44',len(transitions),len(stats),M.sha(out/'sealed.json'))
if __name__=='__main__':main()
