"""D2f final readout: fixed denominators and paired transitions with no ranking-by-world."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from . import r44_photofit as F, r44_tiltscore as D, r44_tilt as T
from . import r44_stereo as M, r44_deeper as C, r44_window as W, r44_stereoscore as E
SPLITS={'Legacy':'3529a4c929468507ad83a5dc611fe0903aa60957806a9159168600b516032e1c',
'000':'54f19b63cf61fa16abec0441f3ae687d06076fd46bafb4dbc424d83dd0e78201',
'111':'4f6df2a157d682def1502504c3b5f6eef0a05f652fbf2666146fe79e12b6505b'}
# Assert old task scores without ever selecting candidate parameters from them.
OLD={'Legacy':(43,5,0,0,8041,8542,71),'000':(36,11,1,0,10313,11151,68),
     '001':(25,23,0,0,9360,9678,23),'110':(25,23,0,0,9175,9524,12),'111':(25,23,0,0,9156,9516,10)}
def lock(path,h):
    assert M.sha(path)==h
    return E.read(path)
def setup(d,fit,check,fitsha,checksha):
    a=F.sealed(fit,fitsha,'fit');b=F.sealed(check,checksha,'check')
    assert b['fitted']==fitsha and a['inputs']==b['inputs']=='bf62622f7eaebc8a900ef8563b6ad527cc84156af0be84244d8f8b958901e95f'
    assert b['validation']=='54f37849e53003e237212313ea36e16c3b9472edf12fd89ea84e21ffafb83237'
    p=d/'known-v1'
    previous=lock(p/'fit.json',a['inputs'])['inputs'];q=lock(p/'check.json',b['validation'])['inputs']
    for t in F.TAGS:
        assert set(a['cases'][t])==set(b['cases'][t])==set(previous[t])==set(q[t])
        for k,r in a['cases'][t].items():
            assert b['cases'][t][k]['light']==r['light']
            for ticket in (q[t][k],previous[t][k]):
                for item in ticket.values():F.path(d,item)
    print('RECHECK44F',480,flush=True)
    return b,q

def account(tag,row,yes,key,f,h,obs,arm,meta,valid,zref):
    chosen=arm if meta['active'] else 'Base';fit=F.unpack(f,chosen);out=F.unpack(h,chosen)
    use=out['pick'];z=out['z'];grid=out['grid']
    assert np.array_equal(use,fit['assignment'][-1])
    assert np.array_equal(z,W.select(fit['z'],use[None])[0])
    assert np.array_equal(grid,W.select(fit['grid'],use[None])[0])
    assert np.array_equal(use>=0,out['fit'])
    assert np.array_equal(out['neighbors'],W.neighbors(out['check'],z))
    assert np.array_equal(out['joint'],C.component(out['far'],z)[0])
    selection=['fit','check','neighbors','far','joint']
    for u,v in zip(selection,selection[1:]):assert np.all(out[v]<=out[u])
    if chosen=='Base':assert np.array_equal(out['joint'],obs)
    m=out['joint'];err=np.abs(z-zref);gerr=np.abs(grid-zref)
    assert np.isfinite(z).all() and np.all((z[m]>=680)&(z[m]<=820))
    n=int(m.sum());hit=int((m&valid&(err<=5)).sum())
    emit=int(n>=10);correct=int(yes and emit and 5*hit>=4*n)
    item=dict(pair=int(row['pair']),g=row['g'],t=row['t'],level=int(row['level']),seed=int(row['seed']),
        subset=tag,case=key,present=yes,arm=arm,target=int(valid.sum()),n=n,emit=emit,correct=correct,
        wrong_case=int(emit and not correct),miss=int(yes and not emit),
        hit1=int((m&valid&(err<=1)).sum()),hit5=hit,false=n-hit,
        off_extent=int((m&~valid).sum()),at_other_z=int((m&valid&(err>5)).sum()),
        grid_hit1=int((m&valid&(gerr<=1)).sum()),grid_hit5=int((m&valid&(gerr<=5)).sum()))
    item.update(active=int(meta['active']),contrast=meta['range'],aliased=int(chosen!=arm))
    for name in selection:
        m=out[name]
        item[name+'_n']=int(m.sum());item[name+'_hit']=int((m&valid&(np.abs(z-zref)<=5.)).sum())
    return item

def main():
    p=argparse.ArgumentParser()
    for k in ['root','fit','check','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fitsha',required=True);p.add_argument('--checksha',required=True)
    a=p.parse_args();d=M.ensure(a.root.resolve());out=M.ensure(a.out.resolve(),False)
    fit=M.ensure(a.fit.resolve());check=M.ensure(a.check.resolve())
    result,old=setup(d,fit,check,a.fitsha,a.checksha)
    reports=[];stats=[]
    for tag in F.TAGS:
        raw=tag if tag in SPLITS else '000'
        path=d/'world-v1' if raw=='Legacy' else d/'tilt-v1'/('shift' if tag=='111' else 'clean')
        meta=lock(path/'sealed.json',SPLITS[raw])
        assert meta['pairs']==M.sha(path/'pairs.csv') and set(meta['cases'])==set(result['cases'][tag])
        with (path/'pairs.csv').open(encoding='utf8') as stream:inputs=list(csv.DictReader(stream))
        assert len(inputs)==48
        group=[]
        for row in inputs:
            assert row['source_equal']=='1'
            for yes,name in [(1,'present'),(0,'empty')]:
                key=row[name];entry=meta['cases'][key];assert entry['present']==yes and entry['pair']==int(row['pair'])
                f=key+'.npz';truth=path/'truth'/f;assert M.sha(truth)==entry['files']['truth']
                if tag=='Legacy':
                    valid,val,_=E.truth(truth);zref=np.full(M.X.shape,val if yes else 0.)
                else:
                    with np.load(truth,allow_pickle=False) as z:
                        cfg=z['cfg'];zref=T.target_z(M.X,M.Y,cfg);valid=T.box(M.X,M.Y,cfg)[0] if yes else np.zeros_like(M.X,bool)
                h=C.read(check/tag/f);b=C.read(fit/tag/f);obs=C.read(F.path(d,old[tag][key]['c-check']))['accept'][-1]
                light=result['cases'][tag][key]['light']
                for arm in F.ARMS:
                    item=account(tag,row,yes,key,b,h,obs,arm,light,valid,zref)
                    if arm=='Base':baseline=item
                    item.update(new_correct=int(item['correct']>baseline['correct']),lost_correct=int(item['correct']<baseline['correct']),
                      new_wrong=int(item['wrong_case']>baseline['wrong_case']),hit5_change=item['hit5']-baseline['hit5'])
                    group.append(item)
        reports.extend(group)
        sections={'all':group,'weak':[x for x in group if x['t']=='weak'],'thin':[x for x in group if x['g']=='thin'],
            'thin_weak':[x for x in group if x['g']=='thin' and x['t']=='weak']}
        for section,records in sections.items():
            for arm in F.ARMS:
                sub=[x for x in records if x['arm']==arm]
                yes=[x for x in sub if x['present']];no=[x for x in sub if not x['present']]
                assert len(yes)==len(no)>0
                def total(k,y=yes):return sum(x[k] for x in y)
                r=dict(tag=tag,group=section,arm=arm,pairs=len(yes),positive_gate=total('active'),negative_gate=total('active',no),
                  success=total('correct'),miss=total('miss'),wrong=total('wrong_case'),fp=total('emit',no),
                  hit1=total('hit1'),hit5=total('hit5'),wrong_points=total('false'),empty_points=total('n',no),target=total('target'),
                  gain=total('new_correct'),loss=total('lost_correct'),empty_new=total('new_wrong',no),new_hits=total('hit5_change'))
                for stage in ('fit','check','neighbors','far','joint'):
                    r[stage+'_right']=total(stage+'_hit');r[stage+'_empty']=total(stage+'_n',no)
                assert r['success']+r['miss']+r['wrong']==len(yes) and r['hit5']==r['joint_right']
                if section=='all':
                    vals=tuple(r[k] for k in ['success','miss','wrong','fp','hit1','hit5','wrong_points'])
                    print('REPORT44F',tag,arm,r['positive_gate'],r['negative_gate'],*vals,r['empty_points'],flush=True)
                    if arm=='Base':assert vals==OLD[tag],(vals,OLD[tag])
                stats.append(r)
    assert len(reports)==3840 and len(stats)==160
    out.mkdir();files={}
    for name,records in [('tasks',reports),('summary',stats)]:
        path=out/(name+'.csv');E.write(path,records);files[path.name]=M.sha(path)
    M.put(out/'sealed.json',dict(program=M.sha(Path(__file__)),files=files,fit=a.fitsha,check=a.checksha,sources=SPLITS))
    print('RESULT44F',len(reports),len(stats),M.sha(out/'sealed.json'))
if __name__=='__main__':main()
