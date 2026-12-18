"""R44D2 controlled matching readout. Opens truth only after ALL fit/check records are verified."""
import argparse,json,csv,itertools,sys,time
from pathlib import Path
import numpy as np
from . import r44_stereo as M
def write(f,rows):
    assert rows
    with f.open('x',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def views(f,c):
    with np.load(f,allow_pickle=False) as x,np.load(c,allow_pickle=False) as y:
        entries={'NCC':(x['ncc_mask'],x['ncc_z']),'Mixed':(x['raw'],x['z']),'Unique':(x['unique'],x['z']),
                 'Check':(y['accept'],x['z']),'Local':(y['local'],x['z']),'Both':(y['both'],x['z'])}
        assert np.array_equal(x['x'],M.X) and np.array_equal(x['y'],M.Y)
        last=x['raw']
        for k,(mask,z) in entries.items():
            assert mask.dtype==bool and np.isfinite(z).all() and mask.shape==z.shape==M.X.shape
            assert np.all((z[mask]>=680)&(z[mask]<=820))
            if k!='NCC':
                assert not np.any(mask&~last)
                last=mask
        return entries,x['grid']
def truth(path):
    with np.load(path,allow_pickle=False) as a:
        planes=a['planes']
    def member(p):
        k,z,x1,x2,y1,y2=p
        return (M.X>=x1)&(M.X<x2)&(M.Y>=y1)&(M.Y<y2)
    target=[p for p in planes if p[0]==1]
    assert len(target)<=1
    return (member(target[0]),target[0][1],planes) if target else (np.zeros_like(M.X,dtype=bool),np.nan,planes)
def metrics(r,exists,case,hits,grid,ans):
    rows=[]
    valid,true,planes=ans
    assert exists==int(np.isfinite(true))
    for arm,(mask,z) in hits.items():
        error=abs(z-true)
        h1=mask&valid&(error<=1);h5=mask&valid&(error<=5)
        # Quantization effect uses the SAME proposal IDs regardless of depth.
        before=abs(grid-true)
        n=int(mask.sum());m=int(h5.sum());emit=int(n>=10)
        good=int(exists and emit and m>=.80*n)
        wrong=np.zeros_like(mask)
        for k,d,x1,x2,y1,y2 in planes:
            if k!=1:wrong|=mask&~h5&(abs(z-d)<=5)&(M.X>=x1)&(M.X<x2)&(M.Y>=y1)&(M.Y<y2)
        p=dict(pair=int(r['pair']),g=r['g'],t=r['t'],level=int(r['level']),seed=int(r['seed']),case=case,
            present=exists,arm=arm,n=n,emit=emit,correct=good,miss=int(exists and not emit),
            wrong_case=int(emit and not good),target=int(valid.sum()),hit1=int(h1.sum()),hit5=m,
            other=int(wrong.sum()),false=n-m,off_extent=int((mask&~valid).sum()) if exists else n,
            at_other_z=int((mask&valid&(error>5)).sum()),grid_hit1=int((mask&valid&(before<=1)).sum()) if arm!='NCC' else None,
            grid_hit5=int((mask&valid&(before<=5)).sum()) if arm!='NCC' else None,
            prec5=m/n if n else None,rec5=m/int(valid.sum()) if exists else None)
        assert p['off_extent']+p['at_other_z']==p['false'] and 0<=p['other']<=p['false']
        rows.append(p)
    return rows
def tables(rows):
    groups=[]
    for field in ('all','g','t','level','seed','g+t','level+t'):
        def name(x):
            if field=='all':return 'all'
            return '+'.join(str(x[k]) for k in field.split('+'))
        for label in sorted({name(x) for x in rows}):
            for arm in sorted({r['arm'] for r in rows}):
                subset=[x for x in rows if x['arm']==arm and name(x)==label]
                pos=[x for x in subset if x['present']];neg=[x for x in subset if not x['present']]
                assert len(pos)==len(neg)>0 and sorted(x['pair'] for x in pos)==sorted(x['pair'] for x in neg)
                def tot(key,q=pos):return sum(x[key] for x in q)
                def mean(key,q=pos):
                    a=[x[key] for x in q if x[key] is not None]
                    return sum(a)/len(a) if a else None
                correct=tot('correct');fp=tot('emit',neg);m=len(pos)
                macro=dict(field=field,label=label,arm=arm,pairs=m,success=correct,positives=tot('emit'),
                    miss=tot('miss'),wrong=tot('wrong_case'),false_cases=fp,recall=correct/m,fp_rate=fp/m,
                    balanced=(correct+m-fp)/(2*m),precision_mean=mean('prec5'),recall_mean=mean('rec5'),
                    n=tot('n'),tgt=tot('target'),hit1=tot('hit1'),hit5=tot('hit5'),false=tot('false'),other=tot('other'),
                    off_extent=tot('off_extent'),at_other_z=tot('at_other_z'),empty_n=tot('n',neg),empty_other=tot('other',neg),
                    raw1=tot('grid_hit1') if pos[0]['grid_hit1']!=None else None,
                    raw5=tot('grid_hit5') if pos[0]['grid_hit5']!=None else None,
                    emitted_hits=sum(x['hit5'] for x in pos if x['emit']),
                    emitted_false=sum(x['false'] for x in subset if x['emit']))
                assert correct+macro['miss']+macro['wrong']==m
                groups.append(macro)
                if field=='all':
                    print('SCORE44',arm,correct,macro['miss'],macro['wrong'],fp,macro['hit1'],
                        macro['hit5'],macro['false'],macro['empty_n'],flush=True)
    return groups
def load(A):
    for k in ('fit','check','truth'):M.ensure(getattr(A,k).resolve())
    fit=M.locked(A.fit,A.first,'fit')
    check=M.locked(A.check,A.second,'check');assert check['fit']==A.first
    assert set(fit['cases'])==set(check['cases'])
    assert M.sha(A.truth/'sealed.json')==A.data
    truth=read(A.truth/'sealed.json');assert set(fit['cases'])==set(truth['cases'])
    assert M.sha(A.truth/'pairs.csv')==truth['pairs']
    for key,rec in truth['cases'].items():
        d=rec['files']
        assert fit['cases'][key]['donor']==check['cases'][key]['donor']==d['donor']
        assert check['cases'][key]['check']==d['check']
        assert M.sha(A.truth/'truth'/(key+'.npz'))==d['truth']
    return truth
def main():
    p=argparse.ArgumentParser()
    for k in ['truth','fit','check','out']:p.add_argument('--'+k,type=Path,required=True)
    for k in ['data','first','second']:p.add_argument('--'+k,required=True)
    a=p.parse_args();root=M.ensure(a.out.resolve(),False);data=load(a)
    with (a.truth/'pairs.csv').open(encoding='utf8') as f:ri=list(csv.DictReader(f))
    rows=[];seen=set()
    for r in ri:
        for presence,key in [(1,r['present']),(0,r['empty'])]:
            rec=data['cases'][key]
            assert rec['present']==presence and rec['pair']==int(r['pair']) and key not in seen
            seen.add(key)
            name=key+'.npz';v,grid=views(a.fit/name,a.check/name)
            rows+=metrics(r,presence,key,v,grid,truth(a.truth/'truth'/name))
    assert len(seen)==96 and len(rows)==576
    stats=tables(rows)
    root.mkdir(parents=True)
    write(root/'samples.csv',rows);write(root/'stats.csv',stats)
    M.put(root/'sealed.json',dict(program=M.sha(Path(__file__)),data=a.data,first=a.first,second=a.second,
        files={k:M.sha(root/k) for k in ['samples.csv','stats.csv']}))
    print('D2A44',len(rows),len(stats),M.sha(root/'sealed.json'),flush=True)
if __name__=='__main__':main()
