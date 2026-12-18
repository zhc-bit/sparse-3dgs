"""Verify that R44D2c can only revoke the registered D2b proposals."""
import argparse,csv
from pathlib import Path
import numpy as np
from . import r44_stereo as M,r44_window as W,r44_windowscore as B,r44_deeper as C,r44_stereoscore as E
def main():
    p=argparse.ArgumentParser()
    for k in ['truth','fit','check','out','newfit','newcheck','nullfit','nullcheck']:p.add_argument('--'+k,type=Path,required=True)
    for k in ['data','first','second','fitsha','chksha','propose','confirm']:p.add_argument('--'+k,required=True)
    a=p.parse_args();root=M.ensure(a.out.resolve(),False)
    u=C.locked(a.nullfit,a.propose,'fit');v=C.locked(a.nullcheck,a.confirm,'check')
    assert u['base']==v['base']==a.fitsha and v['validation']==a.chksha and v['proposals']==a.propose
    assert set(v['cases'])==set(u['cases'])
    db=B.verify(a);assert set(db['cases'])==set(u['cases'])
    with (a.truth/'pairs.csv').open(encoding='utf8') as f:ri=list(csv.DictReader(f))
    results=[];ablate=[];seen=set()
    for r in ri:
        for keep,key in [(1,r['present']),(0,r['empty'])]:
            entry=db['cases'][key]
            assert entry['present']==keep and entry['pair']==int(r['pair']) and key not in seen
            seen.add(key);name=key+'.npz'
            src=C.read(a.newfit/name);post=C.read(a.newcheck/name)
            prior=C.read(a.nullfit/name);q=C.read(a.nullcheck/name)
            sel=src['assignment'][-1];z=W.select(src['z'],sel[None])[0];grid=W.select(src['grid'],sel[None])[0]
            z0=prior['depth'];assert np.isin(z0[:,sel>=0],C.BG).all()
            initial=post['accept'][-1]
            assert np.array_equal(q['accept'][0],initial)
            far=initial&~q['challenge'].any(0)
            assert np.array_equal(q['accept'][2],far)
            for k,j in [(1,initial),(3,far)]:
                m,s=C.component(j,z);assert np.array_equal(m,q['accept'][k])
                assert np.array_equal(s,q['size' if k==1 else 'trimmed'])
            assert np.all(q['accept']<=initial)
            truth=E.truth(a.truth/'truth'/name)
            arms={arm:(q['accept'][j],z) for j,arm in enumerate(C.ARMS)}
            rec=E.metrics(r,keep,key,arms,grid,truth)
            results+=rec
            good=truth[0]&(abs(z-truth[1])<=5)
            for j,arm in enumerate(C.ARMS):
                veto=initial&~q['accept'][j]
                ablate.append(dict(pair=r['pair'],present=keep,g=r['g'],t=r['t'],level=r['level'],seed=r['seed'],arm=arm,
                    veto=int(veto.sum()),true_lost=int((veto&good).sum()),false_lost=int((veto&~good).sum()),
                    max_group=int(q['size'].max()),max_remaining=int(q['trimmed'].max()),
                    pass_far_left=int((initial&q['challenge'][0]).sum()),
                    pass_far_right=int((initial&q['challenge'][1]).sum()),
                    pass_far_both=int((initial&q['challenge'].all(0)).sum())))
    assert len(seen)==96 and len(results)==384
    stats=E.tables(results);files={};root.mkdir(parents=True)
    for k,items in {'samples':results,'stats':stats,'removals':ablate}.items():
        f=root/(k+'.csv');E.write(f,items);files[f.name]=M.sha(f)
    M.put(root/'sealed.json',dict(code=[M.sha(Path(__file__)),M.sha(Path(E.__file__)),M.sha(Path(B.__file__)),*C.source_hash()],
            fit=a.propose,check=a.confirm,input=a.data,files=files))
    print('D2C44',len(results),len(stats),M.sha(root/'sealed.json'))
if __name__=='__main__':main()
