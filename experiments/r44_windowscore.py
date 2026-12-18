"""Scorer for D2b. Verify the complete two-step baseline and candidate before truth."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from . import r44_stereo as M,r44_stereoscore as E,r44_window as W
def verify(a):
    p=W.locked(a.newfit,a.fitsha,'fit');q=W.locked(a.newcheck,a.chksha,'check')
    assert p['old']==a.first and q['old']==a.second and q['first']==a.fitsha
    assert set(q['cases'])==set(p['cases'])
    data=E.load(a)
    assert set(data['cases'])==set(p['cases'])
    return data
def read(file):
    with np.load(file,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def main():
    p=argparse.ArgumentParser()
    for k in ['truth','fit','check','out','newfit','newcheck']:p.add_argument('--'+k,type=Path,required=True)
    for k in ['data','first','second','fitsha','chksha']:p.add_argument('--'+k,required=True)
    a=p.parse_args();root=M.ensure(a.out.resolve(),False)
    data=verify(a)
    with (a.truth/'pairs.csv').open(encoding='utf8') as f:ri=list(csv.DictReader(f))
    rows=[];exposure=[];counts=[];seen=set()
    for r in ri:
        for pres,key in [(1,r['present']),(0,r['empty'])]:
            rec=data['cases'][key]
            assert rec['present']==pres and rec['pair']==int(r['pair']) and key not in seen
            seen.add(key);name=key+'.npz'
            fit=read(a.newfit/name);check=read(a.newcheck/name)
            A=fit['assignment'];zt=W.select(fit['z'],A);zg=W.select(fit['grid'],A)
            assert np.array_equal(A,W.slate(fit['m'],fit['cost']))
            positive=(A>=0)&W.select(check['ok'],A)
            positive[-1]=W.neighbors(positive[-1],zt[-1])
            assert np.array_equal(positive,check['accept'])
            bg=read(a.fit/name);bc=read(a.check/name)
            assert np.array_equal(bc['accept'],positive[0]) and np.max(abs(bg['z']-zt[0]))<1.e-7
            answer=E.truth(a.truth/'truth'/name)
            valid,true,_=answer
            for j,k in enumerate(W.ARMS):
                mask=positive[j];z=zt[j]
                res=E.metrics(r,pres,key,{k:(mask,z)},zg[j],answer)[0]
                rows.append(res)
                for oid,op in enumerate(W.NAMES):
                    sel=A[j]==oid
                    ok=valid&(abs(z-true)<=5.)
                    counts.append(dict(pair=r['pair'],g=r['g'],t=r['t'],level=r['level'],present=pres,arm=k,
                         support=op,proposed=int(sel.sum()),possible=int((sel&ok).sum()),
                         kept=int((sel&mask).sum()),hit=int((sel&mask&ok).sum())))
            for u,name in enumerate(W.NAMES):
                cost,margin,sd,sd2=(fit[k][u] for k in ['cost','margin','texture','extra'])
                z=fit['z'][u]
                light=u>2
                masks=[fit['box'][u],cost<=(.32 if light else .08),
                    (sd>=.15)&(sd2<5) if light else sd>=.02,margin>=(.035 if light else .01),check['ok'][u]]
                good=valid&(abs(z-true)<=5)
                chain=np.ones_like(good);d=dict(pair=r['pair'],g=r['g'],t=r['t'],level=r['level'],present=pres,support=name)
                for i,(k,m) in enumerate(zip(['inside','photometric','texture','margin','independent'],masks)):
                    chain=chain&m;d[k]=int(chain.sum());d[k+'_hit']=int((chain&good).sum())
                    if i==3:assert np.array_equal(chain,fit['m'][u])
                    if i==4:assert np.array_equal(chain,check['ok'][u])
                exposure.append(d)
    assert len(rows)==864 and len(seen)==96
    stats=E.tables(rows);root.mkdir(parents=True)
    fields=dict(samples=rows,stats=stats,loss=exposure,counts=counts);files={}
    for key,t in fields.items():
        f=root/(key+'.csv');E.write(f,t);files[f.name]=M.sha(f)
    M.put(root/'sealed.json',dict(code=[M.sha(Path(__file__)),M.sha(Path(E.__file__)),*W.stamp()],
        data=a.data,first=a.first,second=a.second,fit=a.fitsha,check=a.chksha,files=files))
    print('D2B44',len(rows),len(stats),len(exposure),len(counts),M.sha(root/'sealed.json'))
if __name__=='__main__':main()
