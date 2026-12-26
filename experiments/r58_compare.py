"""Development audit for fixed proposals from R58 onward. One designated
candidate per group at most. This file never selects a score row or builds a model.
"""
import sys
from pathlib import Path
import r52_ms_stats as S
from r52_ms_stats import R,A,read,sha,J
P=sha(Path(__file__).resolve())
def run(name,parents):
    assert __debug__ and name.isalnum() and name.startswith('R')
    group='dev';ns=A.sets[group];data={};locks={};dest=J/'reports/58Compare'/P[:12]/name
    def grab(task,mapping):
        assert task.isalnum()
        d,h=A.load(task,group)
        for n in ns:
            for alias,key in mapping.items():
                assert (n,alias) not in data
                data[n,alias]=d[n,key]
        locks[task]=dict(scores=h,seal=sha(J/f'results/{task}/dev-sealed.json'),mapping=mapping)
    grab('48B',dict(K5='111',NoMotion='011'))
    grab('MSA',dict(C='C',U70='U70'))
    grab('R54C',dict(Fine='Fine',Small='Small',EqualCount='Count'))
    grab('R55B',dict(FullST='FullST'))
    refs=['C','K5','U70','Fine','Small','FullST','NoMotion','EqualCount']
    for opt in parents:
        task,cols=opt.split('/')
        names=cols.split(',')
        assert all(t.isalnum() for t in names)
        grab(task,{t:t for t in names})
        refs+=names
    tags=read(J/f'results/{name}/dev.json')['tags']
    grab(name,{t:t for t in tags})
    main=tags[0];scores=[dict(scan=n,tag=t,**q) for (n,t),q in data.items()]
    means=S.summaries(scores,['tag'],A.metrics)
    tests=[];gains=[]
    for x in tags:
        for y in refs+(tags[1:] if x==main else []):
            q=A.comp(ns,data,y,x)
            vals={str(n):data[n,y]['keep']-data[n,x]['keep'] for n in ns}
            gains.append(dict(x=x,y=y,**vals))
            tests.append(dict(x=x,y=y,ok=int(q['joint_numeric_only']),**q))
            if x==main:print('TARGET',x,y,*[round(q[t],6) for t in ['mean','wins','loo_low','worst','F1','L200_pct']],int(q['joint_numeric_only']),flush=True)
    short=dest/'short'
    compact=[]
    for t in tags:
        p=next(l for l in means if l['tag']==t)
        q=next(l for l in tests if l['x']==t and l['y']=='U70')
        compact.append(dict(tag=t,CD=p['keep'],acc=p['d2s_keep'],comp=p['s2d_keep'],F1=p['F1'],L200=p['whole_L200'],
              psnr=p['whole_psnr'],fg=p['fg_psnr'],gain=q['mean'],wins=q['wins'],loo=q['loo_low'],worst=q['worst']))
    S.compact(short,'summary',list(compact[0]),compact,6)
    S.compact(short,'avg','tag keep d2s_keep s2d_keep F1 whole_L200 whole_psnr fg_psnr'.split(),means,7)
    S.compact(short,'outcome','x y mean wins loo_low worst F1 s2d_keep L200_pct whole_psnr fg_psnr ok'.split(),tests,7)
    S.compact(short,'gains',['x','y']+list(map(str,ns)),gains,7)
    S.record(dest,dict(code=P,group=group,main=main,refs=refs,inputs=locks,stats=sha(Path(A.__file__))),
             dict(means=means,scores=scores,tests=tests,gains=gains))
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
