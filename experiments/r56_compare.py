"""Fixed comparisons for development-only R56 experiments and future dev arms.
All endpoints must have scores with intact digests. No generation in this file.
"""
import sys
from pathlib import Path
import r52_ms_stats as S
from r52_ms_stats import R,A,read,sha,J
P=sha(Path(__file__).resolve())
def run(mode):
    assert mode.isalnum() and __debug__
    data={};sign={};group='dev';ns=A.sets[group];dst=J/'reports/56Compare'/P[:12]/mode
    def grab(task,mapping):
        d,h=A.load(task,group)
        for n in ns:
            for key,name in mapping.items():
                assert (n,name) not in data
                data[n,name]=d[n,key]
        sign[task]=dict(input=h,mapping=mapping,seal=sha(J/f'results/{task}/{group}-sealed.json'))
    def own(task):
        tags=read(J/f'results/{task}/{group}.json')['tags'];grab(task,{t:t for t in tags})
        return tags
    grab('48B',{'111':'K5','011':'NoMotion'})
    grab('MSA',{'C':'C','U70':'U70'})
    grab('R54C',{'Fine':'Fine','Small':'Small','Count':'Draw1'})
    grab('R54F',{'Position':'S70','Target':'T70'})
    extra={}
    def put(tag,names,rows):
        S.compact(dst/'short',tag,names.split(),rows,7);extra[tag]=rows
    own('R55B')
    ta=own('R56A')
    val=lambda n,t:data[n,t]['keep']
    if mode=='swap':
        pairs=[(x,y) for x in ta for y in ('C','U70','K5','NoMotion')]+[('C','CA'),('C','AC'),('U70','UA'),('U70','AU')]
        cells=[]
        for n in ns:
            for t,code in [('C','C'),('U70','U')]:
                contrast=lambda x:val(n,'NoMotion')-val(n,x)
                s=contrast(code+'A');g=contrast('A'+code);j=contrast(t)
                cells.append(dict(scan=n,method=t,search=s,shape=g,joint=j,nonadd=j-s-g,search_avg=(j+s-g)/2,shape_avg=(j-s+g)/2))
        keys='search shape joint nonadd search_avg shape_avg'
        cells+=S.summaries(cells,['method'],keys.split())
        for q in cells:q.setdefault('scan','mean')
        put('factor','scan method '+keys,cells)
    else:
        tb=own('R56B')
        if mode=='parts':
            pairs=[(x,y) for x in tb for y in ('C','U70','K5','CA','NoMotion')]+[('Exact',t) for t in tb[:3]]+[('Mass','Bare'),('Shape','Bare'),('Shape','Mass')]
            cells=[]
            for n in ns:
                delta=lambda t:val(n,'Bare')-val(n,t)
                g=delta('Mass');h=delta('Shape');j=delta('Exact')
                cells.append(dict(scan=n,method='joint',N=g,D=h,both=j,nonadd=j-g-h,N_avg=(j+g-h)/2,D_avg=(j+h-g)/2,
                    graph=val(n,'CA')-val(n,'Bare'),numeric=val(n,'C')-val(n,'Exact')))
            keys='N D both nonadd N_avg D_avg graph numeric'
            cells+=S.summaries(cells,['method'],keys.split());cells[-1]['scan']='mean'
            put('factor','scan '+keys,cells)
        else:
            assert mode.startswith('R')
            tags=own(mode)
            pairs=[(x,y) for x in tags for y in ['C','K5','U70','Fine','FullST','NoMotion','CA','Bare','Mass','Shape']]+[(tags[0],t) for t in tags[1:]]
    rows=[];gains=[]
    for x,y in pairs:
        q=A.comp(ns,data,y,x)
        vals={str(n):data[n,y]['keep']-data[n,x]['keep'] for n in ns}
        gains.append(dict(x=x,y=y,**vals));rows.append(dict(x=x,y=y,ok=int(q['joint_numeric_only']),**q))
        print('RESULT',x,y,*[round(q[t],6) for t in ['mean','wins','loo_low','worst','F1','L200_pct']],int(q['joint_numeric_only']),flush=True)
    scores=[dict(scan=n,tag=t,**q) for (n,t),q in data.items()]
    means=S.summaries(scores,['tag'],A.metrics)
    put('outcome','x y mean wins loo_low worst F1 s2d_keep L200_pct whole_psnr fg_psnr ok',rows)
    put('gains','x y '+' '.join(map(str,ns)),gains)
    put('avg','tag keep d2s_keep s2d_keep F1 whole_L200 whole_psnr fg_psnr',means)
    S.record(dst,dict(program=P,inputs=sign,stats=sha(Path(A.__file__)),group=group),dict(scores=scores,**extra))
if __name__=='__main__':run(sys.argv[1])
