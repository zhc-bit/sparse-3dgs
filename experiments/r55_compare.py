"""Fixed comparisons for development-only R55 experiments and future dev arms.
All endpoints must have scores with intact digests. No generation in this file.
"""
import sys
from pathlib import Path
import r52_ms_stats as S
from r52_ms_stats import R,A,read,sha,J
P=sha(Path(__file__).resolve())
def run(mode):
    assert mode.isalnum() and __debug__
    data={};sign={};group='dev';ns=A.sets[group];dst=J/'reports/55Compare'/P[:12]/mode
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
    if mode=='draw':
        own('R55A0')
        for n in ns:
            data[n,'DrawAvg']={k:sum(data[n,t][k] for t in ['Draw1','Draw2','Draw3'])/3 for k in A.metrics}
        pairs=[(t,'U70') for t in ('Draw1','Draw2','Draw3','DrawAvg')]+[('Fine',t) for t in ('Draw1','Draw2','Draw3','DrawAvg','Small')]
    else:
        names=own('R55B')
        if mode=='cross':
            pairs=[(x,y) for x in names for y in ['C','U70','K5','Fine']]+[('FullST',t) for t in names[1:]]+[('C','NoMotion')]
            roles=[]
            for n in ns:
                v=lambda t:data[n,t]['keep']
                h={}
                for tag,f,s,t,j in [('original','C','FullS','FullT','FullST'),('scaled','U70','S70','T70','Fine')]:
                    g=dict(S=v(f)-v(s),T=v(f)-v(t),joint=v(f)-v(j))
                    g['nonadd']=g['joint']-g['S']-g['T'];h[tag]=g
                    roles.append(dict(scan=n,chart=tag,**g))
                roles.append(dict(scan=n,chart='delta',**{k:h['original'][k]-h['scaled'][k] for k in g}))
            roles+=S.summaries(roles,['chart'],['S','T','joint','nonadd'])
            for a in roles:a.setdefault('scan','mean')
            put('factor','scan chart S T joint nonadd',roles)
        elif mode=='active':
            tags=own('R55C')
            pairs=[(x,y) for x in tags for y in ['U70','K5','C','Fine','T70']]+[(x,y) for x in ['Reach','Product'] for y in ['Local','Random']]+[('Local','Random')]
        else:
            assert mode.startswith('R')
            tags=own(mode)
            pairs=[(x,y) for x in tags for y in ['C','K5','U70','Fine','FullST','NoMotion']]+[(tags[0],t) for t in tags[1:]]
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
