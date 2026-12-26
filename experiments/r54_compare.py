"""Paired comparisons between width policies and frozen parents.
Development, role ablation, and six-scene verification read only sealed files.
"""
from pathlib import Path
import sys
import r52_ms_stats as S
from r52_ms_stats import R,A,read,sha,J
V=sha(Path(__file__).resolve())
def compare(mode):
    six=mode=='six'
    group='six' if six else 'dev';ns=A.sets[group]
    dst=J/'reports/54Compare'/V[:12]/mode
    raw={};keys={}
    def grab(task,mapping):
        data,h=A.load(task,group)
        for n in ns:
            for key,name in mapping.items():
                assert (n,name) not in raw
                raw[n,name]=data[n,key]
        keys[task]=dict(input=h,mapping=mapping,seal=sha(J/f'results/{task}/{group}-sealed.json'))
    def own(task):
        tags=read(J/f'results/{task}/{group}.json')['tags'];grab(task,{t:t for t in tags})
        return tags
    grab('48B',{'111':'K5'})
    if six:
        tags=own('R54E')
        assert tags[:2]==['C','U70'] and len(tags)==3
        pairs=[(tags[2],b) for b in ['U70','C','K5']]+[('U70','C'),('C','K5')]
    else:
        grab('MSA',{'C':'C','U70':'U70'})
        own('R54B');own('R54C')
        pairs=[(x,y) for x in ['Fine','Span','Count','Small'] for y in ['C','K5','U70']]
        pairs+=[('Fine','Small'),('Fine','Count'),('Fine','Wide'),('Span','Count'),('Span','Fine'),('Span','Small'),('Span','Wide')]
        if mode=='roles':
            own('R54D')
            pairs=[('Position','U70'),('Span','Target'),('Target','U70'),('Span','Position'),('Span','U70')]
    rows=[];gains=[]
    for x,y in pairs:
        q=A.comp(ns,raw,y,x)
        d={str(n):raw[n,y]['keep']-raw[n,x]['keep'] for n in ns}
        gains.append(dict(x=x,y=y,**d))
        rows.append(dict(x=x,y=y,ok=int(q['joint_numeric_only']),**q))
        print('RESULT',x,y,*[round(q[t],6) for t in ['mean','wins','loo_low','worst','F1','L200_pct']],int(q['joint_numeric_only']),flush=True)
    scores=[dict(scan=n,tag=t,**q) for (n,t),q in raw.items()]
    means=S.summaries(scores,['tag'],A.metrics)
    def put(tag,names,q):S.compact(dst/'short',tag,names.split(),q,7)
    put('outcome','x y mean wins loo_low worst F1 s2d_keep L200_pct whole_psnr fg_psnr ok',rows)
    put('gains','x y '+' '.join(map(str,ns)),gains)
    put('avg','tag keep d2s_keep s2d_keep F1 whole_L200 whole_psnr fg_psnr',means)
    if mode=='roles':
        interaction=[dict(scan=n,S=raw[n,'U70']['keep']-raw[n,'Position']['keep'],T=raw[n,'U70']['keep']-raw[n,'Target']['keep'],
            joint=raw[n,'U70']['keep']-raw[n,'Span']['keep']) for n in ns]
        for a in interaction:
            a['nonadd']=a['joint']-a['T']-a['S']
        put('roles','scan S T joint nonadd',interaction)
    S.record(dst,dict(program=V,inputs=keys,stats=sha(Path(A.__file__)),group=group),dict(pairs=rows,gains=gains,scores=scores,means=means))
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ['dev','roles','six']
    compare(sys.argv[1])
