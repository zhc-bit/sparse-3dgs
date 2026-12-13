"""30B11. Evaluate rank, action direction, and held-out loss separately by route and noise draw.
The policies only see paired diffusion losses or explicit cheap control costs.
"""
from .r30_policy import read30,index30,SEEDS30
from .r30_axis import b30,verified30,out30,lock30,NS,table,io
from .r30_whole import STRUCT,COLOR
from pathlib import Path
import numpy as np,time,argparse
from itertools import combinations
TESTS=(('paintonly','prior'),('simple','prior'),('prior','bothparts'))
def decision(n):
    d,q,h=b30(n,'30B9');_,u,g=b30(n,'30B10');assert u['input']==h
    A=read30(n,'30B10','scores.csv');B=read30(n,'30B9','movies.csv')
    E=read30(n,'30B10','checks.csv');Z=read30(n,'30B10','conditions.csv')
    assert len(A)==u['rows']==(len(set(q['routes'].values()))-1)*288
    assert b30(n,'30B7')[1]['input']==q['proof']['30B6']
    def orig(name):
        return [dict(x,route='0',group='r0') for x in read30(n,'30B7',name) if x['group']=='r'+str(q['anchor'])]
    assert len(orig('scores.csv'))==288
    A.extend(orig('scores.csv'));E.extend(orig('checks.csv'));Z.extend(orig('conditions.csv'))
    assert all(float(x[k])==0. for x in E for k in ('first_diff','vae_repeat','anchor_diff','repeat_max','repeat_mean'))
    for k in ['reference','concat','cross','frame_stride']:assert len(set(x[k] for x in Z))==1
    costs=[];v=[];tests=[];final=[]
    for name,i in q['routes'].items():
        s={'scan':n,'policy':name,'route':i}
        D={x['field']:x for x in B if int(x['route'])==i}
        assert set(D)==set(q['states'])
        for seed in SEEDS30:
            T=[x for x in A if int(x['seed'])==seed and int(x['route'])==i]
            assert len(T)==144 and all(x['rgb']==D[x['case']]['identity'] for x in T)
            for _,x in index30(T,'t').items():assert len({a['noise'] for a in x})==1
            for part in ('region','all'):
                m={k:float(np.mean([float(a[part]) for a in l])) for k,l in index30(T,'case condition').items()}
                assert len(m)==36
                raw={}
                for k in D:
                    a,b,c=[m[k,j] for j in ['ask','opposite','still']]
                    raw[k]=dict(ask=a,opposite=b,still=c,sub=a-c,flip=a-b,
                        flicker=float(D[k]['flicker']),texture=float(D[k]['texture']))
                for rule in raw['prior0']:
                    x=dict(**s,seed=seed,part=part,rule=rule);score={}
                    for k in STRUCT:
                        a,b=[raw[k+str(c)][rule] for c in (0,1)]
                        score[k]=[a,b,.5*(a+b)]
                        costs.append(dict(**x,field=k,c0=a,c1=b,avg=score[k][2]))
                    selected=[min(STRUCT,key=lambda k:score[k][c]) for c in (0,1,2)]
                    best=selected[2]
                    final.append(dict(**x,win0=selected[0],win1=selected[1],winner=best,stable=int(selected[0]==selected[1])))
                    for a,b in combinations(STRUCT,2):
                        delta=np.subtract(score[a],score[b])
                        tests.append(dict(**x,a=a,b=b,specified=int((a,b) in TESTS),v0=delta[0],v1=delta[1],avg=delta[2],
                            vote=int(delta[2]>0),stable=int(delta[0]*delta[1]>0)))
    return costs,tests,final
def outcomes(n,out,pre):
    t=time.monotonic();d=out30(n,out)
    c,b,f=decision(n)
    table(d/'values.csv',c);table(d/'pairs.csv',b);table(d/'chosen.csv',f)
    before={q.name:io.sha(q) for q in d.glob('*.csv')}
    io.put(d/'decisions.json',dict(files=before,pre=pre))
    evidence={};ref={};cov={}
    for stage in ('30C1','30C2'):
        tag=stage+'Eval';ref[tag]=b30(n,tag)[2]
        rows=read30(n,tag,'pair.csv')
        for k in STRUCT:
            if (k=='simple')!=(stage=='30C1'):continue
            valid=[x for x in rows if x['arm']==k and x['kind']=='median']
            evidence[k]={x['part']:float(x['L']) for x in valid if x['L']}
            evidence[k]['mesh']=float(next(x for x in rows if x['arm']==k and x['part']=='all' and x['kind']=='mesh')['L'])
            cov[k]=float(next(x for x in valid if x['part']=='all')['H'])
    m=read30(n,'30B9','inputs.csv');image={k:np.mean([float(x['psnr']) for x in m if x['field'][:-1]==k]) for k in STRUCT}
    for x in b:
        a,z=x['a'],x['b']
        for k in ('all','object','hidden','weak','mesh'):
            diff=evidence[a][k]-evidence[z][k]
            x['gain_'+k]=diff;x['ok_'+k]=int(x['avg']*diff>0)
        x['photo']=image[z]-image[a]
    g=index30(b,'policy seed part rule')
    for x in f:
        z=x['winner'];r=g[x['policy'],x['seed'],x['part'],x['rule']];assert len(r)==15
        for k in ('all','object','hidden','weak','mesh'):
            y=evidence[z][k];x[k]=y;x['prior_'+k]=evidence['prior'][k]-y
            x['regret_'+k]=y-min(v[k] for v in evidence.values())
            x['correct_'+k]=sum(p['ok_'+k] for p in r)
        x['best']=int(x['regret_all']==0)
        x['gain_both']=evidence['bothparts']['all']-x['all'];x['H']=cov[z]
        x['rgb']=image[z]
    table(d/'audit.csv',b);table(d/'score.csv',f)
    for k,v in before.items():io.verified(d/k,v)
    files={q.name:io.sha(q) for q in d.glob('*.csv')};files['decisions.json']=io.sha(d/'decisions.json')
    io.put(d/'sealed.json',dict(scan=n,files=files,proof=pre,reference=ref,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(c),len(b),len(f),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    p.add_argument('--out',default='30B11');a=p.parse_args();pre=lock30('30B10')
    for n in a.scan:outcomes(n,a.out,pre)
