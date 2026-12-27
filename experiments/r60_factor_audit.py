"""R60A. Identifiable 2x2 study of the starting values and the prior.
All tables are from complete, fixed scores. Never select an arm by this file."""
from pathlib import Path
from statistics import mean
import sys
import r52_ms_stats as S
from r52_ms_stats import J,R,sha,A,read
P=sha(Path(__file__).resolve())
LOCK={'R54C':'01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4',
    'R59C':'30e298306570d1365d5ff56989e802cb227019c3d3f9db6229ca267975b84612',
    'R60A':'33ee63795d993e58ac920fd33abad3d76d17461c2e3b9e7803665f2c978a87c4'}
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    resp={};pins={};ns=S.DEV
    dest=J/'reports/60Factors'/P[:12]/'summary'
    for task,tags in zip(LOCK,[['Fine'],['Free','Conflict','Shared','Shuffle'],['Start','Anchor','Uniform']]):
        folder=J/'results'/task
        frozen=read(folder/'dev-sealed.json',LOCK[task])
        data,key=A.load(task,'dev');pins[task]=key
        for n in ns:
            v=read(folder/f'scan{n}/sealed.json',frozen[str(n)])
            for t in tags:
                assert t in v['cells'] and (n,t) not in resp
                resp[n,t]=data[n,t]
    tags=['Fine','Start','Anchor','Free','Uniform','Conflict','Shared','Shuffle']
    assert set(resp)=={(n,t) for n in ns for t in tags}
    cols='keep d2s_keep s2d_keep F1 whole_L200 whole_psnr fg_psnr'.split()
    definitions={'path0':{'Fine':1,'Start':-1},'path1':{'Anchor':1,'Free':-1},
        'prior0':{'Fine':1,'Anchor':-1},'prior1':{'Start':1,'Free':-1},
        'path':{'Fine':.5,'Start':-.5,'Anchor':.5,'Free':-.5},
        'prior':{'Fine':.5,'Start':.5,'Anchor':-.5,'Free':-.5},
        'interaction':{'Anchor':1,'Free':-1,'Fine':-1,'Start':1},
        'local':{'Uniform':1,'Free':-1},'all':{'Fine':1,'Free':-1},
        'where':{'Shuffle':1,'Conflict':-1},'split':{'Shared':1,'Free':-1}}
    effects=[];scenes=[];cd=[]
    for label,weights in definitions.items():
        assert sum(weights.values())==0
        for n in ns:
            row=dict(scan=n,contrast=label)
            for c in cols:
                sign=-1 if c in ('F1','whole_psnr','fg_psnr') else 1
                row[c]=sign*sum(w*resp[n,t][c] for t,w in weights.items())
            scenes.append(row)
        rows=scenes[-len(ns):]
        gains=[q['keep'] for q in rows]
        cd.append(dict(contrast=label,**{str(n):g for n,g in zip(ns,gains)},mean=mean(gains),wins=sum(g>0 for g in gains),
            loo=min(mean(gains[:i]+gains[i+1:]) for i in range(len(ns)))))
        effects.append(dict(contrast=label,**{c:mean(q[c] for q in rows) for c in cols}))
    by={(x['scan'],x['contrast']):x for x in scenes}
    for n in ns:
        for c in cols:
            v=lambda m:by[n,m][c]
            assert abs(v('path')+v('prior')-v('all'))<1.e-9
            assert abs(v('path1')-v('path0')-v('interaction'))<1.e-9
            assert abs(v('prior1')-v('prior0')-v('interaction'))<1.e-9
    levels=[dict(tag=t,**{c:mean(resp[n,t][c] for n in ns) for c in cols}) for t in tags]
    for key,table in [('levels',levels),('effects',effects),('cd',cd)]:S.compact(dest/'short',key,list(table[0]),table,7)
    S.record(dest,dict(code=P,pred=LOCK,scores=pins,weights=definitions,note='Positive means gain, including interaction as incremental improvement. L200 in mm.'),
             dict(levels=levels,effects=effects,cd=cd,scenes=scenes))
if __name__=='__main__':main()
