"""30B4. Freeze all feasible choices using input evidence before querying development truth.
A route-task is one comparison, a task the physical unit, and a scene the statistical unit.
"""
from .r30_movies import *
from .r30_axis import b30,verified30
from .r23_pool import TARGETS
from .r20_close import rows as csv30
import collections
KEYS=('empty','add','near','far')
SEEDS30=(300601,300607)
ALGOS=('hold','nominal','ask','still','opposite','askstill','askopp','globalmean','flicker','texture')
def source30(n):
    w,_,G,Q=seed_scene(n);C=frame_sources(w,G)
    R,V,J=sets(n);tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    return G,Q,C,R,V,J,tasks
def read30(n,st,f):return csv30(verified30(n,st,f))
def context30(n,i,j,env):
    G,Q,C,R,V,J,tasks=env
    B,X,row=tasks[j];gen=Q[int(row['cam'])][-1]
    less=leave_one(G,tasks,R[i],j)
    other=[tasks[u][0] for u in ids(R[i]) if u!=j]
    safe,report,sig,_=guard29(n,j,G,other,C)
    assert sig==digest(less)
    fields={'empty':less,'add':fuse([less,B]),'near':fuse([less,move27(B,gen,-30)]),'far':fuse([less,move27(B,gen,30)])}
    return fields,int(safe),report
def load_scores(n,st,h):
    d,q,f=b30(n,st);assert q['input']==h and q['synthetic_samples']==0
    assert tuple(q['seeds'])==SEEDS30 and tuple(q['steps'])==(100,300,500,700)
    for k,v in q['files'].items():io.verified(d/k,v)
    A=read30(n,st,'scores.csv')
    assert len(A)==q['rows']
    return A,f
def index30(A,keys):
    D=collections.defaultdict(list)
    for p in A:D[tuple(p[k] for k in keys.split())].append(p)
    return D
@torch.no_grad()
def votes(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out30(n,out);src,meta,h=b30(n,'30B0');N=int(meta['tasks'])
    assert meta['input']==b29(n,'29A2')[2]
    if N==0:
        io.put(d/'sealed.json',dict(scan=n,files={},tasks=0,input=h,code=io.sha(Path(__file__))))
        print('NONE',n,flush=True);return
    env=source30(n);G,Q,C,R,V,J,tasks=env;assert meta['parent']==digest(G)
    chunks=[];proof={}
    for s in (['30B2'] if n in (40,106) else [])+['30B3']:
        b,proof[s]=load_scores(n,s,h);chunks.extend(b)
    assert len(chunks)==N*216
    actions=read30(n,'30B0','actions.csv')
    items=read30(n,'30B0','tasks.csv')
    assert N==len(items)
    info=[];choices=[];safe=[];checks=[]
    for p in items:
        i,j=int(p['route']),int(p['task']);idx=dict(scan=n,route=i,task=j)
        keep=lambda x:int(x['task'])==j and int(x['route'])==i
        acts={x['case']:x for x in actions if keep(x)}
        frames={};fields,ok,test=context30(n,i,j,env)
        checks.extend([dict(r,route=i,empty_allowed=ok) for r in test])
        with np.load(verified30(n,'30B0',f'task{i}_{j}.npz')) as e:
            for k in KEYS:frames[k]=stats(e['v_'+k])
        permitted={'empty':ok}
        assert digest(fields['empty'])==acts['add']['less']
        for k in KEYS[1:]:
            a=acts[k];assert a['identity']==frames[k]['identity'] and a['sig']==digest(fields[k])
            permitted[k]=int(a['allowed'])
        legal=[k for k in KEYS if permitted[k]]
        assert 'add' in legal
        for k in KEYS:safe.append(dict(**idx,case=k,allowed=permitted[k],state=digest(fields[k])))
        for seed in SEEDS30:
            sub=[x for x in chunks if keep(x) and int(x['seed'])==seed]
            assert len(sub)==108
            for (st,),samples in index30(sub,'t').items():assert len(set(s['noise'] for s in samples))==1
            dd={};gg={}
            for key,v in index30(sub,'condition case').items():
                assert len(v)==4 and len({x['t'] for x in v})==4
                if key[1] in KEYS:assert all(r['rgb']==frames[key[1]]['identity'] for r in v)
                dd[key]=np.mean([float(x['region']) for x in v])
                gg[key]=np.mean([float(x['all']) for x in v])
            values={}
            for k in KEYS:
                x,y,z=[dd[m,k] for m in ['ask','still','opposite']]
                values[k]=dict(hold=float(k!='empty'),nominal=float(k!='add'),ask=x,still=y,opposite=z,
                    askstill=x-y,askopp=x-z,globalmean=gg['ask',k],flicker=frames[k]['flicker'],texture=frames[k]['texture'])
                if not ok:values[k]['hold']=float(k!='add')
                info.append(dict(**idx,seed=seed,case=k,allowed=permitted[k],**values[k]))
            for rule in ALGOS:
                choice=min(legal,key=lambda k:values[k][rule])
                choices.append(dict(**idx,seed=seed,rule=rule,case=choice,legal=len(legal),empty=ok,focus=p['focus'],
                   names='+'.join(k for k,r in meta['routes'].items() if int(r)==i),area=p['region']))
        table(d/'choice.csv',choices);table(d/'policy.csv',info);table(d/'legal.csv',safe)
        io.put(d/'progress.json',dict(choices=len(choices),task=j,route=i,elapsed=time.monotonic()-t))
        print('POLICY',n,i,j,legal,len(choices),round(time.monotonic()-t,1),flush=True)
    if checks:table(d/'guard.csv',checks)
    io.put(d/'sealed.json',dict(scan=n,files={f.name:io.sha(f) for f in d.glob('*.csv')},tasks=N,input=h,
          records=len(choices),scores=proof,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(choices),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='30B4');p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    a=p.parse_args()
    for n in a.scan:votes(n,a.out)
