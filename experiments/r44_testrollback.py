"""Real CUDA rollback, synthetic data only. No trained or target observations."""
import argparse,re
import numpy as np
import torch
from . import r44_rollback as U,r44_testreal as T
from .r44_rollback import R,J,L,G,rec,sh

@torch.no_grad()
def trial(drv,l,d):
    X,rows=T.invent(l)
    frozen,_=R.observe(X);stable=frozen['stable2']
    assert stable.sum()>1500 and len(rows)==36
    actions=[]
    # The first hidden task is an invalid occluder, the second outside the frustum.
    # The second is a diagnostic sentinel, never an eligible experimental addition.
    field={k:np.concatenate([x[rows],x[rows]]) for k,x in X.s.field.items()}
    field['xyz'][:36]*=.78;field['scale'][:36]*=.78
    field['axis'][:36]=.84;field['color'][:36]=.02
    field['xyz'][36:,0]+=7.
    tasks=np.repeat([73,91],36)
    actions.append(('hidden',L.append(X.s,field,tasks,hidden=True)))
    actions.append(('grow',L.append(X.s,field,tasks,np.tile(rows,2))))
    # Deliberately protect only a sparse subset while testing partial conflicts.
    edits=L.split(X.s,rows,np.arange(36)+100,'Area')
    actions.append(('replace',edits))
    test=[]
    for key,e in actions:
        if key=='replace':
            stable0=stable.copy();stable0[rows]=False
        else:stable0=stable
        result,q=U.protect(drv,X,X,e,stable0,X.work)
        if key in ('hidden','grow'):
            assert q['dropped']==[73] and q['stats']['net']==36
            assert q['rounds'][0]['bad']>0 and q['rounds'][0]['unattributed']==0
            assert q['rounds'][-1]['reason']=='pass'
        else:
            assert q['rounds'] and q['rounds'][0]['bad']>0
            assert q['rounds'][0]['unattributed']==0
        restored,_=L.apply(X.s,e,q['dropped']);assert result.fingerprint==restored.fingerprint
        assert all(r['passed'] for r in q['final'])
        f=d/f'{key}-L{l}.json';rec.put(f,q)
        test.append(dict(name=key,degree=l,net=q['stats']['net'],requests=len(e.tasks),stages=len(q['rounds']),
             failures=q['rounds'][0]['bad'],unknown=sum(x['unattributed'] for x in q['history']),
             final=sum(x['bad'] for x in q['final']),file=f.name,sha=rec.sha(f)))
        print('ROLL44',l,key,*[test[-1][k] for k in ('net','stages','failures','unknown','final')],flush=True)
    return test
def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);q=p.parse_args()
    assert re.fullmatch('[a-zA-Z0-9]+',q.tag)
    R.setup();R.renderer.check_id()
    d=rec.base(44)/'reports'/'rollback-dry'/q.tag
    req=dict(tag=q.tag,seed=440129,**R.meta(__file__,G.__file__,U.__file__,J.__file__,J.O.__file__,T.__file__,R.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE44',q.tag);return
    rec.put(d/'request.json',req);drv=J.engine(d);results=[]
    for l in (0,3):results+=trial(drv,l,d)
    assert len(results)==6
    rec.table(d/'summary.csv',results)
    rec.seal(d,req,[d/'request.json',d/'summary.csv']+[d/x['file'] for x in results],
        ptx=drv.sha,tests=results)
    rec.verify(d,req);print('GUARD44',q.tag,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':main()
