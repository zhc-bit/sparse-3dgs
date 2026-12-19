"""Paired R46B3 readout. Reuse the R46A1 scoring path and replace only the state interface."""
from . import r46_splitlock as H,r46_moveviews as X,r46_movevolume as V
from .r46_splitlock import Z,G,T,R,P,F,L,rec,torch,np,cv2,gc,argparse,Path,vote,METHODS,SIX,PARENTS,CAP,time
from contextlib import ExitStack
from unittest.mock import patch
def dest(a,t,n,sub='views2'):
    assert n in SIX and a in PARENTS and t.isalnum() and sub in ('views2','volume')
    return rec.checked(rec.base(46)/'results'/('46B-split'+sub)/a/t/f'scan{n}')
def prepare(n,a,t,h):
    s=H.locked(a,t,h)['scenes'][str(n)]
    d=G.place(n,a,'move1');rec.match(d/'verified.json',s['source']);v,state,part=R.load_saved(d)
    assert s['parent']==state.fingerprint
    p,med,q,_=G.files(n,a);assert q['files']['median.npz']==s['median']
    with np.load(med,allow_pickle=False) as f:K,E,Z0=[f[k] for k in ('K','E','z')]
    base=R.gpu(state);models={};ids={};records=[]
    for key in METHODS:
        item=s['branches'][key]
        out,r,w=Z.replay(n,a,t,key,state)
        rec.match(w/'verified.json',item['receipt'])
        assert item['identity']==out.fingerprint and r['net']==item['net']
        models[key]=R.gpu(out);ids[key]=out.ids
        for j,(k,e,z) in enumerate(zip(K,E,Z0)):
            u=P.View('work',k,e,504,672,'source',rec.INPUTS[j])
            original=R.cpu(R.render(base,u))['z'];assert original.tobytes()==z.tobytes()
            trial=R.cpu(R.render(models[key],u))['z'];m=int((trial!=original).sum())
            records.append(dict(scan=n,aperture=a,key=key,view=rec.INPUTS[j],median=s['median'],before=X.V.msha(torch.as_tensor(original)),
                                after=X.V.msha(torch.as_tensor(trial)),changed=m))
    return s,base,models,ids,records,K,E,Z0
def run(n,arm,t,h):
    protocol=G.protocol;archive=X.V.archive
    def only_figure(d,o,pic):
        return archive(d,o,pic) if int(d.name[1:]) in X.FIG else {}
    def proto(*f):return protocol(__file__,Z.__file__,H.__file__,T.__file__,vote.__file__,*f)
    with ExitStack() as stack:
        for obj,k,v in [(X,'resources',prepare),(X,'ARMS',METHODS),(X,'live',lambda parent,cam,obj,key:R.render(obj,cam)),(X,'dst',dest),
           (G,'protocol',proto),(V,'METHODS',['Parent',*METHODS]),(V,'GRID',['1c']),(X.V,'archive',only_figure)]:
            stack.enter_context(patch.object(obj,k,v))
        X.score(n,arm,t,h)
        gc.collect();torch.cuda.empty_cache()
        V.run(n,arm,t,h)
    # Same cameras, unchanged parent; the extracted parent cloud must replay bitwise.
    p=X.dst(arm,'move1',n,'volume')/'1c/Parent/verified.json'
    q=dest(arm,t,n,'volume')/'1c/Parent/verified.json'
    prev=rec.read(p)['request'];current=rec.read(q)['request']
    assert all(prev[k]==current[k] for k in ['scan','aperture','arm','grid','signature','cameras'])
    print('PAIRED_SPLIT',n,arm,rec.sha(q),flush=True)
if __name__=='__main__':X.main(run)
