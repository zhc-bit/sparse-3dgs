"""No DTU: check the ordered replacement arithmetic against the real renderer."""
import argparse,re,math
import torch,numpy as np
from . import r44_signedgpu as J, r44_testreal as T
from .r44_signedgpu import R,L,S,P,sh,rec
@torch.no_grad()
def trial(drv,l,atten):
    X,_=T.invent(l)
    # Change opacity and remove sample sites to produce misses without ground truth.
    base=X.s.field;gen=np.random.default_rng(440199)
    n=len(base['xyz']);scrim=gen.choice([.09,.27,.55,1],n,p=[.18,.15,.17,.50])
    field={k:v.copy() for k,v in base.items()};field['axis']*=scrim[:,None]*atten
    X.s=L.start(field);X.obj=R.gpu(X.s)
    rows=np.sort(gen.permutation(n)[:n//3]);L0=len(rows)
    item,children=J.children(X,rows)
    owner,rank=J.make(n,rows,24)
    group=[]
    for vi,v in enumerate(X.work):
        r,att,diag=J.pairs(drv,X,v,children)
        score,rep,cost=J.evaluate(drv,r,att,n,owner,rank)
        a,q=sh.numpy(score),sh.numpy(rep)
        ids=np.arange(L0);k=L0//4
        z=gen.permutation(L0)
        subsets=dict(Keep=[],All=ids,Uniform=z[:k],
                     AddOnly=np.lexsort((z,-a[0]))[:k],Gain=np.lexsort((z,-a[1]))[:k],
                     Signed=np.lexsort((z,a[2]-a[1]))[:k])
        alt=J.replay(drv,r,owner,n,cost,list(subsets.values()))
        assert torch.equal(alt[0],rep[:,0].bool()) and torch.equal(alt[1],rep[:,1].bool())
        y=R.render(X.obj,v);original=y['id']>=0
        eta=J.compare_hits(rep[:,2].bool(),r['aa']>=.5)
        assert eta['disagree']<=max(1,eta['target']*.002)
        for i,(name,idx) in enumerate(subsets.items()):
            keep=np.ones(L0,bool);keep[idx]=False
            after,stats=L.apply(X.s,item,ids[keep])
            assert stats['net']==len(idx)
            got=R.render(R.gpu(after),v)
            hit=got['id']>=0
            stat=J.compare_hits(alt[i],hit)
            drop=original&~hit;rise=hit&~original
            uid0=P.physical(R.cpu(y),X.s);uid=P.physical(R.cpu(got),after)
            touch=J.conflicts(drv,r,owner,drop|rise,L0)
            matched=int(touch[J.I(idx).long()].sum()) if len(idx) else 0
            if name=='Keep':
                assert all(torch.equal(got[k],y[k]) for k in y)
            assert stat['disagree']<=max(1,hit.numel()*.001),stat
            assert np.array_equal(np.where((uid0>=0)^(uid>=0)),np.where(sh.numpy(drop|rise)))
            if int((drop|rise).sum())>stat['disagree']+int((original.flatten()!=alt[0]).sum()):
                assert matched>0
            group.append(dict(degree=l,atten=atten,view=vi,rule=name,count=len(idx),
                 before=int(original.sum()),gained=int(rise.sum()),lost=int(drop.sum()),
                 exchanged=int(np.sum((uid0>=0)&(uid>=0)&(uid0!=uid))),
                 append_drift=eta['disagree'],credited_add=float(a[0,idx].sum()/16),
                 credited_net=float((a[1,idx]-a[2,idx]).sum()/16),touch=matched,
                 screen=int(diag['screen']),changed=diag['changed'],events=diag['events'],
                 exact_old=int(q[:,0].sum()),active=int(q[:,7].sum()),**stat))
    return group
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    args=p.parse_args();assert re.fullmatch('[a-zA-Z0-9_-]+',args.tag)
    R.setup();R.renderer.check_id()
    d=rec.base(44)/'reports'/'signed-render'/args.tag
    req=dict(tag=args.tag,seeds=[440129,440199],**R.meta(__file__,J.__file__,J.O.__file__,S.__file__,T.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE44J',args.tag);return
    rec.put(d/'request.json',req)
    drv=J.engine(d)
    rows=J.arithmetic(drv)
    rec.table(d/'scalar.csv',rows)
    print('COUNTER44',len(rows),sum(r['N'] for r in rows),sum(r['events'] for r in rows),drv.sha,flush=True)
    allrows=[]
    for l in (0,3):
        for atten in [.19,.31,.5,1.]:
            ans=trial(drv,l,atten)
            print('MODEL44',l,atten,len(ans),sum(x['disagree'] for x in ans),
                sum(x['lost'] for x in ans),sum(x['gained'] for x in ans),flush=True)
            allrows+=ans
    assert len(allrows)==144
    rec.table(d/'render.csv',allrows)
    sums=[]
    for key in ('Keep','All','Uniform','AddOnly','Gain','Signed'):
        a=[x for x in allrows if x['rule']==key]
        assert len(a)==24
        q={k:sum(x[k] for x in a) for k in ('pred','target','disagree','before','lost','gained','credited_add','credited_net')}
        q.update(rule=key,rows=len(a),net=q['target']-q['before'])
        assert q['net']==q['gained']-q['lost']
        if key=='All':assert q['credited_net']==q['pred']-sum(x['exact_old'] for x in a)
        print('SIGNED44',key,q['lost'],q['gained'],q['net'],q['credited_net'],q['disagree'],flush=True)
        sums.append(q)
    rec.table(d/'summary.csv',sums)
    rec.seal(d,req,[d/p for p in ('request.json','scalar.csv','render.csv','summary.csv')],
             cases=len(allrows),ptx=drv.sha,arithmetic=len(rows))
    rec.verify(d,req);print('LOCK44J',args.tag,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':main()
