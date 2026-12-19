"""Accelerate only intermediate protection tests; final full double-precision
CPU reload test is unchanged. First replay a previously accepted run exactly.
"""
from unittest.mock import patch
import csv,argparse
import numpy as np,torch
from . import r44_trial as runner,r44_rollback as U,r44_guard as G,r44_mask as F
from .r44_rollback import J,R,L,rec,sh,working,steps,brief,sparse
@torch.no_grad()
def verify(base,trial,stable,hidden,views=None):
    dom=F.Domain(base.s,trial.s,stable,'cuda')
    out=[]
    for v in steps(base,views):
        strict=hidden and v.role=='source'
        a=R.render(base.obj,v);b=R.render(trial.obj,v)
        bad,r=dom.run(a,b,strict)
        row=brief(v,r,strict,bad)
        row.update(view_sha=L.digest(R.cpu(b)),old_sha=L.digest(R.cpu(a)))
        out.append(row)
    assert out and len(out)==len({r['view'] for r in out})
    return out


@torch.no_grad()
def protect(drv,base,prior,e,stable,views=None,limit=8,exclude=()):
    assert 1<=limit<=16 and e.source==prior.s.fingerprint
    assert stable.shape==base.s.ids['uid'].shape and stable.any()
    hidden=e.kind==L.HIDDEN
    drop=set(map(int,exclude))
    if e.kind==L.REPLACE:
        # Lock immutable original stable centres even if all footprints are out of view.
        frozen=base.s.ids['uid'][stable]
        hits=np.isin(prior.s.ids['uid'][e.rows],frozen)
        drop.update(map(int,e.tasks[hits]))
    initial=sorted(drop);history=[];changes=[]
    for j in range(limit):
        tasks,who,child=G.active(prior.s,e,drop)
        if not len(tasks):break
        candidate,book=L.apply(prior.s,e,drop)
        trial=working(candidate)
        Y=sh.tensors({k:v[child] for k,v in e.content.items()})
        dom=F.Domain(base.s,trial.s,stable,'cuda')
        marked=np.zeros(len(tasks),bool);miss=0;rows=[]
        for v in steps(base,views):
            strict=hidden and v.role=='source'
            a=R.render(base.obj,v);b=R.render(trial.obj,v)
            bad,r=dom.run(a,b,strict)
            row=brief(v,r,strict,bad)
            row.update(iteration=j,actions=0,unattributed=0,events=0)
            if bad.any():
                affected,u,cnt=sparse(drv,prior,Y,v,who,bad,len(tasks))
                marked|=affected;miss+=u
                row.update(actions=int(affected.sum()),unattributed=u,events=cnt)
            rows.append(row)
        assert rows
        remove,reason=G.decide(marked,len(tasks),miss,j,limit)
        if reason=='pass':assert all(z['passed'] for z in rows)
        else:assert sum(z['bad'] for z in rows)>0
        removed=tasks[remove]
        changes.append(dict(iteration=j,proposed=len(tasks),removed=len(removed),
            reason=reason,implicated=int(marked.sum()),unattributed=miss,bad=sum(z['bad'] for z in rows),
            failures=sum(int(not z['passed']) for z in rows),rejected=removed.tolist()))
        history+=rows
        drop.update(map(int,removed))
        del Y,trial,candidate
        if reason!='remove':break
    result,stats=L.apply(prior.s,e,drop)
    final=verify(base,working(result),stable,hidden,views)
    # No usable edit can escape a failed case. The prior must itself still pass.
    if not all(r['passed'] for r in final):
        changes.append(dict(iteration=len(changes),reason='verification',rejected=sorted(set(map(int,e.tasks))-drop)))
        drop=set(map(int,e.tasks))
        result,stats=L.apply(prior.s,e,drop)
        final=verify(base,working(result),stable,hidden,views)
        assert result is prior.s and all(r['passed'] for r in final)
    assert stats['accepted']==int((~np.isin(e.tasks,sorted(drop))).sum())
    return result,dict(initial=initial,dropped=sorted(drop),history=history,rounds=changes,stats=stats,
        final=final,complete=bool(hidden),field=result.fingerprint,original=base.s.fingerprint,prior=prior.s.fingerprint)


def same(rows,f):
    with f.open(newline='') as h:z=list(csv.DictReader(h))
    assert len(rows)==len(z)
    for r,b in zip(rows,z):
        assert set(r)==set(b)
        for k,x in r.items():assert str(x)==b[k],(k,x,b[k])
    return len(rows)

@torch.no_grad()
def check(n,tag,book,pin,key):
    from . import r44_submit as S
    b=S.read(book,pin);r=b['request'];f=b['scenes'][str(n)]
    d=runner.root(n,r['edit'],r['cap'],key)
    entry=f['candidates'][key];rec.match(d/'verified.json',entry['receipt'])
    rec.verify(d)
    X=R.input_data(n,r['book'],r['key'],r['seal'])
    assert X.s.fingerprint==f['base'] and X.req==f['parent']['source']
    _,s,part=R.load_saved(R.location(n,r['parent']))
    assert s.fingerprint==f['base']
    drv=J.engine(R.location(n,tag,'44A-driver'))
    assert drv.sha==rec.read(d/'request.json')['driver']
    prior=X;checked=0;start=R.now();proof=[]
    for j in range(2):
        path=d/f'batch{j}';q=rec.read(path/'record.json')
        if q['edit'] is None:continue
        ed=L.read_edit(path/'edit.npz',q['edit'])
        assert len(q['checks'])==1 and q['checks'][0]['violations']==0 and q['reason']=='accepted'
        sub=path/'guard-0'
        old=rec.read(sub/'report.json')
        z,a=protect(drv,X,prior,ed,part['stable2'],exclude=q['initial_invisible'])
        assert z.fingerprint==q['after']==a['field']
        m=same(a.pop('history'),sub/'iterations.csv')
        w=same(a.pop('final'),sub/'final.csv')
        assert w==36 and a['dropped']==q['dropped']
        assert a=={k:v for k,v in old.items() if k!='visibility'}
        proof.append(dict(batch=j,history=m,final=w,after=z.fingerprint,rejected=len(a['dropped'])))
        prior=working(z);checked+=m+w
    assert prior.s.fingerprint==entry['field'] and checked
    result=R.location(n,tag,'44A-mask-equivalence')/key
    rec.put(result/'checked.json',dict(scan=n,seal=pin,receipt=entry['receipt'],
              views=checked,proof=proof,**R.meta(__file__,F.__file__,U.__file__,G.__file__,runner.__file__)))
    print('GUARDEQ44',n,key,checked,round(R.now()-start,3),entry['field'],flush=True)

def run():
    import sys
    if sys.argv[1]=='audit':
        p=argparse.ArgumentParser()
        p.add_argument('--scan',type=int,nargs='+',required=True,choices=rec.DEV)
        p.add_argument('--tag',required=True);p.add_argument('--book',required=True);p.add_argument('--pin',required=True)
        p.add_argument('--arms',nargs='+',required=True)
        q=p.parse_args(sys.argv[2:])
        R.setup();R.renderer.check_id()
        for n in q.scan:
            for key in q.arms:check(n,q.tag,q.book,q.pin,key)
        return
    assert sys.argv[1]=='trial'
    old=runner.code
    def stamp():
        code=old()
        for m in (__file__,F.__file__):
            path=R.Path(m).resolve();code['code'][path.name]=rec.sha(path)
        return code
    with patch.object(runner,'code',stamp),patch.object(U,'protect',protect),patch.object(sys,'argv',sys.argv[:1]+sys.argv[2:]):
        runner.main()
if __name__=='__main__':run()
