"""Round44, bounded source-only edits. No scoring imports or per-scene tuning.
A full protocol write contains the two compact deltas, both active sets, the
render checks, and a replay fingerprint tied to the exact immutable source.
"""
import argparse,gc,json,re
from pathlib import Path
import numpy as np
import torch
from . import r44_rankrun as B,r44_actions as A,r44_refit as F,r44_rollback as U
from .r44_rollback import J,R,L,rec,sh
from .r44_actions import T
from .r44_rankrun import arr,pack

def root(n,tag,budget,key):
    assert budget in T.BUDGETS and key in A.NAMES
    return R.location(n,tag,'44A-edit')/str(budget)/key

def archive(n,tag,budget,key,base):
    d=root(n,tag,budget,key)
    receipt=rec.verify(d)
    req=rec.read(d/'request.json');s=rec.read(d/'summary.json')
    assert receipt['request']==req and receipt['end']==s['end'] and receipt['net']==s['net']
    assert req['method']==key and req['cap']==budget and req['start']==base.fingerprint
    assert req['parent']['scan']==n and req['tag']==tag
    assert s['finished'] and s['root']==base.fingerprint
    cases=[rec.read(d/f'batch{j}'/'record.json') for j in (0,1)]
    field=A.resolve(d,base,cases)
    assert field.fingerprint==s['end'] and A.account(base,field)==s['account']
    return field,s

def visibility(s,samples,prior,e,drop):
    ids,tasks=A.children(prior,e,drop)
    w=F.evidence(s,ids,samples) if len(ids) else np.zeros((len(samples),0),'f4')
    bad=A.invisible(e,drop,w)
    tallies=dict(children=len(ids),tasks=len(tasks),invalid=bad.tolist(),
      support=np.bincount((w>0).sum(0),minlength=len(samples)+1).tolist(),
      minimum=float(w.max(0).min()) if w.size else None,
      mass=float(w.astype('f8').sum()))
    return bad,tallies,dict(uid=ids,task=tasks,weight=w)

def run_batch(d,drv,X,prior,stable,samples,q,j,earlier):
    tic=R.now();folder=d/f'batch{j}';folder.mkdir()
    e=A.construct(prior.s,q)
    info=dict(batch=j,before=prior.s.fingerprint,nominal=len(q.parents),
              unsupported=q.parents[~q.valid].tolist(),selection=q.digest(),edit=None,
              fit=None,checks=[],reason=None,lost_prior=[],initial_invisible=[])
    if e is None:
        info['dropped']=[];info['reason']='empty'
        out,stats=A.edits(prior.s,None,[])
    else:
        # A fit may choose step 0. The full trace and its selected step are stored.
        fitted,trace,w,summary=F.fit(prior,e,samples)
        rec.table(folder/'trace.csv',trace)
        info['fit']=summary
        info['edit']=L.save_edit(folder/'edit.npz',fitted)
        e=L.read_edit(folder/'edit.npz',info['edit'])
        assert L.digest(e.content)==L.digest(fitted.content)
        pack(folder/'fit.npz',weights=w)
        bad=A.invisible(e,[],w)
        drop=set(map(int,bad));info['initial_invisible']=sorted(drop)
        print('FIT44',X.n,d.name,j,len(e.tasks),len(drop),summary['choice'],
              trace[0]['mse'],trace[25+summary['choice']['color']]['mse'],round(R.now()-tic,3),flush=True)
        for i in range(3):
            out,c=U.protect(drv,X,prior,e,stable,exclude=sorted(drop))
            assert all(h['passed'] for h in c['final'])
            g=folder/f'guard-{i}'
            if c['history']:rec.table(g/'iterations.csv',c.pop('history'))
            else:c.pop('history')
            rec.table(g/'final.csv',c.pop('final'))
            drop=set(map(int,c['dropped']))
            bad,wstat,values=visibility(out,samples,prior.s,e,drop)
            c['visibility']=wstat
            pack(g/'surviving.npz',**values)
            rec.put(g/'report.json',c)
            info['checks'].append(dict(cycle=i,remaining=c['stats']['net'],
                violations=len(bad),rounds=[a['reason'] for a in c['rounds']]))
            print('GUARD44',X.n,d.name,j,info['checks'][-1],round(R.now()-tic,3),flush=True)
            if not len(bad):break
            drop.update(map(int,bad))
        if len(bad):
            drop=set(map(int,e.tasks));info['reason']='visibility-retries'
        elif earlier is not None and len(drop)<len(e.tasks):
            e0,drop0=earlier
            bad0,proof0,_=visibility(out,samples,X.s,e0,drop0)
            info['prior_visibility']=proof0
            if len(bad0):
                drop=set(map(int,e.tasks));info['reason']='lost-prior-support'
                info['lost_prior']=bad0.tolist()
        if info['reason'] is None:
            info['reason']='accepted' if len(drop)<len(e.tasks) else 'all-rejected'
        info['dropped']=sorted(drop)
        out,stats=A.edits(prior.s,e,info['dropped'])
        if info['reason'] in ('visibility-retries','lost-prior-support'):
            assert out is prior.s
        else:assert out.fingerprint==c['field']
        back,undo=A.edits(prior.s,e,e.tasks)
        assert back is prior.s and undo['net']==0
    info.update(stats=stats,after=out.fingerprint,seconds=R.now()-tic)
    rec.put(folder/'record.json',info)
    assert rec.read(folder/'record.json')==info
    return out,info,e

def evidence_for_replay(d,X,reloaded,samples,cases):
    pri=X.s;valid=0;events=0
    for j,q in enumerate(cases):
        if not q['edit']:continue
        folder=d/f'batch{j}'
        e=L.read_edit(folder/'edit.npz',q['edit'])
        bad,wstat,t=visibility(reloaded,samples,pri,e,q['dropped'])
        assert not len(bad)
        valid+=wstat['tasks'];events+=wstat['children']
        pack(folder/'final-evidence.npz',**t)
        rec.put(folder/'final-evidence.json',wstat)
        pri,_=L.apply(pri,e,q['dropped'])
    assert pri.fingerprint==reloaded.fingerprint
    return valid,events

def same_protected(X,z,stable,d,records):
    rendered=U.verify(X,U.working(z),stable,False)
    assert len(rendered)==36 and all(j['passed'] for j in rendered)
    assert sum(j['stable'] for j in rendered)==records
    rec.table(d/'reload.csv',rendered)
    keys=['hits','ids','z','bad']
    assert all(not any(x[k] for k in keys) for x in rendered)
    group={}
    for role in ('source','near'):
        rows=[x for x in rendered if x['role']==role]
        group[role]={k:sum(x[k] for x in rows) for k in ['stable','gained','lost','swapped','all_z']}
        group[role].update({k:max(x[k] for x in rows) for k in ['alpha','rgb','all_alpha','all_rgb']})
    return group

def code():
    return R.meta(__file__,*[x.__file__ for x in (B,A,F,U,T,A.A,U.G,U.J,U.J.O,U.J.S,R)])

def one(drv,X,part,lock,h,values,order,samples,name,budget,tag):
    d=root(X.n,tag,budget,name)
    target=d/'verified.json'
    selected=A.propose(X,part,values,order,name,budget)
    req=dict(parent=lock,start=X.s.fingerprint,method=name,cap=budget,tag=tag,driver=drv.sha,
        selection=selected.digest(),mode=selected.mode,grow=selected.grow,
        **code())
    if target.exists():
        rec.verify(d,req);archive(X.n,tag,budget,name,X.s)
        print('REUSE44EDIT',X.n,name,budget,flush=True);return
    assert not d.exists(),f'Incomplete attempt retained: {d}'
    torch.cuda.reset_peak_memory_stats()
    tic=R.now();rec.put(d/'request.json',req)
    pack(d/'selection.npz',**selected.items())
    stable=part['stable2'];states=[];prior=X;prev=None
    for j in (0,1):
        out,detail,e=run_batch(d,drv,X,prior,stable,samples,selected.batch(j),j,prev)
        states.append(detail)
        if j==0:
            prior=U.working(out)
            if e is not None and detail['stats']['accepted']:prev=e,detail['dropped']
    fitting=R.now()-tic
    replay=A.resolve(d,X.s,[rec.read(d/f'batch{j}'/'record.json') for j in (0,1)])
    assert replay.fingerprint==out.fingerprint
    total=A.account(X.s,replay)
    net,children=evidence_for_replay(d,X,replay,samples,states)
    assert net==total['net']==sum(b['stats']['net'] for b in states)
    assert children==total['created'] and net<=len(selected.parents)<=budget
    assert len(selected.parents)==len(set(map(int,selected.parents)))
    assert sum(b['stats']['operations']+len(b['unsupported']) for b in states)==len(selected.parents)
    guard=same_protected(X,replay,stable,d,h['rays'])
    summary=dict(scan=X.n,method=name,budget=budget,finished=True,root=X.s.fingerprint,end=replay.fingerprint,
        requested=len(selected.parents),eligibility=int(selected.valid.sum()),account=total,
        guard=guard,net=net,proposed=sum(b['stats']['proposed'] for b in states),
        initial_invisible=sum(len(b['initial_invisible']) for b in states),
        rejected=sum(len(b['dropped']) for b in states),fitting_and_audit=fitting,
        fit_seconds=sum(b['fit']['seconds'] for b in states if b['fit']),elapsed=R.now()-tic,
        peak=torch.cuda.max_memory_allocated(),batches=[q['reason'] for q in states])
    assert summary['rejected']+net==summary['eligibility']
    rec.put(d/'summary.json',summary)
    rec.seal(d,req,sorted(f for f in d.rglob('*') if f.is_file()),end=summary['end'],net=net)
    _,proof=archive(X.n,tag,budget,name,X.s)
    assert proof==summary
    print('EDIT44',X.n,name,budget,len(selected.parents),summary['eligibility'],net,
          round(summary['elapsed'],2),rec.sha(target),flush=True)

def real(n,a):
    X,part,lock=B.ctx(n,a)
    src=B.tally_path(n,a.tag)
    pin=rec.sha(src/'verified.json');v=rec.verify(src)
    assert all(v['request'][k]==x for k,x in lock.items())
    values,order=B.replay_data(X,part,src)
    assert v['eligible']==len(values['parent'])
    h=rec.read(R.location(n,a.parent)/'verified.json',lock['parent'])
    samples=F.examples(X)
    print('DATA44',n,len(values['parent']),len(samples),X.s.fingerprint,flush=True)
    drv=J.engine(R.location(n,a.output,'44A-driver'))
    assert drv.sha==v['game']
    J.arithmetic(drv)
    for key in a.arms:
        one(drv,X,part,dict(**lock,votes=pin),h,values,order,samples,key,a.budget,a.output)
        gc.collect();torch.cuda.empty_cache()
def main():
    p=argparse.ArgumentParser()
    for j in ('tag','parent','book','key','seal','output'):p.add_argument('--'+j,required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--budget',type=int,choices=T.BUDGETS,default=25401)
    p.add_argument('--arms',nargs='+',choices=A.NAMES,required=True)
    a=p.parse_args()
    assert all(re.fullmatch(r'[a-zA-Z0-9]+',t) for t in (a.tag,a.parent,a.output))
    assert len(set(a.arms))==len(a.arms) and len(a.scan)==len(set(a.scan))
    R.setup();R.renderer.check_id()
    for n in a.scan:real(n,a);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
