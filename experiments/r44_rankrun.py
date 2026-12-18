"""Source-only split scoring under 72 fixed cameras with per-ray subset replay.
No read of the evaluation datasets. Reuse the sealed support of r44_real.
"""
import argparse,gc,time,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from . import r44_place as A, r44_signedgpu as J
from .r44_signedgpu import R,L,S,P,sh,rec
def pack(f,**arr):
    with rec.produce(f) as z:np.savez_compressed(z,**arr)
def arr(f):
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def ctx(n,args):
    src=R.location(n,args.parent)
    pin=rec.sha(src/'verified.json')
    q,z,f=R.load_saved(src)
    X=R.input_data(n,args.book,args.key,args.seal)
    assert all(X.req[k]==q['request'][k] for k in X.req)
    assert z.fingerprint==X.s.fingerprint and len(X.virtual)==72
    return X,f,dict(scan=n,parent=pin,source=X.req,partition=q['partition'],stage=args.tag,base=args.parent)
def env():
    return R.meta(__file__,A.__file__,J.__file__,J.O.__file__,S.__file__,R.__file__)
def tally_path(n,tag):return R.location(n,tag,'44A-vote')
def trial_path(n,tag):return R.location(n,tag,'44A-subset')
def grab(X,part):
    t,proof,counts=A.pool(X,part)
    assert len(t)>0,('no candidates',counts)
    item,g=J.children(X,t)
    x,y=J.make(len(X.s.field['xyz']),t,X.n)
    assert np.array_equal(A.children(X.s.field,t,.5).reshape(-1,3),item.content['xyz'])
    return SimpleNamespace(X=X,f=part,rows=t,proof=proof,counts=counts,edit=item,g=g,owner=x,rank=y,
        n=len(X.s.field['xyz']),L=len(t))
def test_subsets(driver,data,r,att,chosen):
    # Re-evaluate only hard subsets. The cooperative scores are never a substitute.
    t,q,cost=J.evaluate(driver,r,att,data.n,data.owner,data.rank)
    o=J.subset(driver,r,data.owner,data.n,cost,chosen)
    return t,q,o

@torch.no_grad()
def coverage(driver,X,p,d,req,budgets,logevery=6):
    tic=R.now()
    info=grab(X,p)
    rankhash=R.digest(info.rank);active=len(info.rows)
    rec.put(d/'request.json',req)
    pack(d/'source-filter.npz',**info.proof)
    pack(d/'poses.npz',K=np.stack([v.k for v in X.virtual]),E=np.stack([v.e for v in X.virtual]))
    full,meta=L.apply(X.s,info.edit)
    assert meta['net']==info.L
    complete=R.gpu(full)
    count=np.zeros((3,active),'i8')
    files=['request.json','source-filter.npz','poses.npz']
    metrics=[]
    for i,v in enumerate(X.virtual):
        folder=d/'camera'/v.key
        path=folder/'verified.json'
        cfg=dict(i=i,view=v.key,protocol=rec.sha(d/'request.json'),rank=rankhash,
                 subset=L.digest(dict(rows=info.rows)),result=full.fingerprint,device=driver.sha)
        if not path.exists():
            rec.put(folder/'request.json',cfg)
            t0=R.now()
            r,att,t=J.pairs(driver,X,v,info.g)
            a,q,c=J.evaluate(driver,r,att,info.n,info.owner,info.rank)
            # Evaluate untouched and fully replaced fields directly. Treat mismatches
            # as numerical diagnostics. Never use proxy masks in protection tests.
            before=R.render(X.obj,v)['id']>=0
            after=R.render(complete,v)['id']>=0
            aa=J.compare_hits(q[:,0].bool(),before)
            bb=J.compare_hits(q[:,1].bool(),after)
            cc=J.compare_hits(q[:,2].bool(),r['aa']>=.5)
            lim=max(1.,q.shape[0]*.001)
            assert max(z['disagree'] for z in (aa,bb,cc))<=lim,(i,aa,bb,cc)
            t.update(view=v.key,idx=i,role=v.role,source=v.source,
                      **{x+'_'+k:u for x,obs in [('initial',aa),('edit',bb),('add',cc)] for k,u in obs.items()},
                      gained=int((~before&after).sum()),lost=int((before&~after).sum()),
                      active=int(q[:,7].sum()),mixed=int(((q[:,3]>0)&(q[:,4]>0)).sum()),
                      up=int(q[:,3].sum()),down=int(q[:,4].sum()),bonus=int(q[:,5].sum()))
            assert t['gained']-t['lost']==bb['target']-aa['target']
            x=sh.numpy(a)
            keep=np.flatnonzero(x.any(0))
            pack(folder/'sparse.npz',idx=keep.astype('i4'),tally=x[:,keep])
            rec.seal(folder,cfg,[folder/'request.json',folder/'sparse.npz'],row=t,seconds=R.now()-t0)
            del r,att,a,q,c,before,after
        obj=rec.verify(folder,cfg)
        vals=arr(folder/'sparse.npz')
        idx=vals['idx']
        assert len(np.unique(idx))==len(idx) and np.all((idx>=0)&(idx<active))
        t=obj['row']
        assert vals['tally'].shape==(3,len(idx))
        assert np.array_equal(vals['tally'].sum(1),[t[k] for k in ('bonus','up','down')])
        count[:,idx]+=vals['tally']
        metrics.append(t)
        files.append(str(path.relative_to(d)))
        if (i+1)%logevery==0:print('COUNTS44',X.n,i+1,len(info.rows),int(count[1].sum()-count[2].sum())//16,
            round(R.now()-tic,3),flush=True)
    assert (count[1].sum()-count[2].sum())==16*sum(t['edit_pred']-t['initial_pred'] for t in metrics)
    values,ranking=A.placement(X.n,X.s.field,p,info.rows,count)
    rows,overlap=A.disclosure(values,ranking,budgets)
    pack(d/'scores.npz',**values)
    # Save only the part that can enter one of the requested budgets.
    pack(d/'ranking.npz',**{k:z[:max(budgets)].astype('i4') for k,z in ranking.items()})
    rec.table(d/'selections.csv',rows);rec.table(d/'overlap.csv',overlap);rec.table(d/'virtual.csv',metrics)
    files.extend(['scores.npz','ranking.npz','selections.csv','overlap.csv','virtual.csv'])
    check=dict(root=X.s.fingerprint,edits=full.fingerprint,game=driver.sha,permutations=rankhash,
        support=info.counts,order=list(ranking),frozen=L.digest(values),eligible=len(info.rows),
        elapsed=R.now()-tic,device_peak=torch.cuda.max_memory_allocated(),voting_seconds=sum(
            rec.read(d/'camera'/v.key/'verified.json')['seconds'] for v in X.virtual))
    rec.seal(d,req,[d/k for k in files],**check)
    print('VOTE44',X.n,len(X.virtual),active,len(ranking['PositiveOnly']),rec.sha(d/'verified.json'),flush=True)
    return check

def replay_data(X,part,src):
    z=rec.verify(src)
    assert z['root']==X.s.fingerprint
    values=arr(src/'scores.npz')
    assert L.digest(values)==z['frozen']
    rows=values['parent']
    t=np.rint(np.stack([values[k] for k in ('Append','Gain','loss')])*16).astype('i8')
    check,order=A.placement(X.n,X.s.field,part,rows,t)
    assert L.digest(check)==z['frozen']
    log=arr(src/'ranking.npz')
    assert list(order)==z['order'] and set(order)==set(log)
    for k,v in log.items():np.testing.assert_array_equal(order[k][:len(v)],v)
    return values,log
def selected_subsets(x,order,budgets):
    names=[];items=[]
    for lim in budgets:
        for k,v in order.items():
            names.append((lim,k));items.append(A.prefix(v,lim))
    return names,items,J.cropmask(items,x.L)
def chosen_edit(info,idx):
    if not len(idx):return info.X.s
    need=np.ones(info.L,bool);need[idx]=False
    return L.apply(info.X.s,info.edit,np.flatnonzero(need))[0]

@torch.no_grad()
def evaluate(driver,X,p,src,d,req,budgets,logevery=6):
    tic=R.now()
    data=grab(X,p)
    rec.put(d/'request.json',req)
    z=rec.verify(src);vals,order=replay_data(X,p,src)
    assert z['game']==driver.sha and R.digest(data.rank)==z['permutations']
    assert np.array_equal(data.rows,vals['parent'])
    labels,groups,sel=selected_subsets(data,order,budgets)
    groupsums=[vals['Signed'][q].sum() for q in groups]
    metrics=[];files=['request.json'];device_fields={}
    # An independent true forward is required at the primary budget. Avoid
    # storing dense per-trial fields for these diagnostic renders.
    check=budgets[1]
    for (lim,key),ids in zip(labels,groups):
        if lim==check:device_fields[key]=R.gpu(chosen_edit(data,ids))
    for i,v in enumerate(X.virtual):
        folder=d/'camera'/v.key
        cfg=dict(i=i,view=v.key,source=rec.sha(src/'verified.json'),device=driver.sha,
                 protocol=rec.sha(d/'request.json'),permutation=z['permutations'])
        if not (folder/'verified.json').exists():
            rec.put(folder/'request.json',cfg)
            r,att,diag=J.pairs(driver,X,v,data.g)
            score,report,hits=test_subsets(driver,data,r,att,sel)
            old=R.render(X.obj,v)['id']>=0
            predicted=report[:,0].bool()
            ref=src/'camera'/v.key;rec.verify(ref)
            item=arr(ref/'sparse.npz');a=sh.numpy(score)
            assert np.array_equal(np.flatnonzero(a.any(0)),item['idx'])
            assert np.array_equal(a[:,item['idx']],item['tally'])
            stats=[]
            for j,((lim,arm),take) in enumerate(zip(labels,groups)):
                hit=hits[j]
                row=dict(view=v.key,idx=i,role=v.role,method=arm,budget=lim,n=len(take),
                   predicted_before=int(predicted.sum()),predicted_after=int(hit.sum()),
                   added=int((~predicted&hit).sum()),removed=int((predicted&~hit).sum()),
                   base=int(old.sum()),actual=None,gain=None,loss=None,disagree=None)
                if lim==check:
                    other=R.render(device_fields[arm],v)['id']>=0
                    err=J.compare_hits(hit,other)
                    row.update(actual=err['target'],gain=int((~old&other).sum()),loss=int((old&~other).sum()),
                               disagree=err['disagree'])
                    assert (row['gain']-row['loss'])==row['actual']-row['base']
                    assert row['disagree']<=max(1,v.height*v.width*.001),row
                stats.append(row)
            rec.seal(folder,cfg,[folder/'request.json'],rows=stats)
            del r,att,score,report,hits
        stamp=folder/'verified.json';files.append(str(stamp.relative_to(d)))
        rows=rec.verify(folder,cfg)['rows']
        assert [(r['budget'],r['method']) for r in rows]==labels
        metrics+=rows
        if (i+1)%logevery==0:print('SUBSETS44',X.n,i+1,round(R.now()-tic,3),flush=True)
    out=[]
    for j,(lim,k) in enumerate(labels):
        a=[r for r in metrics if r['method']==k and r['budget']==lim]
        assert len(a)==len(X.virtual)
        q=dict(budget=lim,method=k,n=len(groups[j]),credit=float(groupsums[j]))
        for key in ('added','removed','actual','gain','loss','disagree'):
            q[key]=sum(r[key] for r in a) if a[0][key] is not None else None
        q.update(net=q['added']-q['removed'],true_net=q['gain']-q['loss'] if lim==check else None)
        out.append(q)
        if lim==check:print('NET44',X.n,k,q['n'],q['credit'],q['net'],q['true_net'],q['disagree'],flush=True)
    rec.table(d/'rows.csv',metrics);rec.table(d/'summary.csv',out)
    files+=['rows.csv','summary.csv']
    rec.seal(d,req,[d/f for f in files],views=len(X.virtual),rows=len(metrics),
             seconds=R.now()-tic,device_peak=torch.cuda.max_memory_allocated())
    print('SUBMIT44',X.n,len(out),rec.sha(d/'verified.json'),flush=True)
    return out

def run(n,args):
    torch.cuda.reset_peak_memory_stats()
    X,p,req=ctx(n,args)
    vote=args.action=='vote'
    src=tally_path(n,args.tag)
    d=src if vote else trial_path(n,args.tag)
    extra=None if vote else rec.sha(src/'verified.json')
    req=dict(**req,**env(),action=args.action,tally=extra,budget=list(A.BUDGET),type='source-coverage')
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE44',n,args.action);return
    drv=J.engine(d)
    J.arithmetic(drv)
    if vote:coverage(drv,X,p,d,req,A.BUDGET)
    else:evaluate(drv,X,p,src,d,req,A.BUDGET)
    rec.verify(d,req)
def dry(args):
    from . import r44_testreal as T
    X,_=T.invent(1)
    X.n=24
    part,_=R.observe(X)
    X.virtual=[]
    # These are only the synthetic cameras. Enforce the same geometry and no target access.
    for i,v in enumerate(X.work):
        for j,offset in enumerate((.025,.071)):
            e=v.e.copy();e[1,3]+=offset
            X.virtual.append(P.View(f'virtual-test-{i}-{j}',v.k,e,v.height,v.width,'vote',v.source))
    root=rec.base(44)/'reports'/'ranking-dry'/args.tag
    src=root/'vote';dst=root/'subset'
    budgets=(13,39,79)
    drv=J.engine(root)
    req=dict(**env(),test=True,tag=args.tag,budget=list(budgets))
    if not (src/'verified.json').exists():coverage(drv,X,part,src,req,budgets,1)
    rec.verify(src,req)
    req=dict(**req,source=rec.sha(src/'verified.json'))
    if not (dst/'verified.json').exists():evaluate(drv,X,part,src,dst,req,budgets,1)
    rec.verify(dst,req)
    print('RANK_TEST44',rec.sha(src/'verified.json'),rec.sha(dst/'verified.json'),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('vote','subset','test'))
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    for f in ('tag','book','key','parent','seal'):p.add_argument('--'+f)
    q=p.parse_args()
    assert q.tag and q.tag.isalnum() and q.tag.isascii()
    R.setup();R.renderer.check_id()
    if q.action=='test':return dry(q)
    assert q.scan and all((q.book,q.key,q.parent,q.seal))
    for n in q.scan:run(n,q);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
