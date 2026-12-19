"""Freeze a donor point set; verify only with 47,43. No reproposal or refinement."""
import argparse,gc,time
import torch,numpy as np
from . import r44_discover as D
from .r44_discover import W,P,B,R,side,sh,rec,rk,L,where,registry
FPIN='131b2dcefce3ba2d793ce1e45f6f36e547e6695c0a05e099f02250be652e5a10'
NAMES=('DepthFit','DepthCheck','OutPool')
def locked(tag,stage,digest):
    d=registry(tag,stage);rec.match(d/'verified.json',digest)
    q=rec.verify(d)['request']
    assert q['stage']==stage and q['tag']==tag and q['cameras']==list(P.PAIRS[stage])
    assert set(q['book'])==set(map(str,rec.DEV))
    for n in rec.DEV:rec.match(where(n,tag,stage)/'verified.json',q['book'][str(n)])
    return q
def selected(n,tag):
    d=where(n,tag,'check');q=rec.verify(d)
    assert q['request']['previous']==FPIN and q['request']['scan']==n
    x=rk.arr(d/'check.npz')
    assert L.digest(x)==q['digest']
    r,h=D.read(n,tag);ix=np.flatnonzero(h['chosen'])
    assert np.array_equal(ix,x['DepthFit']) and np.array_equal(ix[x['yes']],x['DepthCheck'])
    assert np.array_equal(ix[x['yes']&(h['near'][ix]>5.)],x['OutPool'])
    assert not (x['conflict']&x['yes']).any()
    return x
@torch.no_grad()
def check(n,tag,prior):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    a,h=D.read(n,tag)
    ids=np.flatnonzero(h['chosen']);xyz=B.move(h['x'][ids])
    k,e,z,truth,extra=P.actual(n,'check','D1')
    d=where(n,tag,'check')
    req=dict(scan=n,tag=tag,stage='check',fit=prior['book'][str(n)],previous=FPIN,actions=a['hash'],
        cameras=list(P.PAIRS['check']),truth=truth,places=P.CAMPIN,
        **W.protocol(__file__,D.__file__,P.__file__,side.__file__,*extra))
    if (d/'verified.json').exists():rec.verify(d,req);selected(n,tag);return
    rec.put(d/'request.json',req)
    outcome=side.ideal(xyz,k,e,z)
    result={key:sh.numpy(t) for key,t in outcome.items()}
    yes=result['yes'];away=h['near'][ids]>5.
    result.update(DepthFit=ids,DepthCheck=ids[yes],OutPool=ids[yes&away])
    rows=[];same=np.where(h['donor'][ids]==0,result['left'],result['right'])
    for j in range(24):
        t=h['task'][ids]==j
        row=dict(scan=n,task=j,selected=int(t.sum()),outside=int((t&away).sum()),matching=int((t&result['match']).sum()),
             conflict=int((t&result['conflict']).sum()),accepted=int((t&yes).sum()),novel=int((t&yes&away).sum()),
             ipsilateral=int((t&yes&same).sum()),dual=int((t&yes&result['dual']).sum()),visible=int((t&result['signal']).sum()))
        rows.append(row)
    rk.pack(d/'check.npz',**result);rec.table(d/'tasks.csv',rows)
    rec.seal(d,req,[d/k for k in ['request.json','tasks.csv','check.npz']],digest=L.digest(result),rows=rows,
        peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    selected(n,tag)
    print('D1B_VETO',n,len(ids),int(yes.sum()),int((yes&away).sum()),int((yes&same).sum()),int((yes&result['dual']).sum()),sum(r['accepted']>0 for r in rows),sum(r['novel']>0 for r in rows),flush=True)
def seal(tag,prior):
    book={};rows=[]
    for n in rec.DEV:
        d=where(n,tag,'check');v=rec.verify(d);r=v['request']
        assert r['fit']==prior['book'][str(n)] and r['commit']==W.protocol()['commit']
        assert r['cameras']==[47,43] and r['actions']==D.read(n,tag)[0]['hash']
        selected(n,tag);rows+=v['rows'];book[str(n)]=rec.sha(d/'verified.json')
    p=registry(tag,'check')
    req=dict(stage='check',book=book,previous=FPIN,tag=tag,cameras=[47,43],**W.protocol(__file__,D.__file__,P.__file__))
    rec.table(p/'tasks.csv',rows);rec.seal(p,req,[p/'tasks.csv']);rec.verify(p,req)
    print('D1B_VETO_LOCK',tag,len(rows),rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='donor1')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--seal',action='store_true')
    a=p.parse_args();prev=locked(a.tag,'fit',FPIN)
    if a.seal:assert not a.scan;seal(a.tag,prev)
    else:
        assert a.scan;R.setup()
        for n in a.scan:check(n,a.tag,prev);gc.collect();torch.cuda.empty_cache()
