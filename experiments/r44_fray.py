"""44F3. Immutable volume-centre test of the D2c RGB pipeline.
Run one stage at a time. Independent referee runs only after RGB veto records seal.
"""
from contextlib import ExitStack
from unittest.mock import patch
from . import r44_rayguard as G,r44_fdonor as D
from .r44_rayguard import F,W,P,R,L,rec,rk,sh,B,side,np,torch,cv2,gc,argparse
from pathlib import Path
import csv,time
TAG='rayF3'
F2FIT='55f4ee5a22ffd5e6bd09b048105a6defc551ae5f827a307fbfc28609b58907da'
F2CHECK='729b36a7fb3821cf5c8cb10f71280e62196e2ae3ee33bff7b4034c419ac6f2e0'
F2FINAL='1ea185187e3fe48e67a90db34ad0e93fd450c6cfad12c558a6a6d01e96bd14af'
def fitref():
    d=F.book(TAG);doc=rec.verify(d);v=doc['request']
    assert v['balls']==D.PIN and v['tag']==TAG and v['cameras']==[46,42]
    for n in rec.DEV:
        rec.match(F.where(n,TAG)/'verified.json',v['book'][str(n)])
        a,b=F.payload(n,TAG)
        assert a['request']['balls']==D.PIN
        assert np.array_equal(b['centres'],D.region(n,D.BALLS,D.PIN)['xyz'].astype('f8'))
    return rec.sha(d/'verified.json')
def sealof(k):
    d=G.folder(TAG,k);pin=rec.sha(d/'verified.json');v=G.lock(TAG,k,pin)
    assert v['balls']==D.PIN
    for n in rec.DEV:
        a=rec.verify(G.where(n,TAG,k))
        assert a['request']['balls']==D.PIN and a['request']['fit']==G.FIT
    return pin
def redirect(stack):
    # Original guard uses the frozen "rayfit1" key. Only map its read paths.
    def convert(t):
        assert t in ('rayfit1',TAG)
        return TAG
    old=F.where;book=F.book
    stack.enter_context(patch.object(F,'where',lambda n,t:old(n,convert(t))))
    stack.enter_context(patch.object(F,'book',lambda t:book(convert(t))))
@torch.no_grad()
def visible(n,book):
    # Previously locked F2 privileged data; no camera from the 21 held-out views.
    r,h=D.D.read(n,D.TAG);key='Low' if n==37 else 'Mid'
    d=rec.base(44)/f'results/44F-protected/scan{n}/protectedF2'/key
    rec.match(d/'verified.json',book['files'][str(n)+'-'+key]);proof=rec.verify(d)
    assert proof['request']['regions']==D.PIN
    g=B.restore(rk.arr(d/'addition.npz'));idx=sh.numpy(g['ix']).astype(int)
    assert np.array_equal(sh.numpy(g['row']),h['id'][idx]) and np.array_equal(sh.numpy(g['layer'][0]),h['x'][idx])
    assert len(idx)==int(proof['summary']['retained'])
    chk=D.C.selected(n,D.TAG)
    fit=chk['DepthFit'];accept=chk['DepthCheck']
    assert np.isin(idx,accept).all() and np.isin(accept,fit).all()
    X=B.move(h['x'][fit]);tests=[]
    for k in ('fit','check'):
        K,E,Z,phot,_=P.actual(n,k,'D1')
        prev=rec.verify(D.D.where(n,D.TAG,k))['request']
        assert prev['truth']==phot
        rec0=side.ideal(X,K,E,Z)
        tests.append({t:sh.numpy(v) for t,v in rec0.items()})
    f,c=tests;assert np.array_equal(fit[c['yes']],accept)
    out=[];parts=[]
    for stage,ids in [('fit',fit),('confirm',accept),('retained',idx)]:
        a=np.isin(fit,ids);assert a.sum()==len(ids)
        t=h['task'][fit]
        tag=dict(total=a,fitBoth=a&f['dual'],checked=a&c['yes'],both=a&f['dual']&c['yes'],
            same=a&((f['left']&c['left'])|(f['right']&c['right']))&f['yes']&c['yes'],
            conflict=a&(f['conflict']|c['conflict']))
        row=dict(scan=n,stage=stage)
        for j in range(24):
            parts.append(dict(scan=n,stage=stage,task=j,**{k:int((v&(t==j)).sum()) for k,v in tag.items()}))
        for k,v in tag.items():row[k]=int(v.sum());row[k+'Tasks']=int(len(np.unique(t[v])))
        out.append(row)
    print('COVIS',n,*[str(r['both'])+'/'+str(r['total']) for r in out],out[-1]['bothTasks'],out[-1]['sameTasks'],flush=True)
    return out,parts
def audit():
    start=time.monotonic();pins={t:sealof(t) for t in ('guard','check','audit')}
    D.verify('fit',F2FIT);D.verify('check',F2CHECK);D.C.FPIN=F2FIT
    root=rec.base(44)/'results/44F-protected-lock/protectedF2';rec.match(root/'sealed.json',F2FINAL)
    book=rec.read(root/'sealed.json')
    dst=rec.checked(rec.base(44)/'results/44F-opportunity'/TAG)
    req=dict(tag=TAG,locks=pins,fit=G.FIT,actual=F2FINAL,donor=F2FIT,checked=F2CHECK,**W.protocol(__file__,G.__file__,side.__file__))
    rec.put(dst/'request.json',req);views=[];cells=[];stats=[]
    for n in rec.DEV:
        v,p=visible(n,book);views+=v;cells+=p
        for arm in G.ARMS:
            row=dict(scan=n,arm=arm)
            for t in pins:
                d=G.where(n,TAG,t);v=rec.verify(d)
                summary,=[x for x in v['summary'] if x['arm']==arm]
                with (d/'tasks.csv').open() as f:lines=[r for r in csv.DictReader(f) if r['arm']==arm]
                assert len(lines)==24 and [int(y['task']) for y in lines]==list(range(24))
                for key in lines[0]:
                    if key in ('scan','arm','task'):continue
                    vs=[int(y[key]) for y in lines]
                    assert sum(vs)==summary[key] and sum(y>0 for y in vs)==summary[key+'Tasks']
                row.update(summary)
            assert row['kept']<=row['selected']==row['chosen']<=row['legal']<=row['blocked']<=row['offered']
            assert row['correct']<=row['plausible']<=row['kept']
            stats.append(row)
        gc.collect();torch.cuda.empty_cache()
    files=[dst/'request.json']
    for label,z in [('stereo',stats),('visibility',views),('tasks',cells)]:
        f=dst/(label+'.csv');rec.table(f,z);files.append(f)
    rec.seal(dst,req,files,seconds=time.monotonic()-start);rec.verify(dst,req)
    print('F3_DONE',rec.sha(dst/'verified.json'),flush=True)
def main(stage):
    R.setup();cv2.setNumThreads(1)
    with D.change(),ExitStack() as stack:
        orig=W.protocol
        stack.enter_context(patch.object(W,'protocol',lambda *a:orig(*dict.fromkeys((__file__,*a)))))
        if stage=='fit':
            net=F.G.getnet()
            for n in rec.DEV:
                F.run(n,TAG,net);gc.collect();torch.cuda.empty_cache()
            F.seal(TAG);fitref();return
        G.FIT=fitref()
        if stage=='summary':audit();return
        if stage=='guard':redirect(stack)
        else:previous=sealof('guard' if stage=='check' else 'check')
        for n in rec.DEV:
            if stage=='guard':G.guard(n,TAG)
            elif stage=='check':G.check(n,TAG,previous)
            else:G.audit(n,TAG,previous)
            gc.collect();torch.cuda.empty_cache()
        G.seal(TAG,stage);sealof(stage)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('fit','guard','check','audit','summary'))
    main(p.parse_args().stage)
