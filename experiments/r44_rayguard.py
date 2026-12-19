"""Independent renderability, same-side veto and diagnostic truth for sealed stereo.
The three steps use separate interpreter processes and require their own input lock.
"""
from . import r44_rayfit as F,r44_discover as D,r44_shortcheck as S
from .r44_discover import P,W,task,ind,B,R,L,sh,rec,rk,f,side,surf
from scipy.spatial import cKDTree
import numpy as np,torch,cv2,argparse,time,gc
FIT='a7673aacc59701ef42343de44bf1033d97b6fc9bad9eca507177a01cc81b77cd'
ARMS=['Direct','Plane']
def where(n,tag,step):return R.location(n,tag,'44D-rayguard')/step
def folder(tag,step):return rec.checked(rec.base(44)/'results'/'44D-rayguard-lock'/tag/step)
def lock(tag,step,sha):
    p=folder(tag,step);rec.match(p/'verified.json',sha)
    q=rec.verify(p)['request'];assert q['tag']==tag and q['step']==step and q['fit']==FIT
    for n in rec.DEV:rec.match(where(n,tag,step)/'verified.json',q['book'][str(n)])
    return q
def seal(tag,step):
    d=folder(tag,step);book={};rows=[]
    for n in rec.DEV:
        p=where(n,tag,step);r=rec.verify(p);b=r['request']
        assert b['tag']==tag and b['scan']==n and b['step']==step and b['commit']==W.protocol()['commit'] and b['fit']==FIT
        rows+=r['summary'];book[str(n)]=rec.sha(p/'verified.json')
    req=dict(tag=tag,step=step,fit=FIT,book=book,**W.protocol(__file__,F.__file__))
    rec.table(d/'summary.csv',rows);rec.seal(d,req,[d/'summary.csv']);rec.verify(d,req)
    print('RAYLOCK44',step,rec.sha(d/'verified.json'),flush=True)
def count(n,arm,t,labels):
    out=[]
    for i in range(24):out.append(dict(scan=n,arm=arm,task=i,**{k:int((v&(t==i)).sum()) for k,v in labels.items()}))
    summary=dict(scan=n,arm=arm)
    for k,v in labels.items():summary[k]=int(v.sum());summary[k+'Tasks']=sum(row[k]>0 for row in out)
    print('RAYGUARD',n,arm,' '.join(k+'='+str(summary[k])+'/'+str(summary[k+'Tasks']) for k in labels),flush=True)
    return out,summary
def build(raw,c,rgb,k,e,arm):
    src={a[len(arm)+1:]:b for a,b in raw.items() if a.startswith(arm+'_')}
    x=src['x'];ids=np.flatnonzero(src['disk']&(np.linalg.norm(x-c[src['task']],axis=1)+D.RADIUS<=.015-1.e-7))
    order=ids[np.lexsort((ids,src['err'][ids],src['cycle'][ids]))]
    _,ix=np.unique(np.floor(x[order]*1000.).astype('i8'),axis=0,return_index=True)
    take=order[np.sort(ix)]
    if not len(take):
        return dict(centres=c,task=src['task'][take],x=x[take].astype('f4'),id=take.astype('i8'),
            quat=np.empty((0,4),'f4'),scale=np.empty((0,2),'f4'),color=np.empty((0,3),'f4'),
            kind=np.empty(0,'i1'),alpha=np.empty((0,1),'f4'))
    tree=cKDTree(x);rots=[]
    for i in take:
        p=(x[tree.query_ball_point(x[i],.003)]-x[i])*1000.
        assert len(p)>=5
        p-=p.mean(0)
        _,v=np.linalg.eigh(p.T@p/len(p))
        normal=v[:,0];u=v[:,2]
        if normal@(x[i]-R.P.center(e[0]))>0:normal=-normal
        rots.append(np.stack([u,np.cross(normal,u),normal],1))
    rot=np.stack(rots).astype('f4')
    assert (abs(np.linalg.det(rot)-1)<1.e-5).all()
    color=[]
    for j in (0,1):
        y,_=R.P.project(x[take],k[j],e[j]);color.append(F.warp(rgb[j],y[:,None])[:,0])
    return dict(centres=c,task=src['task'][take],x=x[take].astype('f4'),id=take.astype('i8'),
        quat=sh.numpy(surf.quat(B.move(rot))),scale=np.full((len(take),2),D.SCALE,'f4'),
        color=np.stack(color).mean(0).astype('f4'),kind=np.full(len(take),3,'i1'),alpha=np.full((len(take),1),.86,'f4'))
def recount(d,arm):
    r=rec.verify(d);a=rk.arr(d/(arm+'.npz'));assert r['digest'][arm]==L.digest(a)
    return a
def finish(d,req,arrays,tasks,summary,t):
    files=[d/'request.json']
    for arm,q in arrays.items():
        p=d/(arm+'.npz');rk.pack(p,**q);assert L.digest(q)==L.digest(rk.arr(p));files.append(p)
    for name,rows in [('tasks',tasks),('summary',summary)]:
        f0=d/(name+'.csv');rec.table(f0,rows);files.append(f0)
    rec.seal(d,req,files,summary=summary,digest={a:L.digest(q) for a,q in arrays.items()},
        seconds=R.now()-t,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('GUARDED44',req['scan'],req['step'],rec.sha(d/'verified.json'),flush=True)
def base(n,tag,step,previous):
    return dict(scan=n,tag=tag,step=step,fit=FIT,previous=previous,
        **W.protocol(__file__,D.__file__,P.__file__,side.__file__,F.__file__,S.__file__))
@torch.no_grad()
def guard(n,tag):
    t=R.now();torch.cuda.reset_peak_memory_stats()
    p=F.book('rayfit1');rec.match(p/'verified.json',FIT);q=rec.verify(p)['request']
    rec.match(F.where(n,'rayfit1')/'verified.json',q['book'][str(n)]);prev,raw=F.payload(n,'rayfit1')
    origin,h,_=W.source(n,'tasks1',P.controls());c=h['x'][h['centres']].astype('f8')
    assert np.array_equal(raw['centres'],c) and prev['request']['anchors']==origin['hash']
    X,part,pin=ind.parent(n);assert pin==origin['request']['parent']
    k,e,y,ph,_=P.actual(n,'fit','D2a')
    assert prev['request']['rgb']==ph
    req=dict(parent=pin,source=X.req,cameras=[46,42],rgb=ph,**base(n,tag,'guard',FIT))
    d=where(n,tag,'guard')
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    dev=task.O.Device(R.location(n,tag,'44C-driver'))
    runs={};tasks=[];summary=[]
    for arm in ARMS:
        a=build(raw,c,sh.numpy(y),raw['K'],raw['E'],arm);z=D.layer(a)
        if len(a['x']):
            a.update(task.evidence(X,z,part));task.footprint(dev,X,z,part['stable2'],a);task.glimpses(X,z,a)
        else:a.update(strict=np.zeros(0,bool),legal=np.zeros(0,bool),visible=np.zeros((72,0),bool))
        a['chosen']=D.pick(a);runs[arm]=a
        r,u=count(n,arm,a['task'],dict(offered=a['task']>=0,blocked=a['strict'],legal=a['legal'],chosen=a['chosen']))
        tasks+=r;summary.append(u)
    finish(d,req,runs,tasks,summary,t)
@torch.no_grad()
def check(n,tag,prior):
    t=R.now();torch.cuda.reset_peak_memory_stats();lock(tag,'guard',prior)
    g=where(n,tag,'guard');v=rec.verify(g)
    a,b,i,p,_=P.actual(n,'fit','D2a');c,e,j,r,_=P.actual(n,'check','D2a');assert p==v['request']['rgb']
    req=dict(rgb=[p,r],cameras=[46,42,47,43],**base(n,tag,'check',prior))
    d=where(n,tag,'check')
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);runs={};tasks=[];summary=[]
    for arm in ARMS:
        x=recount(g,arm);z=D.layer(x)
        raw=S.inspect(n,z,np.arange(len(x['x']),dtype='i8'),torch.cat([a,c]),torch.cat([b,e]),torch.cat([i,j])) if len(x['x']) else {k+'_yes':np.zeros(0,bool) for k in S.CONFIG}
        one=raw['left_yes']|raw['right_yes'];two=raw['left_yes']&raw['right_yes']
        ok=one&x['chosen'];raw.update(keep=ok,dual=two&x['chosen']);runs[arm]=raw
        rows,u=count(n,arm,x['task'],dict(checked=one,wide=raw['wideV_yes'],selected=x['chosen'],kept=ok,dual=raw['dual']))
        tasks+=rows;summary.append(u)
    finish(d,req,runs,tasks,summary,t)
@torch.no_grad()
def audit(n,tag,prior):
    t=R.now();torch.cuda.reset_peak_memory_stats();lock(tag,'check',prior)
    v=where(n,tag,'check');lock(tag,'guard',rec.verify(v)['request']['previous'])
    a,b,i,p,_=P.actual(n,'fit','D1');c,e,j,r,extra=P.actual(n,'check','D1')
    req=dict(referee=[p,r],codeRef=rec.sha(R.Path(extra[0]).resolve()),**base(n,tag,'audit',prior))
    d=where(n,tag,'audit')
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);runs={};tasks=[];summary=[]
    for arm in ARMS:
        x=recount(where(n,tag,'guard'),arm);decision=recount(v,arm);xyz=B.move(x['x'])
        fit=side.ideal(xyz,a,b,i);chk=side.ideal(xyz,c,e,j)
        both=sh.numpy(fit['dual']&chk['yes']);some=sh.numpy(fit['yes']&chk['yes'])
        conflict=sh.numpy(fit['conflict']|chk['conflict']);ok=decision['keep']
        labels=dict(fitBoth=sh.numpy(fit['dual']),both=both,anyPair=some,conflict=conflict,chosenBoth=x['chosen']&both,
            correct=ok&both,plausible=ok&some,unsafe=ok&conflict)
        rows,u=count(n,arm,x['task'],labels);tasks+=rows;summary.append(u)
        runs[arm]=dict(**labels,**{key+'_'+k:sh.numpy(y) for key,q in [('fit',fit),('check',chk)] for k,y in q.items()})
    finish(d,req,runs,tasks,summary,t)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('stage',choices=['guard','check','audit'])
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV);p.add_argument('--seal',action='store_true');p.add_argument('--pin')
    a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag,a.stage)
    else:
        assert a.scan;R.setup()
        for n in a.scan:
            if a.stage=='guard':guard(n,a.tag)
            else:(check if a.stage=='check' else audit)(n,a.tag,a.pin)
            gc.collect();torch.cuda.empty_cache()
