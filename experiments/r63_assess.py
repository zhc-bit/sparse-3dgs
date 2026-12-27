"""R63B/C, post-seal measurement and registration assessment only."""
from pathlib import Path
import sys,gc,numpy as np,torch
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent,PIN
from r58_exchange import FINE,baseline,stereo
P=sha(Path(__file__).resolve())
ROOT=J/'results/R63B';OUT=J/'reports/63Measurement'/P[:12]
LOCK={'Surface':'3cd2d7daa1971c53e4061f85d38e2ce4b10b8d35e7c052e15f403be80b624395','Flat':'735d3b1211f8abf8da352ab2f3998a8e05d797708b95fa5ac966cbe8455b8bbb'}
CAL='b2b0dca0ff98e96e654ccf92f5fffcf17b1c5e417a2a31bd4bf5cb67a3754655'
def score(n,d):
    req=dict(code=P,base=PIN,lock=LOCK,n=n,fine=FINE)
    if (d/'verified.json').is_file():R.verify(d,req);return
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    R.put(d/'request.json',req)
    y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    lab=Y.labels(n,w);z=T(u['z']);ref=z.double()*1000.
    b=load(src/'stereo-U70/measurement.npz');im=T(np.stack(trip[2]))/255.;K=T(trip[0])
    stereo(w,K,im,z,b)
    states=baseline(n,w,K,im,u,z,b)
    entries={'Fine':(states['Fine']['cycle'],states['Fine']['cycle_valid'])}
    entries['Large']=(T(b['d']),T(b['valid']).bool())
    entries['Small']=(states['Small']['cycle'],states['Small']['cycle_valid'])
    prior=entries['Fine'][1]
    labels=dict(all=y>0,reliable=lab['reliable'],weak=lab['weak'],edge=lab['edge'],unread=~prior)
    times=[];rows=[];trace={}
    for name,check in LOCK.items():
        p=ROOT/name;scan=p/f'scan{n}'
        R.match(scan/'verified.json',read(p/'sealed.json',check)[str(n)])
        sig=R.verify(scan);a=load(scan/'bank.npz');assert sig['hashes']==B.sig(a)
        details=S.A.table(scan/'pair.csv')
        assert len(details)==12
        times.append(dict(tag=name,scan=n,seconds=sum(float(q['seconds']) for q in details),peak=max(int(q['peak']) for q in details),
              error=max(float(q['error']) for q in details),fold=sum(int(q['folded']) for q in details),cycle=sum(int(q['cycle']) for q in details)))
        dx=T(a['d17']);mx=T(a['m17']).bool();dy=T(a['d11']);my=T(a['m11']).bool()
        entries[name]=(torch.where(mx,dx,dy),mx|my)
        entries[name+'L']=(dx,mx);entries[name+'S']=(dy,my)
    for tag,(step,valid) in entries.items():
        assert (step[~valid]==0.).all()
        f,_,_,count=k.refine39(0,w,u,dict(cycle=step,cycle_valid=valid),[])
        trace[tag]=dict(count=count,position=k.rawsha(k.arr(f)))
        r=(ref+step.double()-y).abs()
        s=(1000.*f.double()-y).abs()
        if tag=='Fine':oldr=r;olds=s
        for part,mask in labels.items():
            take=mask&(y>0)
            avg=lambda a:float(a[take].double().mean())
            gain=lambda prev,cur:avg(prev.clamp_max(20.)-cur.clamp_max(20.))
            h1=lambda a:100.*avg(a<=1.)
            rows.append(dict(scan=n,tag=tag,part=part,n=int(take.sum()),count=int((take&valid).sum()),
                cover=100.*avg(valid),added=100.*avg(valid&~prior),lost=100.*avg(prior&~valid),
                read=avg(r.clamp_max(20.)),direct=gain(oldr,r),solve=avg(s.clamp_max(20.)),gain=gain(olds,s),
                h1=h1(s),d1=h1(s)-h1(olds),whole=int(valid.sum()),conflict=count['disagree']))
        print('SCORE',n,tag,rows[-len(labels)],flush=True)
    R.table(d/'scores.csv',rows);R.table(d/'times.csv',times);R.put(d/'trace.json',trace);R.put(d/'references.json',pins)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
def aggregate(rows,groups):
    return S.summaries(rows,groups,[a for a in rows[0] if a not in ['scan']+groups])
def emit(dest,params,data):
    for key,values in data.items():S.compact(dest/'short',key,list(values[0]),values,7)
    S.record(dest,params,data)
@torch.no_grad()
def main(stage):
    assert __debug__ and stage in ['sensor','registration']
    q=[];proof={};times=[]
    if stage=='sensor':
        eng.setup();k.precise();k.reset39();torch.set_num_threads(2)
        for n in S.DEV:
            d=OUT/f'scan{n}';score(n,d)
            q+=S.A.table(d/'scores.csv');times+=S.A.table(d/'times.csv');proof[str(n)]=sha(d/'verified.json')
            gc.collect();torch.cuda.empty_cache()
        emit(OUT/stage,dict(code=P,pins=proof,lock=LOCK),dict(avg=aggregate(q,['tag','part']),detail=q,time=times))
    else:
        for a in ('X','Y'):
            path=J/'reports/63Calibration'/CAL[:12]/a;proof[a]=sha(path/'sealed.json')
            for n in S.DEV:
                d=path/f'scan{n}';R.match(d/'verified.json',read(path/'sealed.json')[str(n)])
                assert R.verify(d)['request']['program']==CAL
                q+=S.A.table(d/'effect.csv')
        assert len(q)==32
        emit(OUT/stage,dict(code=P,pins=proof,calibration=CAL),dict(avg=aggregate(q,['tag','axis','delta']),detail=q))
if __name__=='__main__':main(sys.argv[1])
