"""44F9. Read sealed side layers against their real frontal and virtual parents.
Never use coverage or verification observations to decide a release.
"""
from . import r44_capappend as X,r44_capcover as M,r44_nativescore as T
from .r44_nativescore import N,V,G,A,F,rec,R,B,L,rk,sh,torch,np,DEV,gc,Path,argparse,cKDTree,mean,project,study,physical,summarize
from .r44_capappend import D
K_COVER='562cbd6dee295cb43c71ab9cf787a59cc227c4875369838cc6316f55bd20a4f5'
SUP=T.SUP
COVER='capA1'
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-capJudge'/t)
def book(n,t,k,h):
    d=X.root(t)/k/'sealed'
    rec.match(d/'verified.json',h);r=rec.verify(d)['request']
    assert r['tag']==t and r['key']==k and r['root']==X.NATIVE and r['cap']==X.PIN and t.endswith(r['policy'])
    for f,a in r['code'].items():rec.match(Path(__file__).parent/f,a)
    p=X.folder(t,n,k);rec.match(p/'verified.json',r['pins'][str(n)])
    row=rec.verify(p);assert row['request']['arm']==k and row['request']['scan']==n
    a=B.restore(rk.arr(p/'layer.npz'));task=rk.arr(p/'selection.npz')['task']
    cloud=rk.arr(p/'virtual.npz');check=X.rows(p/'reload.csv')
    assert len(a['ix'])==len(task)==row['summary']['retained'] and len(check)==108
    assert len(cloud['x'])==row['summary']['virtual']
    return a,task,cloud,check,row['summary'],row['request']['source']
def load_cover(n,pin,key):
    d=M.coverage(COVER)/'sealed';rec.match(d/'verified.json',pin)
    head=rec.verify(d)['request'];assert head['origin']==X.NATIVE and head['commit']=='cb717c3788f27594315b6a9a4ddc08a6977fcf0a'
    p=M.coverage(COVER)/key/f'scan{n}';rec.match(p/'verified.json',head['pins'][f'{n}-{key}'])
    a=rec.verify(p);s=rk.arr(p/'found.npz')
    assert L.digest(s)==a['digest'] and a['request']==dict(M.spec(COVER,n,key),commit='cb717c3788f27594315b6a9a4ddc08a6977fcf0a')
    return s,X.rows(p/'views.csv')

def scanner(n,pin,label):
    h,records=load_cover(n,pin,label)
    alt,_=load_cover(n,pin,'Low' if label=='Mid' else 'Mid')
    k0,_=T.load_cover(n,K_COVER);gt,k,w,ledger=M.meters(n)
    for z in (h,alt,k0):
        assert np.array_equal(ledger,z['prior']) and np.array_equal(k0['source'],z['source'])
    ok=(k['zone']==2)&(w['strict']!=0)&~h['source']&~h['virtual']&~k0['virtual']
    c=X.X.D.region(n,X.X.D.BALLS,X.X.D.PIN)['xyz'].astype('f8')*1000.
    radius,task=cKDTree(c).query(gt,workers=2,distance_upper_bound=15.00000001)
    return gt,k,w,ok,ledger|alt['virtual'],records,np.isfinite(radius),task
def audit(i,key,gt,fg,cmp,trial):
    a=cmp['id']>=0;b=trial['id']>=0
    p=fg&(gt>0);n=int(p.sum());ok=p&a;other=~fg
    ea=(cmp['z'].double()*1000.-gt).abs();eb=(trial['z'].double()*1000.-gt).abs()
    def count(x):return int(x.sum())
    return dict(camera=i,arm=key,n=n,H5=count(ok&(ea<=5.)&(~b|(eb>5.)))/n,H20=count(ok&(ea<=20.)&(~b|(eb>20.)))/n,
        gained=count(p&~a&b),lost=count(p&a&~b),offNew=count(other&~a&b),
        oldZ=count(p&a&(cmp['z']!=trial['z'])),change=count(p&(a|b)&(cmp['id']!=trial['id'])),
        correct=count(p&b&(eb<=5.)),gross=count(p&b&(eb>20.)),z=R.digest(trial['z']),
        rgb=R.digest(trial['rgb']),identity=R.digest(trial['id']),alpha=R.digest(trial['alpha']))
@torch.no_grad()
def run(n,t,batch,out,cover,versions):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    entries={k:book(n,t,k,h) for k,h in versions.items()}
    label='Low' if t.endswith('Low') else 'Mid'
    assert t.endswith(label);ctx=D.context(n,'judge'+out+batch)
    ctx.base=D.load(n,label,D.book('fullcap1',X.PIN),ctx)
    aux=scanner(n,cover,label);records=aux[5]
    for a,task,cloud,check,meta,src in entries.values():
        assert src==ctx.X.req and len(records)==84
        assert all(check[j]['deletion']==v['ref'] for j,v in enumerate(records))
        assert all(check[j]['depth']==v['z'] for j,v in enumerate(records[:12]))
    points=project(aux[0],aux[2]);previous,prior,pin=V.control(n);auth=T.references(n)
    target=N.target(DEV);assert N.ready(DEV)==rec.read(target/'eligibility.json')
    bank,_,_,sig=N.bank34(n,DEV,target);cams=G.camera(n,'dev')
    zones=N.geo.Zones(n)
    req=dict(tag=t,scan=n,arms=versions,coverage=cover,held=sig,labels=zones.hashes,model=pin,prior=prior,
         ref=SUP,cap=X.PIN,kcov=K_COVER,batch=batch,**R.meta(__file__,T.__file__,D.__file__,X.__file__,M.__file__,A.__file__,V.__file__,N.__file__,G.__file__))
    p=root(out)/batch/f'scan{n}'
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);files=[p/'request.json'];frames={k:[] for k in entries}
    allviews=[];audit_rows=[];data=[];driver=G.O.Device(root(out)/batch/'replay'/f'scan{n}',G.C.KERNEL)
    refcount=len(ctx.X.obj['xyz']);assert refcount==1016064;refcount+=len(ctx.base["row"])
    for i,k,e,im,y,sets in bank:
        if i not in N.COMMON:continue
        v=cams[i];assert np.array_equal(k,v.k) and np.array_equal(e,v.e)
        fg=sets['fg'][0];sel=fg&(y>0);zone=zones.camera(k,e,y.double(),sel)
        native=R.render(ctx.X.obj,v);cam,g=R.forward(ctx.X.obj,v)
        u=B.weights(ctx.base,v,('Local',))['Local']
        merged=B.combine(g,ctx.base,u)
        r=B.render(v,cam,merged)
        match,median,expected,_,f=G.C.condition(v,driver,cam,merged,r)
        for col,val in {a:R.digest(b) for a,b in native.items()}.items():
            assert str(val)==auth[i][col],(n,i,col)
        orig=N.A.measure(n,'Full',i,0.,native['rgb'],native['z'],native['alpha'],im,y,sets)
        ref=N.A.measure(n,label,i,0.,r['rgb'],r['z'],r['alpha'],im,y,sets)
        audit_rows.append(audit(i,label,y,fg,native,r))
        data+=orig
        before={x['part']:x for x in ref};b=before['fg']
        for line in orig:
            old=previous['Full',i,line['part']]
            for name in ('psnr','n','L200','L5','miss','within5'):
                assert abs(float(old[name])-line[name])<1.e-5
        data+=ref;count=int(sel.sum());idx=points(i,k,e)
        assert count==b['n']
        for key,(a,tx,cloud,check,meta,_) in entries.items():
            now=R.now()
            r0,t1,m,ids,_=X.path(v,ctx,a)
            seconds=R.now()-now
            assert m['passed'] and m['id_or_z']==0 and all(torch.equal(r[h0],r0[h0]) for h0 in r)
            loc=p/key/f'v{i:02d}';loc.mkdir(parents=True,exist_ok=True)
            num=N.events(loc,key,i,k,e,r0,t1,sel,zone,y,tx,sh.numpy(a['ix']),refcount)
            assert m['gained']==num and ids.sum()==m['new_median']
            f0=loc/'events.npz';files.append(f0);ev=rk.arr(f0)
            evidence,rate=A.join(i,ev,*idx,refcount);frames[key].append(evidence)
            row=study(ev,fg,match,median,expected)
            assert row['newCorrect']==rate['correct']
            assert row['ungauged']+row['off']+rate['changes']==num
            detail=audit(i,key,y,fg,r,t1);assert not (detail['H5'] or detail['H20'] or detail['lost'] or detail['oldZ'])
            assert detail['gained']==rate['changes'];audit_rows.append(detail)
            scores=N.A.measure(n,key,i,seconds,t1['rgb'],t1['z'],t1['alpha'],im,y,sets)
            data+=scores;after={x['part']:x for x in scores};w=after['fg']
            gain=b['L200']-w['L200'];assert abs(gain-rate['save']/count)<1.e-5
            assert w['miss']==b['miss']-rate['changes'] and w['within5']==b['within5']+rate['correct']+rate['oldRight']
            for m0 in ['meanGain','medianGain']:row[m0]/=count
            allviews.append(dict(scan=n,camera=i,arm=key,fg=count,seconds=seconds,alpha=m['alpha'],rgb=m['rgb'],
                recoveries=m['retries'],gain=gain,gain5=b['L5']-w['L5'],dPSNR=w['psnr']-b['psnr'],
                whole=after['whole']['psnr']-before['whole']['psnr'],**row,**rate))
        if len(allviews)%(7*len(entries))==0:print('CAP_JUDGE',n,len(allviews)//len(entries),flush=True)
    assert len(allviews)==21*len(entries);scores=[];tasks=[];summary=[]
    for key,parts in frames.items():
        area,task,mp,obs=physical(n,key,aux,entries[key][2],parts);scores+=area;tasks+=task
        x=summarize(n,key,[r for r in allviews if r['arm']==key],area)
        for name in ('retained','active','tasks','virtual'):x[name]=entries[key][4][name]
        for suffix,arr in [('points',mp),('observations',obs)]:
            f0=p/key/(suffix+'.npz');rk.pack(f0,**arr);assert L.digest(arr)==L.digest(rk.arr(f0));files.append(f0)
        print('CAP_NET',n,key,x['Nativepositive'],round(x['Nativenet'],4),x['Unionpositive'],round(x['Unionnet'],4),flush=True)
        summary.append(x)
    for label,rows in [('metrics',data),('protection',audit_rows),('views',allviews),('area',scores),('tasks',tasks),('scenes',summary)]:
        f0=p/(label+'.csv');rec.table(f0,rows);files.append(f0)
    rec.seal(p,req,files,elapsed=R.now()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(p,req)
def report(t,batch,out,cover,versions):
    p=root(out)/batch;allrows=[];pins={};means=[]
    for n in DEV:
        q=p/f'scan{n}';r=rec.verify(q)['request']
        assert r['coverage']==cover and r['tag']==t and r['batch']==batch and r['arms']==versions and r['scan']==n
        pins[str(n)]=rec.sha(q/'verified.json');allrows+=X.rows(q/'scenes.csv')
    for key in versions:
        s=[v for v in allrows if v['arm']==key];assert len(s)==4
        row=dict(arm=key)
        for col in ('gain','gain5','dPSNR','whole','meanGain','medianGain',
              *[a+k for a in ('Native','Union') for k in ('fix','exact','strong','risk','net','local')]):
            row[col]=mean(float(z[col]) for z in s)
        for col in s[0]:
            if col not in row and col!='scan':row[col]=sum(int(z[col]) for z in s)
        means.append(row)
    d=p/'all';files=[]
    for name,rows in [('summary',means),('scenes',allrows)]:
        f=d/(name+'.csv');rec.table(f,rows);files.append(f)
    q=dict(tag=t,batch=batch,cover=cover,arms=versions,pins=pins,**R.meta(__file__,X.__file__))
    rec.seal(d,q,files);rec.verify(d,q);print('CAP_SCORE',batch,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--out',default='bothC1')
    p.add_argument('--batch',required=True);p.add_argument('--areas',required=True)
    p.add_argument('--arms',nargs='+',choices=X.KEYS,required=True);p.add_argument('--locks',nargs='+',required=True)
    v=p.parse_args();assert __debug__ and v.batch.isalnum() and len(v.arms)==len(v.locks)
    versions=dict(zip(v.arms,v.locks));assert len(versions)==len(v.arms);R.setup();R.renderer.check_id()
    for n in DEV:run(n,v.tag,v.batch,v.out,v.areas,versions);gc.collect();torch.cuda.empty_cache()
    report(v.tag,v.batch,v.out,v.areas,versions)
