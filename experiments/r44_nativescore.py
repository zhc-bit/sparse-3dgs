"""R44F8. Independent held image verification and scanner area accounting.
No proposal choice, inference update or exposure fitting here.
"""
from . import r44_nativecover as M,r44_nativeread as N,r44_confscore as V,r44_confidence as G
from .r44_nativecover import X,A,F,rec,R,B,L,rk,sh,torch,np,DEV,gc,Path,argparse,cKDTree
from statistics import mean
COVER='both1'
SUP='845e2f7c316c2c76f8ccc580f87f993350051be0aedbe5a4c949447af976bc99'
REPORT='0feae482abf56f34d1c60353d6ea43e7299e92c7d3876ddab99f8897a5dd6ba9'
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-realScore'/t)
def book(n,t,k,h):
    d=X.root(t)/k/'sealed'
    rec.match(d/'verified.json',h);r=rec.verify(d)['request']
    assert r['tag']==t and r['key']==k and r['root']==X.NATIVE
    for f,a in r['code'].items():rec.match(Path(__file__).parent/f,a)
    p=X.folder(t,n,k);rec.match(p/'verified.json',r['pins'][str(n)])
    row=rec.verify(p);assert row['request']['arm']==k and row['request']['scan']==n
    a=B.restore(rk.arr(p/'layer.npz'));task=rk.arr(p/'selection.npz')['task']
    cloud=rk.arr(p/'virtual.npz');check=X.rows(p/'reload.csv')
    assert len(a['ix'])==len(task)==row['summary']['retained'] and len(check)==108
    assert len(cloud['x'])==row['summary']['virtual']
    return a,task,cloud,check,row['summary'],row['request']['source']
def load_cover(n,pin):
    d=M.coverage(COVER)/'sealed';rec.match(d/'verified.json',pin)
    head=rec.verify(d)['request'];assert head['origin']==X.NATIVE
    p=M.coverage(COVER)/f'scan{n}';rec.match(p/'verified.json',head['pins'][str(n)])
    a=rec.verify(p);s=rk.arr(p/'found.npz')
    assert L.digest(s)==a['digest'] and a['request']['scan']==n
    return s,X.rows(p/'views.csv')
def references(n):
    previous=G.root('proof1')/'audit/all/verified.json'
    assert rec.read(previous,REPORT)['request']['seal']==SUP
    g=V.lock('proof1',SUP);p=G.root('proof1')/'freeze'/f'scan{n}'
    rec.match(p/'verified.json',g['pins'][str(n)]);rec.verify(p)
    return {int(x['camera']):x for x in X.rows(p/'sealed.csv')}
def scanner(n,pin):
    h,records=load_cover(n,pin);gt,k,w,ledger=M.meters(n)
    assert np.array_equal(ledger,h['prior'])
    z=(k['zone']==2)&(w['strict']!=0)
    ok=z&~h['source']&~h['virtual']
    c=X.D.region(n,X.D.BALLS,X.D.PIN)['xyz'].astype('f8')*1000.
    radius,task=cKDTree(c).query(gt,workers=2,distance_upper_bound=15.00000001)
    return gt,k,w,ok,h['prior'],records,np.isfinite(radius),task
def project(gt,w):
    dist=torch.as_tensor(w['strict'],device='cuda')
    g=torch.as_tensor(gt,device='cuda',dtype=torch.float64)
    wire=torch.empty(1600*1200,device='cuda',dtype=torch.int32)
    def mapper(i,k,e):
        T=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float64)
        ix=torch.where((dist&(1<<list(N.COMMON).index(i)))!=0)[0]
        E=T(e);K=T(k);xyz=g[ix]@E[:3,:3].T+E[:3,3]*1000.
        uv=((xyz@K.T)[:,:2]/xyz[:,2:3]).round().long()
        return ix,uv[:,1]*1600+uv[:,0],wire
    return mapper
def study(q,fg,match,median,expected):
    px=q['pixel'];sel=q['zone']>=0;z=q['measured'].astype('f8')
    def take(x):return sh.numpy(x).ravel()[px]
    valid=take(match)&sel;off=~take(fg);task=q['task']>=0
    e=q['z_trial'].astype('f8')*1000.-z
    out=dict(off=int(off.sum()),ungauged=int((~sel&~off).sum()),newCorrect=int((sel&task&(abs(e)<=5.)).sum()),
        newWrong=int((sel&task&(abs(e)>5.)).sum()),early20=int((sel&(e< -20.)).sum()),
        late20=int((sel&(e>20.)).sum()),blockedOK=int(((q['zone']==2)&(abs(e)<=5.)).sum()),
        blockedBad=int(((q['zone']==2)&(abs(e)>20.)).sum()),condition=int(valid.sum()))
    for name,dep in [('mean',expected),('median',median)]:
        err=np.abs(take(dep).astype('f8')*1000.-z)
        out[name+'OK']=int((valid&(err<=5.)).sum())
        out[name+'Over']=int((valid&(err>20.)).sum())
        out[name+'Same']=int((valid&(err<=5.)&(abs(e)<=5.)&task).sum())
        out[name+'Gain']=float((200.-np.minimum(err[valid],200.)).sum())
    return out
def physical(n,key,aux,cloud,parts):
    gt,k,w,ok,past,records,inside,c=aux
    obs={t:np.concatenate([v[t] for v in parts]) for t in parts[0]}
    score=[];tasks=[];out={}
    weights=A.H.weights(gt,w)
    for policy,base in [('Native',np.zeros(len(gt),bool)),('Union',past)]:
        r=dict(obs)
        q=A.grade(r,cloud,gt,k,base,inside,c,ok)
        for name in ('fix','exact','strong','risk','over20','riskInside','fixTask','exactTask','strongTask'):
            out[policy+name]=q[name]
        for rule,grid in weights.items():
            y=A.H.tally(grid,q)
            group=[]
            for j in range(24):
                vals=A.H.tally(grid,{h:q[h][c[q[h]]==j] for h in ('fixTask','exactTask','strongTask','riskInside')})
                group.append(dict(scan=n,arm=key,exclude=policy,rule=rule,task=j,**vals,net=vals['fixTask']-vals['riskInside']))
            assert abs(sum(z['net'] for z in group)-(y['fixTask']-y['riskInside']))<1.e-6
            tasks+=group;score.append(dict(scan=n,arm=key,exclude=policy,rule=rule,**y,net=y['fix']-y['risk'],
                local=y['fixTask']-y['riskInside'],positive=sum(x['net']>0 for x in group),
                robust=sum(x['net']>0 and x['strongTask']>0 for x in group)))
    assert np.isin(out['Unionfix'],out['Nativefix']).all() and np.array_equal(out['Unionrisk'],out['Nativerisk'])
    return score,tasks,out,r
def summarize(n,k,views,area):
    assert len(views)==21 and len(area)==12
    r=dict(scan=n,arm=k)
    for f in ('newCorrect','oldRight','wrong','beyond20','early20','late20','blockedOK','blockedBad','changes',
               'condition','medianOK','medianOver','medianSame','meanOK','meanOver','meanSame','off','ungauged'):
        r[f]=sum(x[f] for x in views)
    assert r['newCorrect']+r['oldRight']+r['wrong']==r['changes']
    for f in ('gain','gain5','dPSNR','whole','meanGain','medianGain'):r[f]=mean(x[f] for x in views)
    for policy in ('Native','Union'):
        s,=[x for x in area if x['rule']=='disc' and x['exclude']==policy]
        for f in ('fix','exact','strong','risk','net','positive','robust','local'):r[policy+f]=s[f]
    return r
@torch.no_grad()
def run(n,t,batch,out,cover,versions):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    entries={k:book(n,t,k,h) for k,h in versions.items()}
    ctx=X.parent(t,n);aux=scanner(n,cover);records=aux[5]
    for a,task,cloud,check,meta,src in entries.values():
        assert src==ctx.X.req and len(records)==84
        assert all(check[j]['deletion']==v['ref'] for j,v in enumerate(records))
        assert all(check[j]['depth']==v['z'] for j,v in enumerate(records[:12]))
    points=project(aux[0],aux[2]);previous,prior,pin=V.control(n);auth=references(n)
    target=N.target(DEV);assert N.ready(DEV)==rec.read(target/'eligibility.json')
    bank,_,_,sig=N.bank34(n,DEV,target);cams=G.camera(n,'dev')
    zones=N.geo.Zones(n)
    req=dict(tag=t,scan=n,arms=versions,coverage=cover,held=sig,labels=zones.hashes,model=pin,prior=prior,
         ref=SUP,batch=batch,**R.meta(__file__,X.__file__,M.__file__,A.__file__,V.__file__,N.__file__,G.__file__))
    p=root(out)/batch/f'scan{n}'
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);files=[p/'request.json'];frames={k:[] for k in entries}
    allviews=[];data=[];driver=G.O.Device(root(out)/batch/'replay'/f'scan{n}',G.C.KERNEL)
    refcount=len(ctx.X.obj['xyz']);assert refcount==1016064
    for i,k,e,im,y,sets in bank:
        if i not in N.COMMON:continue
        v=cams[i];assert np.array_equal(k,v.k) and np.array_equal(e,v.e)
        fg=sets['fg'][0];sel=fg&(y>0);zone=zones.camera(k,e,y.double(),sel)
        r=R.render(ctx.X.obj,v);cam,g=R.forward(ctx.X.obj,v)
        match,median,expected,_,f=G.C.condition(v,driver,cam,g,r)
        for col,val in dict(f,**{a:R.digest(b) for a,b in r.items()}).items():
            assert str(val)==auth[i][col],(n,i,col)
        ref=N.A.measure(n,'Full',i,0.,r['rgb'],r['z'],r['alpha'],im,y,sets)
        before={x['part']:x for x in ref};b=before['fg']
        for line in ref:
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
            scores=N.A.measure(n,key,i,seconds,t1['rgb'],t1['z'],t1['alpha'],im,y,sets)
            data+=scores;after={x['part']:x for x in scores};w=after['fg']
            gain=b['L200']-w['L200'];assert abs(gain-rate['save']/count)<1.e-5
            assert w['miss']==b['miss']-rate['changes'] and w['within5']==b['within5']+rate['correct']+rate['oldRight']
            for m0 in ['meanGain','medianGain']:row[m0]/=count
            allviews.append(dict(scan=n,camera=i,arm=key,fg=count,seconds=seconds,alpha=m['alpha'],rgb=m['rgb'],
                recoveries=m['retries'],gain=gain,gain5=b['L5']-w['L5'],dPSNR=w['psnr']-b['psnr'],
                whole=after['whole']['psnr']-before['whole']['psnr'],**row,**rate))
        if len(allviews)%(7*len(entries))==0:print('NATIVE_JUDGE',n,len(allviews)//len(entries),flush=True)
    assert len(allviews)==21*len(entries);scores=[];tasks=[];summary=[]
    for key,parts in frames.items():
        area,task,mp,obs=physical(n,key,aux,entries[key][2],parts);scores+=area;tasks+=task
        x=summarize(n,key,[r for r in allviews if r['arm']==key],area)
        for name in ('retained','active','tasks','virtual'):x[name]=entries[key][4][name]
        for suffix,arr in [('points',mp),('observations',obs)]:
            f0=p/key/(suffix+'.npz');rk.pack(f0,**arr);assert L.digest(arr)==L.digest(rk.arr(f0));files.append(f0)
        print('NATIVE_NET',n,key,x['Nativepositive'],round(x['Nativenet'],4),x['Unionpositive'],round(x['Unionnet'],4),flush=True)
        summary.append(x)
    for label,rows in [('metrics',data),('views',allviews),('area',scores),('tasks',tasks),('scenes',summary)]:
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
    rec.seal(d,q,files);rec.verify(d,q);print('NATIVE_SCORE',batch,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='native2');p.add_argument('--out',default='judge1')
    p.add_argument('--batch',required=True);p.add_argument('--areas',required=True)
    p.add_argument('--arms',nargs='+',choices=X.KEYS,required=True);p.add_argument('--locks',nargs='+',required=True)
    v=p.parse_args();assert __debug__ and v.batch.isalnum() and len(v.arms)==len(v.locks)
    versions=dict(zip(v.arms,v.locks));assert len(versions)==len(v.arms);R.setup();R.renderer.check_id()
    for n in DEV:run(n,v.tag,v.batch,v.out,v.areas,versions);gc.collect();torch.cuda.empty_cache()
    report(v.tag,v.batch,v.out,v.areas,versions)
