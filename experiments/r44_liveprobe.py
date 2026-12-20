"""44F11. Fixed-depth diagnostic for the three pre-existing F10 books.
Only two extra views per process, followed by a separate release operation.
"""
from . import r44_opencells as C,r44_discover as J,r44_realcap as D
from .r44_discover import task,surf,R,sh,B,P,W,torch
from .r44_opencells import rec,L,I,rk,np,cKDTree,Path,DEV,gc,argparse
from .r44_pairgate import side
BALLS='ca151649a5070cebc1a3ec4be83f68c220ca4fbcedfbce1073f0e3208213f462'
POLICIES=('Legacy','Long','Nearby')
PHASES=('fit','check','protect')
NAME='DepthCheck'
def area(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-spaces'/t)
def folder(t,n,phase,k):
    assert n in DEV and k in POLICIES and phase in PHASES
    if phase=='protect':return W.dest(n,NAME,t+k)
    return area(t)/phase/k/f'scan{n}'
def context(n,t):
    X,part,h=D.parent(n)
    w,_=W.ind.charts(X)
    dev=W.aperture.engine(n,t+'initial')
    W.aperture.selftest(dev)
    return (X,part['stable2'],h,w,dev),part
def centres(n,k):
    a=C.get(n,k,BALLS);old=C.get(n,'Legacy',BALLS)
    dist=cKDTree(old).query(a)[0]*1000.
    return a,dist
def request(n,k,t,step,*files):
    return dict(tag=t,scan=n,key=k,stage=step,balls=BALLS,poses=P.CAMPIN,origin=I.PIN,
        **R.meta(__file__,J.__file__,C.__file__,I.__file__,P.__file__,B.__file__,W.__file__,task.__file__,surf.__file__,side.__file__,*files))
def offers(n,k,views,X,part,dev):
    c,dist=centres(n,k)
    a,raw=J.collapse(views);a['centres']=c
    u=a.pop('rot');num=len(u)
    quat=sh.numpy(surf.quat(B.move(u))) if num else np.empty((0,4),'f4')
    a.update(quat=quat,scale=np.full((num,2),J.SCALE,'f4'),alpha=np.full((num,1),.86,'f4'),kind=np.full(num,3,'i1'))
    assert len(np.unique(a['id']))==num and (a['id']//1920000==a['donor']).all()
    assert (np.linalg.norm(a['x'].astype('f8')-c[a['task']],axis=1)+J.RADIUS<=J.f.RADIUS).all()
    if num:
        layer=J.layer(a);a.update(task.evidence(X,layer,part))
        screen=task.footprint(dev,X,layer,part['stable2'],a)
        task.glimpses(X,layer,a)
    else:
        a.update(strict=np.zeros(0,bool),legal=np.zeros(0,bool),visible=np.zeros((72,0),bool));screen=[]
    a['chosen']=J.pick(a);a['fresh']=dist[a['task']]>=30.
    assert (~a['chosen']|(a['strict']&a['legal']&a['visible'].any(0))).all()
    return a,raw,screen
def counts(n,k,a,**columns):
    c,dist=centres(n,k);assert np.array_equal(c,a['centres'])
    m=a['task']
    assert all(q.shape==m.shape for q in columns.values())
    return [dict(scan=n,policy=k,task=i,mm=dist[i],outside=int(dist[i]>=30.),total=int((m==i).sum()),
        **{name:int(((m==i)&b).sum()) for name,b in columns.items()}) for i in range(24)]
def archive(d,q,a,table,start,**record):
    path=d/'payload.npz';rk.pack(path,**a);digest=L.digest(a);assert digest==L.digest(rk.arr(path))
    rec.table(d/'tasks.csv',table)
    rec.seal(d,q,[d/'request.json',path,d/'tasks.csv'],identity=digest,elapsed=R.now()-start,
        peak=torch.cuda.max_memory_allocated(),**record)
    rec.verify(d,q)
@torch.no_grad()
def fit(t,n):
    X,part,h=D.parent(n)
    K,E,z,proof,extra=P.actual(n,'fit','D1');ki,ei,rgb,phot,_=P.actual(n,'fit','D2a')
    assert torch.equal(K,ki) and torch.equal(E,ei)
    dev=task.O.Device(area(t)/'driver'/f'scan{n}')
    for k in POLICIES:
        start=R.now();torch.cuda.reset_peak_memory_stats()
        d=folder(t,n,'fit',k);c,_=centres(n,k)
        q=dict(source=X.req,parent=h,depth=proof,photo=phot,ids=list(P.PAIRS['fit']),**request(n,k,t,'fit',*extra))
        if (d/'verified.json').exists():rec.verify(d,q);continue
        rec.put(d/'request.json',q)
        views=[J.proposal(sh.numpy(z[i]),sh.numpy(K[i]),sh.numpy(E[i]),sh.numpy(rgb[i]),c,i) for i in range(2)]
        a,raw,screen=offers(n,k,views,X,part,dev)
        summary=counts(n,k,a,strict=a['strict'],legal=a['legal'],fit=a['chosen'],visible=a['visible'].any(0)&a['legal'])
        archive(d,q,a,summary,start,raw=raw,screen=screen)
        print('F11_FIT',n,k,raw,len(a['x']),a['chosen'].sum(),int((a['chosen']&a['fresh']).sum()),flush=True)
def registry(t,phase,h):
    d=area(t)/phase/'sealed';rec.match(d/'verified.json',h);q=rec.verify(d)['request']
    assert q['tag']==t and q['phase']==phase and q['balls']==BALLS and q['origin']==I.PIN
    for f,v in q['code'].items():rec.match(Path(__file__).parent/f,v)
    return q
def get(t,phase,reg,n,k):
    d=folder(t,n,phase,k)
    rec.match(d/'verified.json',reg['pins'][str(n)+k]);r=rec.verify(d)
    if phase=='protect':return r
    assert r['request']['key']==k and r['request']['stage']==phase and r['request']['balls']==BALLS
    a=rk.arr(d/'payload.npz');assert r['identity']==L.digest(a)
    return r,a
@torch.no_grad()
def check(t,n,reg,h):
    K,E,z,proof,extra=P.actual(n,'check','D1')
    for k in POLICIES:
        start=R.now();torch.cuda.reset_peak_memory_stats();d=folder(t,n,'check',k)
        fit0,a=get(t,'fit',reg,n,k)
        q=dict(previous=h,actions=fit0['identity'],ids=list(P.PAIRS['check']),depth=proof,
            **request(n,k,t,'check',*extra))
        if (d/'verified.json').exists():rec.verify(d,q);continue
        rec.put(d/'request.json',q);ids=np.flatnonzero(a['chosen'])
        y=side.ideal(B.move(a['x'][ids]),K,E,z)
        b={j:sh.numpy(v) for j,v in y.items()};b['ids']=ids;b['accepted']=ids[b['yes']]
        assert np.array_equal(b['yes'],b['match']&~b['conflict'])
        def full(x):
            m=np.zeros(len(a['x']),bool);m[ids]=b[x];return m
        rows=counts(n,k,a,fit=a['chosen'],match=full('match'),conflict=full('conflict'),accept=full('yes'))
        archive(d,q,b,rows,start)
        print('F11_CONFIRM',n,k,len(ids),len(b['accepted']),a['fresh'][b['accepted']].sum(),flush=True)
def protect(t,n,reg,h):
    fit0=registry(t,'fit',reg['previous'])
    ctx,part=context(n,t)
    for k in POLICIES:
        g,a=get(t,'fit',fit0,n,k);q,b=get(t,'check',reg,n,k)
        assert q['request']['actions']==g['identity'] and np.array_equal(b['ids'],np.flatnonzero(a['chosen']))
        proof=dict(fit=reg['previous'],check=h,balls=BALLS,policy=k)
        W.write(ctx,t+k,NAME,dict(request=g['request'],hash=g['identity']),a,J.layer(a),
            b['accepted'],proof,(__file__,J.__file__,C.__file__,I.__file__))
        gc.collect();torch.cuda.empty_cache()
def seal(t,phase,h):
    pins={};table=[]
    for n in DEV:
        for k in POLICIES:
            d=folder(t,n,phase,k);a=rec.verify(d);r=a['request']
            if phase=='protect':
                assert a['summary']['valid'] and r['tag']==t+k and r['pin']['check']==h and r['pin']['policy']==k
            else:
                assert r['key']==k and r['balls']==BALLS and r['scan']==n and r['stage']==phase and r['tag']==t
                assert r.get('previous')==h and r['ids']==list(P.PAIRS[phase])
            pins[str(n)+k]=rec.sha(d/'verified.json')
            for row in C.rows(d/'tasks.csv'):
                row['policy']=k;table.append(row)
    assert len(table)==4*24*len(POLICIES)
    d=area(t)/phase/'sealed'
    q=dict(tag=t,phase=phase,balls=BALLS,origin=I.PIN,previous=h,pins=pins,**R.meta(__file__,J.__file__,C.__file__,I.__file__,W.__file__))
    rec.table(d/'tasks.csv',table)
    rec.seal(d,q,[d/'tasks.csv']);rec.verify(d,q);print('F11_SEAL',phase,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=PHASES);p.add_argument('--tag',default='valid1')
    p.add_argument('--prior');z=p.parse_args();assert __debug__ and z.tag.isalnum()
    if z.phase!='fit':reg=registry(z.tag,PHASES[PHASES.index(z.phase)-1],z.prior)
    R.setup();R.renderer.check_id()
    for n in DEV:
        if z.phase=='fit':fit(z.tag,n)
        elif z.phase=='check':check(z.tag,n,reg,z.prior)
        else:protect(z.tag,n,reg,z.prior)
        gc.collect();torch.cuda.empty_cache()
    seal(z.tag,z.phase,z.prior)
