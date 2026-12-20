"""Independent 43G4 readback: no original coefficients in the decoded or direct path."""
from . import r46_kerneltrain as A,r46_degreeread as O,r46_directcuda as U,r46_directread as Q
from .r46_kerneltrain import W,Z,D,K,C,R,sh,rec,la,opt,DEV,np,torch,Path,gc,argparse
from .r46_degreeread import V,DOM
from statistics import mean
OLD='169cd490ac9b93eb3fa85496029dd4a3a3b8a1827644c0e995a01239d0589646'
SCORE='a5ba1d051a81ba8fe51243bc9d17948f364f6743d2de5e2a2cab313e22411ef9'
MODES=('Decode','Direct')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/'results/43G-kernel-read'/t)
def signature():
    return A.signature(__file__,O.__file__,V.__file__,V.geo.__file__,U.__file__,Q.__file__,Q.D.__file__)
def bind(t,h):
    p=A.root(t)/'sealed';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request'];assert q['tag']==t and q['config']==K.profile() and set(q['pins'])==set(map(str,DEV))
    for s,u in q['code'].items():rec.match(Path(__file__).parent/s,u)
    return q
def prior(n):
    p=O.results('order1')/'all';rec.match(p/'verified.json',SCORE)
    q=rec.verify(p)['request'];assert q['fits']==OLD
    u=O.results('order1')/f'scan{n}';rec.match(u/'verified.json',q['reads'][str(n)])
    req=rec.verify(u)['request'];assert req['lock']==OLD
    pred=D.root('order1')/f'scan{n}';b=O.bind('order1',OLD)
    rec.match(pred/'verified.json',b['pins'][str(n)])
    a=rec.verify(pred)['request']
    assert a['n']==n and req['fit']==b['pins'][str(n)] and a['config']==K.profile()
    v=rec.verify(pred/'SH3');assert v['request']['signals']==a['signals'] and v['summary']['step']==24
    return u,pred,a,req
def envelope(x,y):
    # Upper bound per output channel for every direction in real arithmetic.
    e=[];ang=[];sc=[]
    for i in W.slices(len(x['color'])):
        l1=abs(x['color'][i].double()-y['color'][i].double())
        dif=x['coeff'][i].double()-y['coeff'][i].double()
        l2=sum(torch.linalg.vector_norm(dif[:,j:k],dim=1) for j,k in ((0,3),(3,8),(8,15)))
        e.append((l1+l2).amax(1));ang.append(l2.amax(1));sc.append(l1.amax(1))
    x=torch.cat(e);ang=torch.cat(ang);sc=torch.cat(sc)
    assert torch.isfinite(x).all() and (x>=0).all()
    return dict(n=len(x),bound=float(x.max()),mean=float(x.mean()),p99=float(torch.quantile(x,.99)),
        over=int((x>Z.EPS).sum()),over20=int((x>2.e-5).sum()),dc=float(sc.max()),angular=float(ang.max()))
def load(n,t,pin):
    # Extract both model forms from the compact model and its own geometry only.
    p=A.root(t)/f'scan{n}';rec.match(p/'verified.json',pin);a=rec.verify(p)
    assert a['request']['scan']==n and a['request']['tag']==t and a['request']['config']==K.profile()
    g=a['summary']['geometry'];geo=Q.D.geometry(p,g)
    path=p/'angles.bin';N=len(geo['xyz'])
    params=U.stream(path,N,g)
    with path.open('rb') as f:obj,stat,c=Z.decode(f,geo['xyz'],g)
    assert stat['literal']==0 and C.hash_tensor(c)==a['summary']['centers'] and torch.equal(c,params[-1])
    assert all(a['summary'][key]==val for key,val in stat.items())
    return geo,dict(geo,**obj),U.runner(U.load(),geo['xyz'],params),a
def traces(d,p):
    a=O.table(d/'trace.csv');b=O.table(p/'SH3/trace.csv')
    keys=('obj','mse','deployed','reg','full','std')
    assert len(a)==len(b)==6
    out=[]
    for u,v in zip(a,b):
        assert int(u['step'])==int(v['step'])
        out.append(dict(step=int(u['step']),**{k:float(u[k])-float(v[k]) for k in keys}))
    return out
@torch.no_grad()
def run(n,t,h):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    book=bind(t,h)
    geo,decode,live,pred=load(n,t,book['pins'][str(n)])
    old,fitted,fit,proof=prior(n);req0=pred['request'];d=A.root(t)/f'scan{n}'
    assert fit['signals']==rec.read(d/'front.json') and fit['geometry']==req0['parent']
    assert fit['signals']['geometry']==sh.geo_digest(geo)
    col,ix=D.read(fitted/'SH3/angular.bin',1016064,'SH3');assert (ix==3).all()
    ref=dict(geo,**col);audit=envelope(decode,ref);steps=traces(d,fitted)
    baseline={int(r['view']):r for r in O.table(old/'hash.csv') if r['arm']=='SH3'}
    targets={(int(r['camera']),r['part']):r for r in O.table(old/'metrics.csv') if r['arm']=='SH3'}
    assert len(baseline)==25 and len(targets)==75
    rt=V.target(DEV);assert V.ready(DEV)==rec.read(rt/'eligibility.json')
    views,_,_,m=V.bank34(n,DEV,rt);zones=V.geo.Zones(n)
    assert proof['manifest']==m and len(views)==25
    req=dict(scan=n,tag=t,prediction=h,prior=OLD,history=SCORE,pin=book['pins'][str(n)],source=zones.hashes,
             manifest=m,library=rec.sha(U.place()[0]/'verified.json'),**signature())
    out=root(t)/f'scan{n}'
    if (out/'verified.json').exists():rec.verify(out,req);return
    rec.put(out/'request.json',req)
    pixels=[];metrics=[]
    for v,k,e,im,y,sets in views:
        mask=sets['fg'][0]&(y>0);z=zones.camera(k,e,y.double(),mask)
        parts=V.v42.add_domain(sets,z,mask)
        camera=R.P.View('kernel',k,e,1200,1600,'readout',-1);c=Q.center(camera)
        a=R.render(ref,camera)
        for key in ('id','z','alpha','rgb'):assert V.msha(a[key])==baseline[v][key],(n,v,key)
        for method in MODES:
            now=R.now()
            obj=decode if method=='Decode' else Q.uniform(geo,live(c))
            render=R.render(obj,camera)
            u,x=Q.compare(n,v,method,a,render,(im,y,parts),targets,R.now()-now)
            pixels.append(u);metrics+=x
            del render,obj
        del a
    assert len(pixels)==50 and len(metrics)==150
    summary=[]
    for mode in MODES:
        pix=[r for r in pixels if r['method']==mode];scores=[r for r in metrics if r['method']==mode]
        a={k:mean(r['db'] for r in scores if r['part']==k) for k in DOM}
        summary.append(dict(scan=n,method=mode,rgb=max(r['peak'] for r in pix),rms=max(r['rms'] for r in pix),
           db=max(abs(r['delta']) for r in scores),ssim=max(abs(r['ds']) for r in scores),changed=sum(r['changed'] for r in pix),
           samples=sum(r['samples'] for r in pix),diff=mean(r['delta'] for r in scores if r['part']=='whole'),**a))
    files=[out/'request.json']
    for k,rows in (('summary',summary),('bounds',[audit]),('metrics',metrics),('pixels',pixels),('steps',steps)):
        name=out/(k+'.csv');rec.table(name,rows);files.append(name)
    rec.seal(out,req,files,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
    rec.verify(out,req)
    print('KERNEL_READ',n,audit['over'],audit['bound'],max(r['rgb'] for r in summary),flush=True)
def report(t,h):
    book=bind(t,h);pins={};rows=[];bounds=[];steps=[]
    for n in DEV:
        d=root(t)/f'scan{n}';q=rec.verify(d)['request']
        assert q['scan']==n and q['prediction']==h and q['pin']==book['pins'][str(n)] and q['code']==signature()['code']
        pins[str(n)]=rec.sha(d/'verified.json')
        r,=O.table(d/'bounds.csv');assert int(r['n'])==1016064
        bounds.append(dict(scan=n,**r));steps.extend(dict(scan=n,**a) for a in O.table(d/'steps.csv'))
        rows+=O.table(d/'summary.csv')
    total=[]
    for k in MODES:
        r=[x for x in rows if x['method']==k];assert len(r)==len(DEV)
        u=dict(method=k)
        for key in r[0]:
            if key in ('scan','method'):continue
            fn=sum if key in ('changed','samples') else max if key in ('rgb','rms','db','ssim') else mean
            u[key]=fn(float(z[key]) for z in r)
        total.append(u)
    dst=root(t)/'all';files=[]
    for name,data in (('bounds',bounds),('summary',total),('scenes',rows),('steps',steps)):
        f=dst/(name+'.csv');rec.table(f,data);files.append(f)
    ok=all(int(x['over'])==0 for x in bounds)
    image=all(x['rgb']<=2.e-5 and x['db']<1.e-4 for x in total)
    req=dict(tag=t,prediction=h,pins=pins,old=OLD,**signature())
    rec.seal(dst,req,files,real_bound=ok,image=image);rec.verify(dst,req)
    print('KERNEL_REPORT',ok,image,rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['test','score','report'])
    p.add_argument('--scan',type=int,nargs='+',choices=DEV,default=list(DEV))
    p.add_argument('--tag',default='basis1');p.add_argument('--lock')
    a=p.parse_args();assert __debug__
    if a.action=='test':
        print('KERNEL_LIB',rec.verify(U.place()[0])['request']['source'][:10])
        for n in DEV:
            old,pred,fit,proof=prior(n)
            assert len(O.table(pred/'SH3/trace.csv'))==6
            assert len(O.table(old/'metrics.csv'))==450
            print('KERNEL_INPUT',n,fit['signals']['geometry'][:12],flush=True)
    elif a.action=='report':report(a.tag,a.lock)
    else:
        R.setup();V.renderer.check_id();V.cv2.setNumThreads(1)
        for n in a.scan:run(n,a.tag,a.lock);gc.collect();torch.cuda.empty_cache()
