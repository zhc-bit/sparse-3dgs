"""44G3c. Score-only. First lock both selected and post-rollback 3D sets for all scenes."""
from . import r44_sparsejoint as J,r44_latticescore as H
from .r44_sparsejoint import S,A,R,L,P,sh,rec,torch,np,Path,DEV,time,gc,csv,argparse,ORDERS,B
from statistics import mean
Q,N=H.Q,H.N
REF='250b433ca71d6d4448237be14a9cadde63386bc54ca716deb4395a8b3e3924b1'
ARMS=('Full','Holes')+tuple(a+k for k in ORDERS for a in ('Joint','Raw','Kept'))
ZONES=('all',*H.B.ZONE)
def book(t,h):
    d=S.root(t)/'sealed';rec.match(d/'verified.json',h)
    q=rec.verify(d)['request']
    assert q['training']==S.PIN and q['tag']==t and set(q['pins'])==set(map(str,DEV))
    for k,v in q['code'].items():rec.match(Path(__file__).parent/k,v)
    return q
def field(n,t,q):
    X,donor,u=A.load(n,'pair1',S.PIN)
    idx,h=S.load(n,q['source'])
    bank={}
    for k in ORDERS:
        p=J.dirs(t,n,k);rec.match(p/'verified.json',q['pins'][str(n)][k])
        a=rec.verify(p)
        assert a['request']['selection']==h and a['stats']['violations']==0 and a['parent']==X.s.fingerprint
        raw,post,kept=J.recover(p/'delta.npz',donor,idx[k])
        assert len(kept)==a['stats']['kept']
        bank[k]=(raw,post)
    return X,donor,bank
def truth(n):
    d=H.root('read1')
    rec.match(d/'all/verified.json',REF)
    q=rec.verify(d/'all')['request'];assert q['training']==S.PIN
    f=d/f'scan{n}';rec.match(f/'verified.json',q['scans'][str(n)])
    rec.verify(f)
    return {(int(x['camera']),x['arm'],x['part']):x for x in A.table(f/'metrics.csv') if x['arm'] in ARMS[:2]}
def readings(v,X,donor,d,ctx):
    cam,g=R.forward(X.obj,v);a=R.render(X.obj,v)
    yield 'Full',a
    b=R.render(donor,v);h=(a['id']<0)&(b['id']>=0)
    yield 'Holes',{k:torch.where(h[:,:,None] if k=='rgb' else h,b[k],a[k]) for k in a}
    for key,(raw,data) in d.items():
        yield 'Joint'+key,J.joint(v,cam,g,data,ctx)
        yield 'Raw'+key,J.reserve(v,a,raw,ctx)
        yield 'Kept'+key,J.reserve(v,a,data,ctx)
def baseline(a,sel,labels,y):
    t=y[sel].double();z=N.depths(a['z'])[sel]
    m=(labels%8)
    group=torch.stack([torch.ones(len(t),dtype=torch.bool,device=t.device),*[m==j for j in range(len(H.B.ZONE))]]).double()
    assert (group[1:].sum(0)==1).all() and z.shape==t.shape
    return t,z,(z-t).abs().clamp_max(200.),group
def changes(n,v,key,ref,sel,b,base,cur):
    t,za,u,group=ref
    zb=N.depths(b['z'])[sel];w=(zb-t).abs().clamp_max(200.)
    was=~za.isfinite();now=~zb.isfinite();extra=was&~now;old=~was&~now
    diff=u-w
    e=dict(n=torch.ones_like(t),mass=diff,plus=diff.clamp_min(0.),minus=(-diff).clamp_min(0.),repair=(u>5.)&(w<=5.),
        damage=(u<=5.)&(w>5.),break20=(u<=20.)&(w>20.),filled=extra,correct=extra&(w<=5.),incorrect=extra&(w>20.),
        closer=extra&(zb<t-20.),farther=extra&(zb>t+20.),lost=~was&now,moved=old&(za!=zb),
        gain_miss=diff*was,gain_hit=diff*(~was),old_fix=old&(u>5.)&(w<=5.),early=(zb<t-5.),late=(zb>t+5.)&~now)
    out=sh.numpy(group@torch.stack(list(e.values()),1).double())
    assert np.max(abs(out[0]-out[1:].sum(0)))<1.e-5
    a=[dict(scan=n,camera=v,arm=key,zone=q,N=len(t),**{k:float(x) for k,x in zip(e,r)}) for q,r in zip(ZONES,out)]
    c=a[0]
    assert len(t)==base['n']==cur['n'] and abs(c['mass']/len(t)-base['L200']+cur['L200'])<1.e-6
    assert c['repair']-c['damage']==cur['within5']-base['within5']
    assert c['lost']-c['filled']==cur['miss']-base['miss'] and c['incorrect']==c['closer']+c['farther']
    if not key.startswith('Joint'):assert not c['lost'] and not c['moved'] and not c['damage']
    return a
@torch.no_grad()
def run(n,t,h,q):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    d=S.root(t)/'read'/f'scan{n}';X,donor,items=field(n,t,q)
    ctx=J.anchors(X.E);control=truth(n)
    rt=N.target(DEV);assert N.ready(DEV)==rec.read(rt/'eligibility.json')
    cameras=Q.views(n);bank,_,_,hh=N.bank34(n,DEV,rt);zones=N.geo.Zones(n)
    assert len(bank)==25 and len(control)==100
    req=dict(tag=t,prediction=h,reference=REF,scan=n,truth=zones.hashes,cameras=hh,arms=list(ARMS),
        **R.meta(__file__,J.__file__,S.__file__,H.__file__,B.__file__,N.__file__,Q.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    metrics=[];events=[];cost=[]
    for j,(v,k,e,rgb,y,sets) in enumerate(bank):
        cam=cameras[v];assert np.array_equal(k,cam.k) and np.array_equal(e,cam.e)
        sel=sets['fg'][0]&(y>0);labels=zones.camera(k,e,y.double(),sel)
        seen=[];ts=R.now()
        for key,b in readings(cam,X,donor,items,ctx):
            dt=R.now()-ts;seen.append(key)
            rows=N.measure(n,key,v,dt,b['rgb'],b['z'],b['alpha'],rgb,y,sets)
            cur,=[x for x in rows if x['part']=='fg']
            if key in ARMS[:2]:
                for a in rows:
                    r=control[v,key,a['part']]
                    for f in ('n','psnr','L5','L200','within5','miss','early','late'):assert abs(a[f]-float(r[f]))<1.e-5
            if key=='Full':
                base=cur;ref=baseline(b,sel,labels,y)
            events+=changes(n,v,key,ref,sel,b,base,cur)
            metrics+=rows
            cost.append(dict(scan=n,camera=v,key=key,release=J.amplitude(ctx,cam),elapsed=dt))
            ts=R.now()
        assert tuple(seen)==ARMS
        if (j+1)%5==0:print('SPARSE_READ',n,j+1,round(R.now()-start,2),flush=True)
    files=[d/'request.json']
    for k,a in [('metrics',metrics),('events',events),('diagnostics',cost)]:
        f=d/(k+'.csv');rec.table(f,a);files.append(f)
    rec.seal(d,req,files,elapsed=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
def average(rows,cols,query):
    a=[x for x in rows if all(x[k]==v for k,v in query.items())]
    assert len(a)==len(set(x['scan'] for x in a))==len(DEV)
    return dict(**query,**{k:mean(x[k] for x in a) for k in cols})
def report(t,h):
    d=S.root(t)/'read';pins={};sc=[];ev=[]
    for n in DEV:
        p=d/f'scan{n}';a=rec.verify(p)['request']
        assert a['prediction']==h and a['reference']==REF and a['scan']==n and a['arms']==list(ARMS)
        pins[str(n)]=rec.sha(p/'verified.json');x=A.table(p/'metrics.csv');y=A.table(p/'events.csv')
        for key in ARMS:
            r=dict(scan=n,arm=key)
            for part in ('fg','whole'):
                b=[u for u in x if u['arm']==key and u['part']==part]
                assert len(b)==25==len({u['camera'] for u in b})
                for j in ('psnr','ssim','L5','L20','L200'):
                    r[part+'_'+j]=mean(float(u[j]) for u in b)
                for j in ('within5','miss','early','late'):
                    r[part+'_'+j]=mean(int(u[j])/int(u['n']) for u in b)
            sc.append(r)
            for zone in ZONES:
                b=[u for u in y if u['arm']==key and u['zone']==zone]
                assert len(b)==25==len({u['camera'] for u in b})
                fields=[j for j in y[0] if j not in ('scan','camera','arm','zone','N')]
                z=dict(scan=n,arm=key,zone=zone)
                for j in fields:z[j]=mean(float(u[j])/int(u['N']) for u in b)
                ev.append(z)
    av=[average(sc,[j for j in sc[0] if j not in ('scan','arm')],dict(arm=k)) for k in ARMS]
    reg=[average(ev,fields,dict(arm=k,zone=z)) for k in ARMS for z in ZONES]
    for a,b in zip(av,[x for x in reg if x['zone']=='all']):
        assert a['arm']==b['arm'] and abs(av[0]['fg_L200']-a['fg_L200']-b['mass'])<1.e-6
    p=d/'all';req=dict(tag=t,prediction=h,scans=pins,reference=REF,**R.meta(__file__,J.__file__,N.__file__))
    files=[]
    for k,a in [('scenes',sc),('events',ev),('average',av),('regions',reg)]:
        f=p/(k+'.csv');rec.table(f,a);files.append(f)
    rec.seal(p,req,files);rec.verify(p,req)
    print('SPARSE_RESULT',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=('score','report'))
    p.add_argument('--tag',default='guard1');p.add_argument('--seal',required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=DEV,default=list(DEV))
    a=p.parse_args();assert __debug__;q=book(a.tag,a.seal)
    if a.step=='report':report(a.tag,a.seal)
    else:
        R.setup();R.renderer.check_id()
        for n in a.scan:run(n,a.tag,a.seal,q);gc.collect();torch.cuda.empty_cache()
