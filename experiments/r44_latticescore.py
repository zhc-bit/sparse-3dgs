"""44G3b score-only side. All per-ray routes are sealed before loading references.
The optional perfect selection calculation never exports a decision map.
"""
from . import r44_latticeroute as Q,r44_fullbounds as B
from .r44_latticeroute import A,R,L,P,sh,rec,torch,np,Path,DEV,time,gc,csv,argparse
from statistics import mean
from . import r43_score as N
ARMS=('Full','Crop','Holes','Single','Double','Weak','Choose','Shuffled','RGBonly','DepthOnly')
CEILING=('Reach','One','Two','Choose')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-read'/t)
def book(h):
    p=Q.root('route1')/'sealed';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request']
    for k,v in q['code'].items():rec.match(Path(__file__).parent/k,v)
    assert q['tag']=='route1' and len(q['training'])==64
    return q
def fetch(n,q):
    d=Q.root('route1')/f'scan{n}';rec.match(d/'verified.json',q['pins'][str(n)])
    f=rec.verify(d)['request'];assert f['training']==q['training'] and f['scan']==n and f['masks']==list(Q.NAMES)
    a={int(row['view']):row for row in A.table(d/'manifest.csv')}
    X,other,info=A.load(n,'pair1',q['training'])
    return X,other,info,d,a
def events(n,v,sel,labels,y,a,b,m):
    za=N.depths(a['z'])[sel];zb=N.depths(b['z'])[sel];truth=y[sel].double()
    ra=za-truth;rb=zb-truth;u=ra.abs().clamp_max(200.);w=rb.abs().clamp_max(200.)
    dz=u-w;nu=(~zb.isfinite()).double()-(~za.isfinite()).double()
    assert not ((~zb.isfinite())&m['Reach'][sel]).any()
    blocks={'all':torch.ones_like(truth,dtype=torch.bool)}
    for j,k in enumerate(B.ZONE):blocks[k]=(labels%8)==j
    C=torch.stack(list(blocks.values())).double()
    assert (C[1:].sum(0)==1).all()
    ev=dict(n=torch.ones_like(u),full=u,crop=w,full_miss=~za.isfinite(),crop_miss=~zb.isfinite(),
        full_early=ra< -5.,full_late=(ra>5.)&za.isfinite(),
        dL=dz,d5=u.clamp_max(5.)-w.clamp_max(5.),positive=dz.clamp_min(0.),negative=(-dz).clamp_min(0.),
        fixed=(u>5.)&(w<=5.),broken=(u<=5.)&(w>5.),H20=(u<=20.)&(w>20.),R20=(u>20.)&(w<=20.),
        miss_delta=nu,early_delta=(rb< -5.).double()-(ra< -5.).double(),
        late_delta=((rb>5.)&zb.isfinite()).double()-((ra>5.)&za.isfinite()).double(),
        was_early=(ra< -5.)&(w<=5.),was_late=(ra>5.)&za.isfinite()&(w<=5.),
        was_miss=(~za.isfinite())&(w<=5.),new_early=(rb< -5.)&(u<=5.),new_late=(rb>5.)&zb.isfinite()&(u<=5.))
    Y=torch.stack(list(ev.values()),1).double()
    out=[]
    for name in ('Crop',*Q.NAMES):
        h=blocks['all'] if name=='Crop' else m[name][sel]
        val=sh.numpy((C*h[None])@Y)
        assert np.max(np.abs(val[0]-val[1:].sum(0)))<2.e-5
        out.extend(dict(scan=n,camera=v,group=k,route=name,N=len(u),**{key:float(t) for key,t in zip(ev,r)})
                for k,r in zip(blocks,val))
    return out
def validate(n,v,a,b,m,prior,proof,cross,rgb):
    assert {k:str(u) for k,u in Q.ref(n,v,a,b,m).items()}==prior
    assert N.msha(a['rgb'])==rgb
    for key,result in [('Native',a),('K',b)]:
        p=proof[key];assert p['view']==v
        for k in ('id','z','alpha'):assert N.msha(result[k])==p['sha'][k]
    assert all(torch.equal(m[key],cross[key]) for key in Q.NAMES)
def evaluate(n,v,y,truth,sets,a,b,m,proof,rows):
    events={r['route']:r for r in rows if r['group']=='all'}
    scores=[];sel={}
    for key in ARMS:
        if key in ('Full','Crop'):r=a if key=='Full' else b
        else:
            k='Choose' if key in ('RGBonly','DepthOnly') else key
            c=m[k];r={}
            for f in ('rgb','z','alpha'):
                if (f=='rgb' and key=='DepthOnly') or (f!='rgb' and key=='RGBonly'):r[f]=a[f]
                else:r[f]=torch.where(c[:,:,None] if f=='rgb' else c,b[f],a[f])
        measures=N.measure(n,key,v,0.,r['rgb'],r['z'],r['alpha'],truth,y,sets)
        fg,=[x for x in measures if x['part']=='fg']
        sel[key]=fg
        if key in ('Full','Crop'):
            source=proof['Native' if key=='Full' else 'K']['metrics']
            for x in measures:
                ref,=[z for z in source if z['part']==x['part']]
                for f in ('n','L5','L200','within5','late','miss','early'):assert abs(x[f]-ref[f])<1.e-5
        scores+=measures
    assert len(scores)==len(ARMS)*2
    base=sel['Full']
    for k in ('Crop','Holes','Single','Double','Weak','Choose','Shuffled'):
        e=events[k];z=sel[k];count=base['n']
        assert abs(e['dL']/count-base['L200']+z['L200'])<1.e-6
        assert abs(e['d5']/count-base['L5']+z['L5'])<1.e-6
        assert e['fixed']-e['broken']==z['within5']-base['within5']
        for key in ('early','late','miss'):assert e[key+'_delta']==z[key]-base[key]
        assert e['was_early']+e['was_late']+e['was_miss']==e['fixed']
    assert sel['DepthOnly']['psnr']==base['psnr'] and sel['RGBonly']['L200']==base['L200']
    assert sel['DepthOnly']['L200']==sel['Choose']['L200'] and sel['RGBonly']['psnr']==sel['Choose']['psnr']
    for k in ('n','positive','negative','dL','fixed','broken','H20'):
        assert abs(events['Double'][k]+events['Weak'][k]-events['Choose'][k])<1.e-4
    return scores
@torch.no_grad()
def run(n,t,h,q):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    X,obj,info,d,records=fetch(n,q)
    colors=B.hue(n);views=Q.views(n);hist={key:B.load(n,key)[:2] for key in B.ARM}
    rt=N.target(DEV);assert N.ready(DEV)==rec.read(rt/'eligibility.json')
    bank,_,_,hh=N.bank34(n,DEV,rt);zones=N.geo.Zones(n)
    assert len(bank)==25 and set(x[0] for x in bank)==set(records)==set(views)
    assert all(hh==i['request']['proof'] and zones.hashes==i['request']['source'] for _,i in hist.values())
    seals={k:rec.sha(p/'verified.json') for k,(p,_) in hist.items()}
    req=dict(scan=n,tag=t,prediction=h,training=q['training'],prior=seals,source=B.PROOF,
        truth=zones.hashes,cameras=hh,arms=list(ARMS),**R.meta(__file__,A.__file__,B.__file__,Q.__file__,N.__file__))
    out=root(t)/f'scan{n}'
    if (out/'verified.json').exists():rec.verify(out,req);return
    rec.put(out/'request.json',req)
    tables={'metrics':[],'events':[],'proof':[]}
    F,C=map(Q.tensor,(info['Full'],info['Crop']))
    with np.load(d/'selection.npz',allow_pickle=False) as z:
        for j,(v,k,e,im,y,sets) in enumerate(bank):
            camera=views[v];assert np.array_equal(camera.k,k) and np.array_equal(camera.e,e)
            a=R.render(X.obj,camera);b=R.render(obj,camera)
            m=Q.restore(z['v'+str(v)],a['id'].shape)
            f=f'v{v:02d}/verified.json'
            proof={name:rec.read(p/f,u['files'][f]) for name,(p,u) in hist.items()}
            validate(n,v,a,b,m,records[v],proof,Q.route(n,v,a,b,F,C),colors[v])
            sel=sets['fg'][0]&(y>0);labels=zones.camera(k,e,y.double(),sel)
            stats=events(n,v,sel,labels,y,a,b,m)
            res=evaluate(n,v,y,im,sets,a,b,m,proof,stats)
            tables['events']+=stats;tables['metrics']+=res;tables['proof'].append(records[v])
            del a,b,m,sel,labels
            if (j+1)%5==0:print('G3_READ',n,j+1,round(R.now()-start,2),flush=True)
    files=[out/'request.json']
    for name,r in tables.items():
        p=out/(name+'.csv');rec.table(p,r);files.append(p)
    rec.seal(out,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(out,req)
def summary(t,h):
    q=book(h);pins={};scores=[];events=[];means=[];overall=[]
    for n in DEV:
        p=root(t)/f'scan{n}';r=rec.verify(p)['request'];pins[str(n)]=rec.sha(p/'verified.json')
        assert r['prediction']==h and r['scan']==n and r['training']==q['training'] and r['tag']==t
        a=A.table(p/'metrics.csv');b=A.table(p/'events.csv')
        for field in ('fg','whole'):
            for key in ARMS:
                rows=[x for x in a if x['arm']==key and x['part']==field]
                assert len(rows)==25 and len({x['camera'] for x in rows})==25
                y=dict(scan=n,part=field,arm=key)
                for k in ('L5','L20','L200','psnr','ssim'):y[k]=mean(float(x[k]) for x in rows)
                for k in ('within5','miss','early','late'):y[k]=mean(int(x[k])/int(x['n']) for x in rows)
                scores.append(y)
        for name in ('Crop',*Q.NAMES):
            for k in ('all',*B.ZONE):
                rows=[x for x in b if x['route']==name and x['group']==k]
                assert len(rows)==25 and len({x['camera'] for x in rows})==25
                # Contributions are normalized to the entire valid foreground of each view.
                y=dict(scan=n,group=k,route=name)
                for f in rows[0]:
                    if f not in ('scan','camera','N','group','route'):
                        y[f]=mean(float(x[f])/int(x['N']) for x in rows)
                events.append(y)
    for a,keys,dst in ((scores,('part','arm'),means),(events,('group','route'),overall)):
        for x in a:
            if x['scan']!=DEV[0]:continue
            rows=[r for r in a if all(r[k]==x[k] for k in keys)]
            assert len(rows)==4
            dst.append({k:(x[k] if k in keys else mean(float(r[k]) for r in rows)) for k in x if k!='scan'})
    ref={r['arm']:r for r in means if r['part']=='fg'};e={r['route']:r for r in overall if r['group']=='all'}
    for name in ('Crop','Holes','Single','Double','Weak','Choose','Shuffled'):
        assert abs(e[name]['dL']-ref['Full']['L200']+ref[name]['L200'])<1.e-6
    for k in ('n','positive','negative'):
        assert all(e[a][k]+1.e-8>=e[b][k] for a,b in zip(('Crop',*CEILING[:-1]),CEILING))
    d=root(t)/'all';req=dict(tag=t,prediction=h,training=q['training'],scans=pins,
         **R.meta(__file__,B.__file__,Q.__file__,N.__file__))
    files=[]
    for key,r in [('scenes',scores),('events',events),('average',means),('regions',overall)]:
        p=d/(key+'.csv');rec.table(p,r);files.append(p)
    rec.seal(d,req,files);rec.verify(d,req)
    print('G3_SCORE',rec.sha(d/'verified.json'),flush=True)
def unit():
    from . import r33_full
    from unittest.mock import patch
    t=torch.Generator().manual_seed(172);shape=(53,61)
    y=torch.full(shape,650.);fg=torch.rand(shape,generator=t)>.15
    im=torch.rand((*shape,3),generator=t)
    def view():
        i=torch.randint(-1,9,shape,generator=t)
        z=torch.where(i<0,0.,torch.rand(shape,generator=t)*.04+.63)
        return dict(id=i,z=z,alpha=torch.where(i<0,.1,.95),rgb=torch.rand((*shape,3),generator=t))
    a=view();b=view();ones=torch.ones_like(fg)
    keep=torch.arange(9)<2
    f=dict(legacy=keep,dual=keep,strong=keep.int()*2)
    c=dict(safe=~keep,strong=torch.arange(9)%4)
    m=Q.route(24,1,a,b,f,c)
    labels=torch.randint(0,6,(int(fg.sum()),),generator=t)
    r=events(24,1,fg,labels,y,a,b,m)
    sets={k:(x,ones[5:-5,5:-5]) for k,x in [('whole',ones),('fg',fg)]}
    with patch.object(r33_full,'T',lambda x:torch.as_tensor(x,dtype=torch.float32)):
        proof={k:dict(metrics=N.measure(24,k,1,0.,p['rgb'],p['z'],p['alpha'],im,y,sets))
               for k,p in [('Native',a),('K',b)]}
        rows=evaluate(24,1,y,im,sets,a,b,m,proof,r)
    assert len(r)==70 and len(rows)==20
    print('G3_UNIT',len(rows),len(r),flush=True)
if __name__=='__main__':
    x=argparse.ArgumentParser();x.add_argument('action',choices=('run','seal','test'))
    x.add_argument('--tag',default='read1');x.add_argument('--lock')
    a=x.parse_args();assert __debug__
    if a.action=='test':
        torch.set_num_threads(2);unit()
        for n in DEV:
            colors=B.hue(n)
            assert set(colors)==set(Q.views(n)) and all(len(v)==64 for v in colors.values())
        assert hasattr(N,'depths') and len(B.ZONE)==6
        print('G3_READ_CHECK',flush=True)
    elif a.action=='seal':summary(a.tag,a.lock)
    else:
        R.setup();R.renderer.check_id();q=book(a.lock)
        for n in DEV:run(n,a.tag,a.lock,q);gc.collect();torch.cuda.empty_cache()
