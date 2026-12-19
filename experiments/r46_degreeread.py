"""Independent held-camera reader for pre-selected degree allocations.
A signed, concurrent uniform SH3 fit is the reference; prior K establishes geometry.
"""
from . import r46_degree as D,r43_score as V
from .r46_degree import K,C,sh,rec,R,Path,torch,np,DEV,ARMS,argparse,gc
import statistics as st,csv
DOM=('whole','fg','common')
COL=('psnr','ssim','mse','L200','L5')
def results(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/'results/43G-reads'/t)
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def bind(tag,pin):
    p=D.root(tag)/'sealed'
    rec.match(p/'verified.json',pin);r=rec.verify(p)['request']
    assert set(r['pins'])==set(map(str,DEV)) and r['tag']==tag and r['arms']==list(ARMS)
    for name,h in r['code'].items():rec.match(Path(__file__).parent/name,h)
    return r
def load(n,t,h):
    x=D.root(t)/f'scan{n}';rec.match(x/'verified.json',h)
    p=rec.verify(x);q=p['request']
    assert q['n']==n and q['config']==K.profile() and q['step']==24
    orig,spec=rec.parent(n,K.NATIVE)
    assert spec['field']['sha']==q['geometry']
    parent=sh.tensors(sh.read(rec.match(orig/'field.npz',q['geometry'])))
    base={k:parent[k] for k in sh.GEOMETRY}
    bank={};fit={}
    for a in ARMS:
        r=rec.verify(x/a);u=r['request']
        assert u['geometry']==q['geometry'] and u['arm']==a and u['signals']==q['signals']
        y,ix=D.read(x/a/'angular.bin',len(base['xyz']),a)
        assert C.hash_tensor(ix)==u['choice'] and D.counts(ix)==r['summary']['order']
        bank[a]=dict(**y,**base);fit[a]=r['summary']
    assert fit['Shuffle']['bytes']==fit['Spectrum']['bytes'] and fit['Shuffle']['order']==fit['Spectrum']['order']
    return q,parent,bank,fit
@torch.no_grad()
def run(n,t,pin):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    book=bind(t,pin);fp=book['pins'][str(n)]
    q,parent,bank,fit=load(n,t,fp);root,old=V.read_parent(n,K.NATIVE,dict(field=q['geometry']))
    target=V.target(DEV);assert V.ready(DEV)==rec.read(target/'eligibility.json')
    views,_,_,h=V.bank34(n,DEV,target)
    zone=V.geo.Zones(n);assert len(views)==25 and h==old['request']['proof'] and zone.hashes==old['request']['source']
    req=dict(scan=n,tag=t,lock=pin,fit=fp,manifest=h,prior=rec.sha(root/'verified.json'),
         **D.signature(__file__,V.__file__,V.geo.__file__,V.v42.__file__))
    dst=results(t)/f'scan{n}'
    if (dst/'verified.json').exists():rec.verify(dst,req);return
    rec.put(dst/'request.json',req);files=[dst/'request.json'];out=[];digests=[]
    for j,(v,k,e,im,y,sets) in enumerate(views):
        f=f'v{v:02d}/verified.json';m=rec.read(root/f,old['files'][f])
        assert m['view']==v
        ref=V.predict(parent,k,e)
        for key,h0 in m['sha'].items():assert V.msha(ref[key])==h0,(n,v,key)
        valid=sets['fg'][0]&(y>0);zones=zone.camera(k,e,y.double(),valid)
        domains=V.v42.add_domain(sets,zones,valid)
        refrows={r['part']:r for r in m['metrics']}
        for name,obj in bank.items():
            u=R.now();outp=V.predict(obj,k,e);dt=R.now()-u
            V.small_checks(outp,ref,True)
            digests.append(dict(view=v,arm=name,rgb=V.msha(outp['rgb']),alpha=m['sha']['alpha'],z=m['sha']['z'],id=m['sha']['id']))
            scores=V.measure(n,name,v,dt,outp['rgb'],outp['z'],outp['alpha'],im,y,domains)
            for r in scores:
                for k0 in ['n','pixels','miss','L200','L5','windows']:assert r[k0]==refrows[r['part']][k0]
                out.append(r)
            del outp
        if (j+1)%5==0:print('DEG_FRAME',n,j+1,round(R.now()-start,1),flush=True)
    assert len(out)==450 and len(digests)==150
    stats=[]
    for mode in ARMS:
        b=fit[mode]
        for part in DOM:
            m=[z for z in out if z['arm']==mode and z['part']==part]
            assert len(m)==25 and len(set(z['camera'] for z in m))==25
            stats.append(dict(scan=n,arm=mode,part=part,bytes=b['bytes'],train=b['source_psnr'],angular=b['angular'],
                **{name:st.mean(v[name] for v in m) for name in COL}))
    for name,rows in [('metrics',out),('hash',digests),('summary',stats)]:
        f=dst/(name+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(dst,req,files,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-start)
    rec.verify(dst,req)
    print('DEG_SCORED',n,*[round(r['psnr'],6) for r in stats if r['part']=='whole'],flush=True)
def report(t,pin):
    book=bind(t,pin)
    details=[];proof={};paired=[]
    for n in DEV:
        dst=results(t)/f'scan{n}';q=rec.verify(dst)
        assert q['request']['lock']==pin and q['request']['fit']==book['pins'][str(n)]
        proof[str(n)]=rec.sha(dst/'verified.json')
        data=table(dst/'summary.csv');assert len(data)==18
        for role in DOM:
            rows={z['arm']:z for z in data if z['part']==role}
            assert set(rows)==set(ARMS)
            for name,r in rows.items():
                assert r['L200']==rows['SH3']['L200'] and r['L5']==rows['SH3']['L5']
                stats=dict(scan=n,part=role,arm=name,bytes=int(r['bytes']),saving=1-int(r['bytes'])/int(rows['SH3']['bytes']))
                stats.update({k:float(r[k]) for k in (*COL,'train','angular')})
                for ref in ('SH3','Shuffle','SH1','SH2'):
                    for k in ('psnr','ssim'):stats[k+'_'+ref]=float(r[k])-float(rows[ref][k])
                details.append(stats)
            vals=table(dst/'metrics.csv')
            for name in ARMS:
                a={int(r['camera']):r for r in vals if r['part']==role and r['arm']==name}
                b={int(r['camera']):r for r in vals if r['part']==role and r['arm']=='SH3'}
                assert set(a)==set(b) and len(a)==25
                for v in a:paired.append(dict(scan=n,part=role,arm=name,camera=v,
                    **{k:float(a[v][k])-float(b[v][k]) for k in ('psnr','ssim')}))
    avg=[]
    for name in ARMS:
        for role in DOM:
            subset=[z for z in details if z['part']==role and z['arm']==name]
            assert len(subset)==4
            row=dict(arm=name,part=role)
            for k in list(subset[0])[3:]:row[k]=st.mean(q[k] for q in subset)
            for ref in ('SH3','Shuffle'):
                y=[x['psnr_'+ref] for x in subset];omit=[st.mean(y[:i]+y[i+1:]) for i in range(4)]
                row.update({ref+'_'+k:v for k,v in dict(wins=sum(x>0 for x in y),low=min(omit),high=max(omit),min=min(y)).items()})
            avg.append(row)
    spec=[x for x in avg if x['arm']=='Spectrum' and x['part'] in ('whole','fg')]
    whole,=[z for z in spec if z['part']=='whole']
    accuracy=whole['psnr_SH3']>0 and whole['SH3_wins']>=3 and whole['psnr_Shuffle']>0
    compression=all(q['saving']>=.25 and q['psnr_SH3']>=-.01 and q['SH3_min']>=-.02 for q in spec)
    dst=results(t)/'all';files=[]
    for k,v in [('summary',avg),('scenes',details),('paired',paired)]:
        f=dst/(k+'.csv');rec.table(f,v);files.append(f)
    req=dict(fits=pin,reads=proof,tag=t,**D.signature(__file__))
    rec.seal(dst,req,files,accuracy=accuracy,compression=compression);rec.verify(dst,req)
    print('DEG_RESULT',accuracy,compression,rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='order1');p.add_argument('--lock',required=True);p.add_argument('--report',action='store_true')
    p.add_argument('--scan',type=int,choices=DEV,nargs='+',default=list(DEV))
    a=p.parse_args();assert __debug__
    if a.report:report(a.tag,a.lock)
    else:
        R.setup();V.renderer.check_id();V.cv2.setNumThreads(1)
        for n in a.scan:run(n,a.tag,a.lock);gc.collect();torch.cuda.empty_cache()
