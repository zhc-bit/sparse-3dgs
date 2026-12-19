"""Independent 43G2 decoder path and audit of every source and held camera."""
from . import r46_dualpack as A,r46_degreeread as T
from .r46_dualpack import D,Z,K,C,R,sh,rec,np,torch,gc,DEV,Path,csv,argparse
import statistics as st
REF='a5ba1d051a81ba8fe51243bc9d17948f364f6743d2de5e2a2cab313e22411ef9'
V=T.V
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/'results/43G-diff-eval'/t)
def book(t,h):
    p=A.root(t)/'sealed';rec.match(p/'verified.json',h)
    r=rec.verify(p)['request'];assert r['tag']==t and r['training']==A.TRAIN
    for name,k in r['code'].items():rec.match(Path(__file__).parent/name,k)
    return r['pins']
def deploy(n,t,pin):
    d=A.root(t)/f'scan{n}';rec.match(d/'verified.json',pin)
    q=rec.verify(d)['request'];assert q['scan']==n and q['tag']==t
    f=q['proof']
    folder,meta=rec.parent(n,K.NATIVE);assert meta['field']['sha']==f['old']
    geometry=sh.read(rec.match(folder/'field.npz',f['old']))
    u={k:geometry[k] for k in sh.GEOMETRY};geo=sh.tensors(u)
    g=sh.geo_digest(u);assert g==f['geometry']
    bank={};stats={}
    for key in A.MODES:
        with (d/(key+'.bin')).open('rb') as data:
            a,s,v=Z.decode(data,geo['xyz'],g,key=='Rotated')
        assert C.hash_tensor(v)==f['centres']
        assert C.hash_tensor(Z.directions(geo['xyz'],v))==f['angles']
        stats[key]=s;bank[key]=dict(geo,**a)
    return bank,stats,f,geo
def reference(n,f,geo):
    p=D.root('order1')/f'scan{n}';rec.match(p/'verified.json',f['scene'])
    f0=rec.match(p/'SH3/angular.bin',f['original']);photo,_=D.read(f0,len(geo['xyz']),'SH3')
    a=T.results('order1')/'all';rec.match(a/'verified.json',REF);r=rec.verify(a)
    assert r['request']['fits']==A.TRAIN
    d=T.results('order1')/f'scan{n}'
    rec.match(d/'verified.json',r['request']['reads'][str(n)])
    v=rec.verify(d)
    rgb={int(r['view']):r for r in T.table(d/'hash.csv') if r['arm']=='SH3'}
    scores={(int(r['camera']),r['part']):r for r in T.table(d/'metrics.csv') if r['arm']=='SH3'}
    assert len(rgb)==25 and len(scores)==75
    return dict(geo,**photo),rgb,scores,v['request']['manifest']
def compare(n,key,slot,cam,ref,res):
    for k in ('id','z','alpha'):assert torch.equal(ref[k],res[k]),(n,cam,key,k)
    dr=res['rgb'].double()-ref['rgb'].double()
    assert torch.isfinite(dr).all()
    order=lambda x:(x['rgb'].clamp(0,1)*255.).round()
    return dict(scan=n,method=key,slot=slot,camera=cam,peak=float(dr.abs().max()),rms=float(dr.square().mean().sqrt()),
        mean=float(dr.abs().mean()),rounding=int((order(ref)!=order(res)).sum()),samples=dr.numel())
@torch.no_grad()
def run(n,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    pin=book(t,h)[str(n)];dst=root(t)/f'scan{n}'
    req=dict(scan=n,tag=t,lock=h,field=pin,reference=REF,**D.signature(__file__,Z.__file__,T.__file__,V.__file__,A.__file__))
    if (dst/'verified.json').exists():rec.verify(dst,req);return
    # Finish decoding before opening the dense SH3 target, then never patch a prediction.
    bank,stats,proof,geo=deploy(n,t,pin)
    ref,rgb,expected,cams=reference(n,proof,geo)
    errors=[];frames=[];results=[]
    for name,obj in bank.items():
        err,avg=Z.certify(ref,obj)
        s=stats[name]
        errors.append(dict(scan=n,method=name,max_bound=err,mean_bound=avg,fixed=proof['bytes'],
                           saving=1.-s['size']/proof['bytes'],fallback=s['literal']/1016064.,**s))
    rec.put(dst/'request.json',req)
    k,e,im,_=C.eq.gettrip(n,K.NATIVE)
    for i,cam in enumerate(rec.INPUTS):
        view=R.P.View('sensor',k[i],e[i],1200,1600,'source',cam)
        before=R.render(ref,view)
        for key,m in bank.items():frames.append(compare(n,key,'source',cam,before,R.render(m,view)))
    rt=V.target(DEV);assert V.ready(DEV)==rec.read(rt/'eligibility.json')
    views,_,_,hh=V.bank34(n,DEV,rt);assert hh==cams and len(views)==25
    zone=V.geo.Zones(n)
    for j,(v,k,e,im,y,sets) in enumerate(views):
        valid=sets['fg'][0]&(y>0);labels=zone.camera(k,e,y.double(),valid)
        masks=V.v42.add_domain(sets,labels,valid);before=V.predict(ref,k,e)
        for name in before:assert V.msha(before[name])==rgb[v][name]
        for name,a in bank.items():
            c=R.now();o=V.predict(a,k,e);dt=R.now()-c
            frames.append(compare(n,name,'test',v,before,o))
            out=V.measure(n,name,v,dt,o['rgb'],o['z'],o['alpha'],im,y,masks)
            for row in out:
                orig=expected[v,row['part']]
                assert all(float(orig[p])==row[p] for p in ('L200','miss','L5','n','pixels'))
                results.append(dict(scan=n,method=name,view=v,part=row['part'],psnr=row['psnr'],ssim=row['ssim'],
                   delta=row['psnr']-float(orig['psnr']),delta_s=row['ssim']-float(orig['ssim'])))
            del o
        if j%10==9:print('DIFF_FRAME',n,j+1,round(R.now()-start,1),flush=True)
    assert len(frames)==56 and len(results)==150
    files=[dst/'request.json']
    for key,rows in [('bounds',errors),('pixels',frames),('quality',results)]:
        f=dst/(key+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(dst,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(dst,req)
    print('DIFF_SCENE',n,errors[0]['size'],max(z['peak'] for z in frames),max(abs(z['delta']) for z in results),flush=True)
def report(t,h):
    pins=book(t,h);rows=[];pivots={}
    for n in DEV:
        d=root(t)/f'scan{n}';q=rec.verify(d)
        assert q['request']['lock']==h and q['request']['field']==pins[str(n)]
        pivots[str(n)]=rec.sha(d/'verified.json')
        for name in A.MODES:
            sel=lambda k:[r for r in T.table(d/(k+'.csv')) if r['method']==name]
            b,=sel('bounds');a=sel('pixels');v=sel('quality')
            assert len(a)==28 and len(v)==75
            b.update(peak=max(float(z['peak']) for z in a),max_rms=max(float(z['rms']) for z in a),
                 rounding=sum(int(z['rounding']) for z in a),samples=sum(int(z['samples']) for z in a),
                 max_db=max(abs(float(z['delta'])) for z in v),max_ssim=max(abs(float(z['delta_s'])) for z in v))
            for role in T.DOM:
                s=[x for x in v if x['part']==role];assert len(s)==25
                for k in ('psnr','ssim','delta','delta_s'):b[role+'_'+k]=st.mean(float(x[k]) for x in s)
            b['passed']=int(b['peak']<=2.e-5 and b['max_db']<1.e-4 and float(b['fallback'])<=.01 and int(b['size'])<1016064*48)
            rows.append(b)
    dst=root(t)/'all';req=dict(lock=h,source=pivots,**D.signature(__file__,Z.__file__))
    rec.table(dst/'comparison.csv',rows);rec.seal(dst,req,[dst/'comparison.csv']);rec.verify(dst,req)
    print('DIFF_REPORT',sum(r['passed'] for r in rows if r['method']=='Aligned'),rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='kernel1');p.add_argument('--lock',required=True)
    p.add_argument('--report',action='store_true');p.add_argument('--scan',type=int,nargs='+',choices=DEV,default=list(DEV))
    a=p.parse_args();assert __debug__
    if a.report:report(a.tag,a.lock)
    else:
        R.setup();V.renderer.check_id();V.cv2.setNumThreads(1)
        for n in a.scan:run(n,a.tag,a.lock);gc.collect();torch.cuda.empty_cache()
