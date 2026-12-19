"""46G independent transfer, no geometry hidden in the colour payload.
Measure direct rendering, dense compiled rendering and ordinary decoding separately.
"""
from . import r46_directpack as D,r46_directcuda as Q
from .r46_directpack import Z,K,H,R,G,rec,sh,SIX,k,torch,np,cv2,Path,argparse,gc,csv,C
from .r46_colorread import V,Zones,io,arr
import time,statistics as st
LOCK='c30d995d49931c02a5e55a186a797d9d6791425cda7b3dcfea0599b9b1606069'
TAG='angle1'
PROC=('Decode','Direct','Dense')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/'results/46G-shading'/t)
def place(n,t):return root(t)/f'scan{n}'
def uniform(geometry,col):
    return dict(geometry,color=col,origin=col.new_empty((len(col),0)),coeff=col.new_empty((len(col),0,3)))
def center(view):return torch.as_tensor(R.P.center(np.array(view.e,dtype=float)),device='cuda',dtype=torch.float32).contiguous()
def load(n):
    p,req=D.check(n,TAG,LOCK)
    base=D.geometry(p,req['geometry']);count=len(base['xyz']);f=p/'angles.bin'
    packed=Q.stream(f,count,req['geometry'])
    assert C.hash_tensor(packed[-1])==req['camera']
    assert C.hash_tensor(Z.directions(base['xyz'],packed[-1]))==req['angles']
    fn=Q.load();direct=Q.runner(fn,base['xyz'],packed)
    with f.open('rb') as data:
        decoded,stats,c=Z.decode(data,base['xyz'],req['geometry'])
    assert torch.equal(c,packed[-1])
    old,pin=K.load(n)
    assert pin==req['source'] and sh.geo_digest(old)==req['geometry']
    folded=sh.fold(old)
    for name in sh.GEOMETRY:assert torch.equal(base[name],old[name])
    worst,avg=Z.certify(folded,decoded)
    ds=Q.dense(folded);dense=Q.runner(fn,base['xyz'],ds)
    row,=D.read(p/'stat.csv')
    assert stats['size']==int(row['size']) and int(row['sh3'])==Q.nbytes(ds)
    limits=dict(count=count,geom=int(row['geo']),buf_geom=int(row['geo_raw']),file=stats['size'],file3=int(row['sh3']),
        gpu=Q.nbytes(packed),gpu3=Q.nbytes(ds),literal=stats['literal'],cert=worst,mean_cert=avg)
    return base,old,dict(base,**decoded),direct,dense,limits
def current(n,t):
    p=H.dst(n,K.NATIVE,K.COLOR)
    r=rec.verify(p)['request'];assert r['arm']==K.NATIVE and r['lock']==K.COLOR_LOCK and r['scan']==n
    q=Q.place()[0];rec.verify(q)
    s=dict(scan=n,tag=t,fields=LOCK,original=rec.sha(p/'verified.json'),program=rec.sha(q/'verified.json'),
        **G.protocol(__file__,D.__file__,Z.__file__,Q.__file__,K.__file__,H.__file__,V.__file__))
    return s,p,r
def compare(n,v,method,orig,out,truth,expected,timing):
    for name in ('id','z','alpha'):assert torch.equal(orig[name],out[name]),(n,v,method,name)
    a=orig['rgb'];b=out['rgb'];d=b.double()-a.double();assert torch.isfinite(d).all()
    pix=lambda x:(x.clamp(0.,1.)*255.).round()
    u=dict(scan=n,view=v,method=method,peak=float(d.abs().max()),rms=float(d.square().mean().sqrt()),
        changed=int((pix(a)!=pix(b)).sum()),samples=d.numel(),rgb=V.msha(b))
    im,y,sets=truth
    scores=[]
    for r in V.measure(n,method,v,timing,b,out['z'],out['alpha'],im,y,sets):
        e=expected[v,r['part']]
        for m in ('pixels','n','L200','L5','miss','mean_alpha'):assert float(e[m])==float(r[m]),(m,n,v)
        scores.append(dict(scan=n,view=v,method=method,part=r['part'],db=r['psnr'],ssim=r['ssim'],
            delta=r['psnr']-float(e['psnr']),ds=r['ssim']-float(e['ssim'])))
    return u,scores
@torch.no_grad()
def run(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    req,old,r=current(n,t);d=place(n,t)
    if (d/'verified.json').exists():rec.verify(d,req);return
    base,ref,decode,live,dense,info=load(n)
    h={int(v['view']):v for v in D.read(old/'replay.csv') if v['key']==K.SH}
    target={(int(v['camera']),v['part']):v for v in D.read(old/'metrics.csv') if v['arm']==K.SH}
    assert len(h)==25 and len(target)==75
    rt=V.target(SIX);assert V.ready(SIX)==io.read(rt/'eligibility.json')
    views,_,_,key=V.bank34(n,SIX,rt);zones=Zones(n);assert r['manifest']==key and r['sources']==zones.hashes
    rec.put(d/'request.json',req);files=[d/'request.json'];pixels=[];metrics=[]
    for v,key,e,im,y,sets in views:
        mask=sets['fg'][0]&(y>0);labels=zones.camera(key,e,y.double(),mask)
        common=V.add_domain(sets,labels,mask)
        view=R.P.View('score',key,e,1200,1600,'readout',-1);c=center(view)
        a=R.render(ref,view)
        for name in a:assert V.msha(a[name])==h[v][name]
        for method in PROC:
            t0=R.now()
            obj=decode if method=='Decode' else uniform(base,(live if method=='Direct' else dense)(c))
            z=R.render(obj,view);dt=R.now()-t0
            u,x=compare(n,v,method,a,z,(im,y,common),target,dt)
            pixels.append(u);metrics+=x
            del obj,z
        del a
    assert len(pixels)==75 and len(metrics)==225
    summary=[]
    for name in PROC:
        w=[x for x in pixels if x['method']==name];a=[x for x in metrics if x['method']==name]
        row=dict(scan=n,method=name,peak=max(x['peak'] for x in w),rms=max(x['rms'] for x in w),
          changed=sum(x['changed'] for x in w),samples=sum(x['samples'] for x in w),
          max_db=max(abs(x['delta']) for x in a),max_ssim=max(abs(x['ds']) for x in a),**info)
        for part in ('whole','fg','common'):
            items=[r for r in a if r['part']==part];assert len(items)==25
            for k in ('delta','db','ssim','ds'):row[part+'_'+k]=st.mean(r[k] for r in items)
        row['pass_pixels']=int(row['peak']<=2.e-5 and row['max_db']<1.e-4)
        row['pass_codes']=int(info['file']<info['count']*48 and info['literal']<=info['count']*.01)
        summary.append(row)
        print('DIRECT_VIEW',n,name,row['peak'],row['max_db'],row['pass_pixels'],flush=True)
    for name,tab in [('pixels',pixels),('metrics',metrics),('summary',summary)]:
        p=d/(name+'.csv');rec.table(p,tab);files.append(p)
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
def report(t):
    pins={};items=[]
    for n in SIX:
        p=place(n,t);r=rec.verify(p);q=r['request']
        assert q['fields']==LOCK and q['scan']==n and q['tag']==t
        pins[str(n)]=rec.sha(p/'verified.json')
        rows=D.read(p/'summary.csv');assert len(rows)==3
        assert [r['method'] for r in rows]==list(PROC)
        assert len(D.read(p/'pixels.csv'))==75 and len(D.read(p/'metrics.csv'))==225
        items+=rows
    for m in PROC:
        a=[x for x in items if x['method']==m]
        print('DIRECT_AVG',m,sum(int(x['pass_pixels'])*int(x['pass_codes']) for x in a),
          max(float(x['peak']) for x in a),max(float(x['max_db']) for x in a),st.mean(float(x['whole_delta']) for x in a),flush=True)
    d=root(t)/'all';req=dict(pins=pins,fields=LOCK,tag=t,**G.protocol(__file__,Q.__file__,D.__file__))
    rec.table(d/'comparison.csv',items)
    rec.seal(d,req,[d/'comparison.csv']);rec.verify(d,req)
    print('SHADING_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','report']);p.add_argument('--tag',default='live1')
    p.add_argument('--scan',nargs='+',type=int,default=list(SIX),choices=SIX)
    a=p.parse_args();assert __debug__
    if a.action=='report':report(a.tag)
    else:
        R.setup();R.renderer.check_id();cv2.setNumThreads(1)
        with G.scope(K.NATIVE,'move1'):
            for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
