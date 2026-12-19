"""43G2 fit-side reconstruction of full SH3 fields using only fixed source poses and model.
Does not read evaluation cameras or an appearance score.
"""
from . import r46_degree as D,r46_dualcodec as Z
from .r46_degree import rec,K,C,sh,R,Path,torch,np,gc,argparse,time,DEV
import csv
TRAIN='169cd490ac9b93eb3fa85496029dd4a3a3b8a1827644c0e995a01239d0589646'
MODES=('Aligned','Rotated')
def root(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(46)/'results/43G-diff'/tag)
def inputs(n):
    assert n in DEV
    p=D.root('order1');s=p/'sealed'
    rec.match(s/'verified.json',TRAIN);book=rec.verify(s)['request']
    for k,h in book['code'].items():rec.match(Path(__file__).parent/k,h)
    assert book['tag']=='order1'
    d=p/f'scan{n}';rec.match(d/'verified.json',book['pins'][str(n)])
    a=rec.verify(d);q=a['request'];b=rec.verify(d/'SH3')
    assert q['config']==K.profile() and b['request']['arm']=='SH3' and q['signals']==b['request']['signals']
    assert q['step']==b['summary']['step']==24 and q['n']==n
    folder,meta=rec.parent(n,K.NATIVE)
    assert rec.sha(folder/'complete.json')==q['parent']
    base=sh.read(rec.match(folder/'field.npz',q['geometry']));h=sh.geo_digest(base)
    assert h==q['signals']['geometry']
    geom=sh.tensors({k:base[k] for k in sh.GEOMETRY})
    app,_=D.read(d/'SH3/angular.bin',len(geom['xyz']),'SH3')
    p,c,im,_=C.eq.gettrip(n,K.NATIVE)
    cameras=[C.calibration(x,y,*z.shape[:2]) for x,y,z in zip(C.arr(C.T(p)),c,im)]
    centers=torch.stack([v.raster_settings.campos for v in cameras])
    assert C.hash_tensor(Z.directions(geom['xyz'],centers))==q['signals']['centers']
    proof=dict(scene=book['pins'][str(n)],training=TRAIN,geometry=h,old=q['geometry'],
          original=b['files']['angular.bin'],angles=q['signals']['centers'],bytes=b['summary']['bytes'],
          centres=C.hash_tensor(centers))
    return geom,app,centers,proof
@torch.no_grad()
def pack(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    geom,photo,c,p=inputs(n)
    d=root(t)/f'scan{n}'
    req=dict(scan=n,tag=t,proof=p,commands=list(MODES),eps=Z.EPS,**D.signature(__file__,Z.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    files=[d/'request.json'];rec.put(files[0],req);rows=[]
    for name in MODES:
        f=d/(name+'.bin');rot=name=='Rotated';t0=R.now()
        with rec.produce(f) as buf:
            stat=Z.encode(buf,geom['xyz'],c,photo['color'],photo['coeff'],p['geometry'],rot)
        elapsed=R.now()-t0;t0=R.now()
        with f.open('rb') as buf:a,v,centers=Z.decode(buf,geom['xyz'],p['geometry'],rot)
        read=R.now()-t0
        assert torch.equal(centers,c)
        assert all(stat[k]==v[k] for k in v) and f.stat().st_size==v['size']
        err,avg=Z.certify(photo,a)
        assert abs(stat['worst']-err)<2.e-7
        row=dict(scan=n,method=name,fit=elapsed,read=read,worst_reloaded=err,mean_reloaded=avg,**stat)
        print('DIFF_FIELD',n,name,v['size'],v['literal'],err,flush=True)
        rows.append(row);files.append(f)
        del a;gc.collect();torch.cuda.empty_cache()
    f=d/'counts.csv';rec.table(f,rows);files.append(f)
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
def seal(t):
    pins={};rows=[]
    for n in DEV:
        d=root(t)/f'scan{n}';r=rec.verify(d);q=r['request']
        assert q['proof']['training']==TRAIN and q['commands']==list(MODES) and q['scan']==n
        assert q['commit']==D.signature()['commit']
        with (d/'counts.csv').open() as f:table=list(csv.DictReader(f))
        for j,name in enumerate(MODES):
            a=table[j]
            assert a['method']==name and float(a['worst_reloaded'])<=Z.EPS
            assert sum(int(a[k]) for k in ['flat','rank1','rank2','literal'])==1016064
            assert int(a['size'])==(d/(name+'.bin')).stat().st_size
        pins[str(n)]=rec.sha(d/'verified.json');rows+=table
    d=root(t)/'sealed';req=dict(pins=pins,training=TRAIN,tag=t,**D.signature(__file__,Z.__file__))
    rec.table(d/'counts.csv',rows);rec.seal(d,req,[d/'counts.csv'])
    rec.verify(d,req);print('DIFF_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','encode','seal'])
    p.add_argument('--scan',type=int,choices=DEV,nargs='+',default=list(DEV));p.add_argument('--tag',default='kernel1')
    a=p.parse_args();assert __debug__
    if a.action=='check':Z.test()
    elif a.action=='seal':seal(a.tag)
    else:
        R.setup()
        for n in a.scan:pack(n,a.tag);gc.collect();torch.cuda.empty_cache()
