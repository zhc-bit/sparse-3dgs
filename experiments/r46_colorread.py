"""Measure immutable R46A2 on the identical 25 camera bank and check every geometry buffer."""
from . import r46_color as C,r46_score as A
from .r46_color import R,G,rec,sh,k,SIX,PARENTS,SOLVERS,np,torch,cv2,Path,argparse,gc
from .r46_score import V,Zones,io
from .r32_motion import arr
import time,csv
def lookup(arm,n,t,h):
    p=C.book(t);rec.match(p/'verified.json',h)
    req=rec.verify(p)['request'];assert req['tag']==t and req['previous']==G.ROOT
    for f,digest in req['code'].items():rec.match(Path(__file__).parent/f,digest)
    keys=req['scenes'][arm][str(n)];src,med,q,h=G.files(n,arm);before=sh.read(src)
    instances={'Parent':sh.tensors(before)}
    for key in SOLVERS:
        z=keys[key];assert z['base']==q['field']['sha'] and z['geometry']==sh.geo_digest(before)
        a=C.place(n,arm,t,key);rec.match(a/'verified.json',z['receipt']);rec.verify(a)
        new=sh.read(rec.match(a/'color.npz',z['file']),before);assert sh.degree(new)==int(key[-1])
        instances[key]=sh.tensors(new)
    return instances,keys
def dst(n,arm,t):
    assert n in SIX and arm in PARENTS and t.isalnum()
    return rec.checked(rec.base(46)/'results'/'46A-coloreval'/t/arm/f'scan{n}')
@torch.no_grad()
def run(n,arm,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    obj,keys=lookup(arm,n,t,h)
    rt=V.target(SIX);assert V.ready(SIX)==io.read(rt/'eligibility.json')
    bank,proof,_,hh=V.bank34(n,SIX,rt);assert len(bank)==25
    d=dst(n,arm,t);early=rec.base(42)/'results/42E/views'/f'scan{n}'/arm
    q=rec.read(early/'verified.json')
    prev={int(row['view']):row for row in csv.DictReader(open(rec.match(early/'hash.csv',q['files']['hash.csv'])))}
    zones=Zones(n);req=dict(scan=n,arm=arm,tag=t,lock=h,keys=keys,manifest=hh,old=rec.sha(early/'verified.json'),
        sources=zones.hashes,**C.spec(__file__,A.__file__,V.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    files=[d/'request.json'];digests=[];metrics=[]
    for j,(view,ka,e,im,y,sets) in enumerate(bank):
        val=sets['fg'][0]&(y>0);labels=zones.camera(ka,e,y.double(),val)
        common=V.add_domain(sets,labels,val);v=R.P.View('score',ka,e,1200,1600,'readout',-1)
        for key in ('Parent',*SOLVERS):
            st=R.now();o=R.render(obj[key],v);dt=R.now()-st
            h0={u:V.msha(o[u]) for u in ('z','alpha','rgb','id')}
            assert all(h0[u]==prev[view][u] for u in h0 if key=='Parent' or u!='rgb')
            digests.append(dict(scan=n,parent=arm,view=view,key=key,**h0))
            if view in (1,29,47):
                f=d/f'{key}-rgb{view:02d}.png'
                V.png(f,arr((o['rgb'].clamp(0,1)*255).round().byte())[...,::-1]);files.append(f)
            rows=V.measure(n,key,view,dt,o['rgb'],o['z'],o['alpha'],im,y,common)
            for r in rows:r['miss_rate']=r['miss']/r['n']
            if key=='Parent':orig=rows
            assert len(rows)==len(orig)==3
            for a,b in zip(rows,orig):
                assert all(a[x]==b[x] for x in ['camera','part','n','miss','L200','L5','mean_alpha','pixels'])
            metrics+=rows
    assert len(digests)==75 and len(metrics)==225
    results=[]
    for key in obj:
        for part in ('fg','whole','common'):
            g=[x for x in metrics if x['arm']==key and x['part']==part];assert len(g)==25
            r=dict(scan=n,parent=arm,key=key,part=part,**{k:float(np.mean([u[k] for u in g])) for k in ('psnr','ssim','mse','L200','L5','miss_rate')})
            results.append(r)
    for key,rows in [('metrics',metrics),('summary',results),('replay',digests)]:
        f=d/(key+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('COLOR_TEST',n,arm,*[round(r['psnr'],7) for r in results if r['part'] in ('fg','whole')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--lock',required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=SIX,required=True)
    a=p.parse_args();R.setup();cv2.setNumThreads(1)
    for arm in PARENTS:
        for n in a.scan:run(n,arm,a.tag,a.lock);gc.collect();torch.cuda.empty_cache()
