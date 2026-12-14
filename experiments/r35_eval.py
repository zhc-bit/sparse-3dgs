"""35B. Frozen 25-camera audit plus the controlled 672x504 grid used for all models.
Reads withheld evidence only after all reconstruction states are independently sealed.
"""
from .r35_state import *
from .r34_fov import scaled,measure,bank34,span,camera,msha,target,SIDE,ready,raster_self_check,test_ssim
from .r34_read import grid,r7_mesh
from . import r34_fov as original
import csv

def grid35(n,dst,src,lock,labels,models):
    if saved35(n,dst,lock,labels):return
    d=out35(n,dst);files={};tic=time.monotonic();rows=[];bank={}
    ref=past.source(n,'34E')[0]
    w=past.get(n,ref,'full_std');h,b=w['z'].shape[-2:]
    assert (h,b)==(504,672) and receipt35(n,src)[1]['pixels']==past.receipt(n,ref)[1]['pixels']
    for label in labels:
        x=models[label];pack=[]
        for i,(K,E) in enumerate(zip(w['K'],w['E'])):
            z,c,_,a,dt=scaled(K,E,h,b,x,1);pack.append(arr(z))
            refim=T(w['rgb'][i])/255.;err=(c.clamp(0,1)-refim).square().mean()
            rows.append(dict(scan=n,arm=label,source=SOURCES[i],grid='resolved',hit=int((z>0).sum()),n=z.numel(),
                ms=1000.*dt,mse=float(err),psnr=float(-10*torch.log10(err)),mean_alpha=float(a.mean())))
        zz=np.stack(pack)
        assert zz.shape==w['z'].shape and np.min(zz)>=0 and np.isfinite(zz).all()
        archive(d,files,label,z=zz)
        bank[label]=r7_mesh.write_mesh(d/(label+'.ply'),grid(w,zz));files[label+'.ply']=bank[label]['sha']
        table(d/'source.csv',rows)
        print('GRID',n,label,bank[label]['faces'],round(time.monotonic()-tic,2),flush=True)
    finish35(n,dst,d,files,__file__,tic,lock=lock,pairs={k:[src,k] for k in labels},arms=labels,
      bank=bank,grid='resolved',reference=past.receipt(n,ref)[2])

@torch.no_grad()
def audit35(n,src,dst,gdst,lock,ns):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    record=receipt35(n,src)[1];labels=record['arms']
    assert record['type']=='packed' and not record['violations']
    root=target(ns)
    assert ready(ns)==io.read(root/'eligibility.json')
    data={k:io.sha(root/(k+'.json')) for k in ('eligibility','image','depth')}
    models={k:restore35(n,src,k) for k in labels}
    grid35(n,gdst,src,lock,labels,models)
    if saved35(n,dst,lock,labels):
        assert data==receipt35(n,dst)[1]['data']
        return
    d=out35(n,dst);files={};rows=[];renders=[];delta=[]
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    bank,proof,orig,hh=bank34(n,ns,root)
    es=camera(n,SOURCES)[1];poses={v:span(es,e) for v,k,e,*_ in bank}
    if record.get('geometry') in ['Band','Mid']:
        key='Parent' if record['geometry']=='Band' else 'All'
        parent=restore35(n,'34WF','Risk4')
        assert digest(models[key]['parent']['base'][:3])==digest(parent['parent']['base'][:3])
        refs={(int(r['camera']),r['part']):r for r in csv.DictReader(past.sealed(n,'34X','views.csv').open()) if r['arm']=='Risk4'}
        assert len(refs)==50
        for v,k,e,im,y,sets in bank:
            z,c,_,a,_=scaled(k,e,1200,1600,models[key],1)
            u,r,_,alpha,_=scaled(k,e,1200,1600,parent,1)
            changed=(z>0)!=(u>0)
            delta.append(dict(scan=n,arm=key,view=v,hit_change=int(changed.sum()),
               dz=float((z-u).abs().mean()),dzmax=float((z-u).abs().max()),
               drgb=float((c-r).abs().mean()),da=float((a-alpha).abs().mean())))
        table(d/'repeat.csv',delta)
    else:key=''
    for label,x in models.items():
        ident=dict(data=data,locks=lock,code=io.sha(Path(__file__)),proof=proof,arm=label)
        f=d/(label+'-stage.json')
        if f.exists():
            q=io.read(f);assert q['ident']==ident
        else:
            stats0=[];hs=[]
            for v,k,e,im,y,sets in bank:
                z,rgb,area,alpha,dt=scaled(k,e,1200,1600,x,1)
                assert torch.equal(rgb,area)
                hs.append(dict(scan=n,arm=label,view=v,median=msha(z),alpha=msha(alpha),rgb=msha(rgb)))
                for row in measure(n,label,v,dt,rgb,z,alpha,im,y,sets):
                    row.update(subset='side' if v in SIDE else 'other',**poses[v],
                               miss_rate=row['miss']/row['n'],good_rate=row['within5']/row['n'])
                    stats0.append(row)
            q=dict(ident=ident,rows=stats0,hashes=hs);io.put(f,q)
        assert len(q['rows'])==50 and len(q['hashes'])==25
        if label==key:
            repeat=[]
            for z in q['rows']:
                r=refs[z['camera'],z['part']]
                repeat.append(dict(scan=n,arm=key,view=z['camera'],part=z['part'],
                    **{m:z[m]-float(r[m]) for m in ('L5','L200','psnr','ssim','miss','within5')}))
            table(d/'repeat_metrics.csv',repeat)
        rows+=q['rows'];renders+=q['hashes'];files[f.name]=io.sha(f)
        table(d/'views.csv',rows);table(d/'view_hashes.csv',renders)
        rr=[r for r in q['rows'] if r['part']=='fg']
        print('READ35',n,label,*[round(float(np.mean([x[k] for x in rr])),6) for k in
            ('L5','L200','psnr','ssim','miss_rate','good_rate')],round(time.monotonic()-tic,1),flush=True)
    finish35(n,dst,d,files,__file__,tic,lock=lock,arms=labels,data=data,proof=proof,sanity=sanity,
         src=src,prior=io.sha(Path(original.__file__)),manifest=hh)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',choices=DEV,type=int,required=True)
    p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--grid',required=True)
    a=p.parse_args();ns=DEV;lock=freeze35([a.source],ns)
    for n in a.scan:audit35(n,a.source,a.out,a.grid,lock,ns)
