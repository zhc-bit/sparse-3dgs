"""36D. Held images and depth are read only after every reconstruction in a split is sealed.
Per-view accounting for actual transitions, stratified by the three real source cameras.
"""
from .r36_state import *
from .r34_fov import measure,bank34,span,msha,target,SIDE,ready,raster_self_check,test_ssim
from .r34_gap import geometry
from .r34_zone import ZONE
from .r33_scale import lattice
from . import r34_fov, r34_zone, r34_gap
import csv,math
from .r36_parallax import alpha36,basis36
from . import r36_parallax as policy36
def zones36(n,label,v,aux,z,c,alpha,im,ref,metric):
    y=aux['z'];valid=y>0
    hit=z>.01
    delta=torch.where(hit,z.double()*1000.-y,torch.inf)
    correct=(delta.abs()<=5.)&valid
    loss=lambda val:torch.where(valid,delta.abs().clamp_max(val),0.)
    err=(c.clamp(0.,1.)-im).square().mean(1).double()
    a=loss(5.);b=loss(200.)
    den=metric['n'];assert den==int(valid.sum())
    assert abs(float(a.sum())/den-metric['L5'])<1.e-7
    assert abs(float(b.sum())/den-metric['L200'])<1.e-7
    assert int(correct.sum())==metric['within5'] and int((~hit&valid).sum())==metric['miss']
    if label=='Parent':ref.update(z=z,err=err,a=a,b=b,correct=correct,hit=hit,alpha=alpha,delta=delta)
    g=ref['correct'];h=ref['hit'];w=ref['z'];o=ref['err']
    X=float(err.mean());Y=float(o.mean())
    # Stable secant for dB contribution (the two renders are often identical almost everywhere).
    d=-10./math.log(10.)*(1./X if X==Y else math.log1p((X-Y)/Y)/(X-Y))/len(y)
    add=valid&~h&hit;missing=valid&~hit
    moved=valid&((z-w).abs()>.00001)
    cols=dict(n=valid,pixels=torch.ones_like(valid),initial=g,final=correct,gain=correct&~g,
        loss=g&~correct,fill=add,fill5=add&correct,harm_miss=g&~hit,from_late=correct&(ref['delta']>5)&h,
        from_early=correct&(ref['delta']< -5)&h,to_early=g&(delta< -5),to_late=g&(delta>5)&hit,
        missing=missing,parent_miss=~h&valid,change=moved,filled_bad=add&~correct,
        old5=ref['a'],old200=ref['b'],sum5=a,sum200=b,dl5=(a-ref['a'])/den,dl200=(b-ref['b'])/den,
        rgb=err,rgbo=o,dpsnr=(err-o)*d,alpha=alpha.double()-ref['alpha'].double())
    ix=aux['index']
    # Two regions per zone. Independent raw sums keep integer counters exact.
    m=2*len(ZONE)
    val=torch.stack([torch.bincount(ix,weights=u.double(),minlength=m) for u in cols.values()],1).cpu().numpy()
    results=[]
    for j,row in enumerate(val):
        if row[1]==0:continue
        t=dict(scan=n,arm=label,camera=v,subset='side' if v in SIDE else 'other',
               zone=ZONE[j//2],area='core' if j%2 else 'outer',**dict(zip(cols,row.tolist())))
        assert t['final']-t['initial']==t['gain']-t['loss']
        assert t['gain']==t['fill5']+t['from_late']+t['from_early']
        assert t['loss']==t['harm_miss']+t['to_early']+t['to_late']
        t['net']=t['gain']-t['loss'];results.append(t)
    assert abs(sum(q['dpsnr'] for q in results)+10.*math.log10(X/Y))<1.e-6
    return results

def frozen36(n,ns,src):
    d,q,h=receipt36(n,src)
    assert q['trunk']==trunk36(ns) and q['type']=='extension' and q['basis']=='Risk4'
    assert q['lock']==freeze36(list(q['lock']),ns)
    bank=readbank36(d,q['files']['bank.npz'],q['mode'])
    assert identity36(bank)==q['id_hash']
    w,M,_=base36(n,ns)
    return q,w,M,bank

@torch.no_grad()
def evaluate36(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    q=receipt36(n,src)[1];assert q['code']==io.sha(Path(policy36.__file__)) and not q['violations']
    assert q['lock']==freeze36([q['src']],ns)
    base,w,M,bank=frozen36(n,ns,q['src']);arms=q['arms']
    ctx=basis36(w,bank)
    with np.load(sealed36(n,src,'occluders.npz'),allow_pickle=False) as f:
        for key in ('N','T'):assert np.array_equal(cpu35(ctx[key][1]),f[key])
    assert arms[0]=='Parent'
    if saved36(n,tag,lock,arms):return
    dest=out36(n,tag);files={}
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    data={k:io.sha(root/(k+'.json')) for k in ('eligibility','image','depth')}
    items,proof,_,hh=bank34(n,ns,root)
    es=camera(n,SOURCES)[1]
    code={f.__name__:io.sha(Path(f.__file__)) for f in (r34_fov,r34_zone,r34_gap)}
    references={}
    if ns==DEV:
        with past.sealed(n,'34X','view_hashes.csv').open() as f:
            references={int(x['view']):x for x in csv.DictReader(f) if x['arm']=='Risk4'}
        assert len(references)==25
    sums=[];audit=[];renders=[];hashes={}
    for j,(v,k,e,im,y,sets) in enumerate(items):
        name='cam'+str(v)+'.json';path=dest/name
        mark=dict(scan=n,camera=v,code=io.sha(Path(__file__)),src=lock[src][str(n)],lock=lock,
            support=code,data=data,obs=proof[str(v)])
        if path.exists():
            part=io.read(path);assert mark==part['identity']
            if not hashes:hashes.update(part['ref'])
            assert hashes==part['ref']
        else:
            cam=calibration(lattice(k,1),e,1200,1600);G=query(cam,M);pose=span(es,e)
            aux=geometry(w,n,(v,k,e,im,y,dict(sets)),hashes);mask=sets['fg'][0]
            ref={};rows=[];zones=[];hs=[]
            current,parallax=alpha36(ctx,bank,e,n)
            for label in arms:
                L=layer36(current,label)
                g=compose36(G,L)
                torch.cuda.synchronize();t=time.monotonic()
                output=render(cam,*g);z=depth32(output);rgb=output['rgb'];alpha=output['alpha']
                torch.cuda.synchronize();dt=time.monotonic()-t
                entry=dict(scan=n,arm=label,view=v,median=msha(z),alpha=msha(alpha),rgb=msha(rgb))
                if label=='Parent' and references:
                    assert all(entry[key]==references[v][key] for key in ('median','alpha','rgb')),(n,v)
                hs.append(entry)
                for row in measure(n,label,v,dt,rgb,z,alpha,im,y,sets):
                    row.update(subset='side' if v in SIDE else 'other',**pose,
                               miss_rate=row['miss']/row['n'],good_rate=row['within5']/row['n'],
                               mass=0. if L is None else float(current['weight'][label].double().sum()),passed=int(q['accepted'][label]),strict=int(label in q['strict']))
                    rows.append(row)
                    if row['part']=='fg':
                        zones+=zones36(n,label,v,aux,z[mask],rgb[mask],alpha[mask],im[mask],ref,row)
            part=dict(identity=mark,rows=rows,zones=zones,hashes=hs,ref=hashes)
            io.put(path,part)
        files[name]=io.sha(path)
        assert len(part['rows'])==len(arms)*2 and len(part['hashes'])==len(arms)
        sums+=part['rows'];audit+=part['zones'];renders+=part['hashes']
        if j%5==4:print('VIEW36',n,j+1,round(time.monotonic()-tic,1),flush=True)
    for f0,t in [('views',sums),('zones',audit),('view_hashes',renders)]:table(dest/(f0+'.csv'),t)
    for arm in arms:
        a=[v for v in sums if v['arm']==arm and v['part']=='fg']
        b=[v for v in audit if v['arm']==arm and v['zone']=='blocked']
        assert len(a)==25
        print('EVAL36',n,arm,*[round(float(np.mean([v[k] for v in a])),7) for k in ('L5','L200','psnr','ssim')],
             *[int(sum(v[k] for v in b)) for k in ('net','gain','loss','fill','fill5')],flush=True)
    finish36(n,tag,dest,files,__file__,tic,arms=arms,lock=lock,src=src,accepted=q['accepted'],data=data,
        proof=proof,truth=hashes,ref=code,manifest=hh,checks=sanity,repeat=len(references),type='readout')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze36([a.src],ns)
    for n in a.scan:evaluate36(n,ns,a.src,a.out,lock)
