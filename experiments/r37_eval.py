"""R37C. Frozen budget intervention readout, with the unchanged R36 zone attribution."""
from .r36_reveal import *
from .r37_commit import restore37, live37, finish37, freeze37, saved37, out37
from . import r36_reveal as evaluator
@torch.no_grad()
def evaluate37(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    w,M,ctx,q=restore37(n,ns,src);arms=q['arms']
    assert arms[0]=='Parent'
    if saved37(n,tag,lock,arms):return
    dest=out37(n,tag);files={}
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    data={k:io.sha(root/(k+'.json')) for k in ('eligibility','image','depth')}
    items,proof,_,hh=bank34(n,ns,root)
    es=camera(n,SOURCES)[1]
    code={f.__name__:io.sha(Path(f.__file__)) for f in (r34_fov,r34_zone,r34_gap,evaluator)}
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
            current=live37(ctx,e)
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
        if j%5==4:print('VIEW37',n,j+1,round(time.monotonic()-tic,1),flush=True)
    for f0,t in [('views',sums),('zones',audit),('view_hashes',renders)]:table(dest/(f0+'.csv'),t)
    for arm in arms:
        a=[v for v in sums if v['arm']==arm and v['part']=='fg']
        b=[v for v in audit if v['arm']==arm and v['zone']=='blocked']
        assert len(a)==25
        print('EVAL37',n,arm,*[round(float(np.mean([v[k] for v in a])),7) for k in ('L5','L200','psnr','ssim')],
             *[int(sum(v[k] for v in b)) for k in ('net','gain','loss','fill','fill5')],flush=True)
    finish37(n,tag,dest,files,__file__,tic,arms=arms,lock=lock,src=src,accepted=q['accepted'],data=data,
        proof=proof,truth=hashes,ref=code,manifest=hh,checks=sanity,repeat=len(references),type='readout')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze37([a.src],ns)
    for n in a.scan:evaluate37(n,ns,a.src,a.out,lock)
