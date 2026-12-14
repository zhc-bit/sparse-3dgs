"""R41B. Score a sealed Gaussian field only. Equal cameras, masks and depth conventions as R34."""
from .r34_fov import (target,ready,bank34,span,SIDE,raster_self_check,test_ssim,msha,
    measure,scaled,source,receipt as prior41)
from .r34_atlas import pts,unpack
from .r41_state import *
from .r32_sources import camera
import csv
def package41(n,src,key):
    q=receipt41(n,src)[1]
    rec=q['states'][key]
    assert rec['sha']==q['files'][key+'.npz']
    if q['type']=='delta':
        parent=q['base'];geom=q['geometry_key']
        assert receipt41(n,parent)[2]==q['lock'][parent][str(n)]
        names=['xyz','quat','scale','reference']
        with np.load(sealed41(n,parent,geom+'.npz'),allow_pickle=False) as x:
            a={k:x[k] for k in names}
        added=get41(n,src,key)
        assert set(added)=={'axis','color','origin','coeff'}
        a.update(added)
    else:
        assert q['type']=='packed'
        a=pts.read(sealed41(n,src,key+'.npz'))
    assert pts.inspect_arrays(a)==rec['count']
    return a
def model41(n,src,key):
    return unpack(pts.cuda(package41(n,src,key)))
def grid41(w,M,n,key):
    h,b=(504,672);raw=[];rows=[]
    for i,(K,E) in enumerate(zip(w['K'],w['E'])):
        z,c,area,alpha,dt=scaled(K,E,h,b,M,1)
        assert torch.equal(c,area)
        raw.append(arr(z))
        err=(c.clamp(0,1)-T(w['rgb'][i])/255.).square().mean()
        rows.append(dict(scan=n,arm=key,source=SOURCES[i],hit=int((z>0).sum()),n=z.numel(),ms=1000.*dt,
                    mse=float(err),psnr=float(-10*torch.log10(err)),mean_alpha=float(alpha.mean())))
    zz=np.stack(raw)
    assert zz.shape==(3,h,b) and np.min(zz)>=0 and np.isfinite(zz).all()
    return zz,rows
@torch.no_grad()
def evaluate41(n,ns,src,tag,lock,arms):
    if saved41(n,tag,lock,arms):return
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    ref=source(n,'34E')[0]
    # Only evaluation uses archived effective cameras. Do not load past depth or fields into prediction.
    from .r34_photo import sealed
    with np.load(sealed(n,ref,'full_std.npz'),allow_pickle=False) as f:
        w={k:f[k] for k in ('K','E','rgb')}
    d=out41(n,tag);files={};rows=[];hashes=[];replays=[]
    data={k:io.sha(root/(k+'.json')) for k in ('eligibility','image','depth')}
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    bank,proof,old,hh=bank34(n,ns,root)
    prior=prior41(n,'34X' if ns==DEV else '34XT')[1]
    assert prior['proof']==proof and prior['data']==data
    es=camera(n,SOURCES)[1];poses={v:span(es,e) for v,k,e,*_ in bank}
    for key in arms:
        ident=dict(lock=lock,data=data,proof=proof,key=key,script=io.sha(Path(__file__)),grid=prior41(n,ref)[2])
        path=d/(key+'-stage.json')
        if path.exists():
            q=io.read(path);assert q['ident']==ident
            files[key+'.npz']=q['grid'];io.verified(d/(key+'.npz'),q['grid'])
        else:
            M=model41(n,src,key);zz,fit=grid41(w,M,n,key)
            archive(d,files,key,z=zz,K=w['K'],E=w['E'])
            vrows=[];hs=[]
            for v,k,e,im,y,sets in bank:
                z,rgb,area,alpha,dt=scaled(k,e,1200,1600,M,1);assert torch.equal(rgb,area)
                hs.append(dict(scan=n,arm=key,view=v,median=msha(z),alpha=msha(alpha),rgb=msha(rgb)))
                for r in measure(n,key,v,dt,rgb,z,alpha,im,y,sets):
                    r.update(subset='side' if v in SIDE else 'other',**poses[v],
                        miss_rate=r['miss']/r['n'],good_rate=r['within5']/r['n'])
                    vrows.append(r)
            q=dict(ident=ident,rows=vrows,hashes=hs,source=fit,grid=files[key+'.npz'])
            io.put(path,q);del M
        files[path.name]=io.sha(path)
        assert len(q['rows'])==50 and len(q['hashes'])==25 and len(q['source'])==3
        hashes+=q['hashes'];rows+=q['rows'];replays+=q['source']
        for k,a in [('views',rows),('view_hashes',hashes),('source',replays)]:table(d/(k+'.csv'),a)
        fg=[x for x in q['rows'] if x['part']=='fg']
        print('VIEWS41',n,key,*[round(float(np.mean([x[j] for x in fg])),7) for j in
            ('L5','L200','psnr','ssim','miss_rate')],round(time.monotonic()-t,2),flush=True)
    finish41(n,tag,d,files,__file__,t,src=src,arms=arms,lock=lock,type='readout',
        data=data,proof=proof,manifest=hh,sanity=sanity,grid=prior41(n,ref)[2])
if __name__=='__main__':
    a,ns=args41(['src']);lock=freeze41([a.src],ns);arms=receipt41(ns[0],a.src)[1]['arms']
    for n in a.scan:evaluate41(n,ns,a.src,a.out,lock,arms)
