"""38C. Equal-view metrics, measured angular changes and separated error contributions.
Raw labels are used ONLY for scoring immutable variants; predictions take cam and state.
"""
from .r38_support import *
from . import r38_support as rules
from .r36_reveal import measure,bank34,span,msha,target,SIDE,ready,raster_self_check,test_ssim,geometry,ZONE
from .r33_scale import lattice
import csv,math
def refs38(n,ns):
    name='37HCr' if ns==DEV else '37HCTr'
    with sealed37(n,name,'view_hashes.csv').open() as f:
        a={('Base' if x['arm']=='Parent' else 'Pivot',int(x['view'])):x for x in csv.DictReader(f) if x['arm'] in ('Parent','Pivot')}
    assert len(a)==50
    return a
def region38(z,aux,alpha):
    y=aux['z'];delta=(z.double()*1000.-y).abs()
    idx=torch.where(y<=0,4,torch.where(z<=.01,3,torch.where(delta<=1.,0,torch.where(delta<=5.,1,2))))
    return (aux['index']//2).long()*5+idx.long()
def decomp38(n,label,v,idx,err,base,metric):
    t=5*len(ZONE)
    assert abs(float(err.mean())-metric['mse'])<2.e-8
    a=float(base.mean());b=float(err.mean())
    m=(-10./math.log(10.))*(1./a if a==b else math.log1p((b-a)/a)/(b-a))/len(err)
    terms=[torch.ones_like(err),base,err,(err-base)*m]
    agg=torch.stack([torch.bincount(idx,weights=x,minlength=t) for x in terms],1).cpu().numpy()
    assert abs(agg[:,3].sum()+10.*math.log10(b/a))<1.e-6
    return [dict(scan=n,arm=label,camera=v,subset='side' if v in SIDE else 'other',
       zone=ZONE[i//5],bin=['one','five','wrong','miss','unmeasured'][i%5],
       count=int(r[0]),parent=r[1],sse=r[2],dpsnr=r[3]) for i,r in enumerate(agg) if r[0]>0]
def angular38(n,cam,e,model,k=None):
    M,ctx,Z=model
    G=query(cam,M);lay=live37(ctx,e)
    torch.cuda.synchronize();t=time.monotonic()
    cols,D=paint38(M,cam,G,Z);torch.cuda.synchronize();dt=time.monotonic()-t
    for f in FIELDS38:
        L=layer36(lay,'Parent' if f=='Base' else f)
        for name,col in cols.items():
            diff=(col-G[3]).abs().amax(1)
            meta=dict(prepare_ms=dt*1.e3,changed=float((diff>1./255.).float().mean()),
                change=float(diff.mean()),hull=float(D.sqrt().mean()))
            yield f,name,compose36(set_rgb(G,col),L),meta
def score38(n,ns,src,tag,lock,w,model,arms,files,emit,start,code,extra,refs=refs38):
    d=out38(n,tag);ref=refs(n,ns)
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    sanity=dict(raster=raster_self_check(torch),ssim=test_ssim())
    data={k:io.sha(root/(k+'.json')) for k in ('eligibility','image','depth')}
    items,proof,_,hh=bank34(n,ns,root);es=camera(n,SOURCES)[1]
    sums=[];audit=[];renders=[];hashes={}
    for j,(v,k,e,im,y,sets) in enumerate(items):
        name='cam'+str(v)+'.json';path=d/name
        mark=dict(scan=n,camera=v,script=io.sha(Path(code)),common=io.sha(Path(__file__)),
            lock=lock,data=data,obs=proof[str(v)],extra=extra)
        if path.exists():
            part=io.read(path);assert mark==part['identity']
            if not hashes:hashes.update(part['ref'])
            assert hashes==part['ref']
        else:
            cam=calibration(lattice(k,1),e,1200,1600);pose=span(es,e)
            aux=geometry(w,n,(v,k,e,im,y,dict(sets)),hashes);mask=sets['fg'][0]
            errs={};rows=[];zones=[];hs=[];ids={}
            for f,arm,g,meta in emit(n,cam,e,model,k):
                label=f+'_'+arm
                torch.cuda.synchronize();t=time.monotonic()
                out=g if isinstance(g,dict) else render(cam,*g);z=depth32(out);rgb=out['rgb'];alpha=out['alpha']
                torch.cuda.synchronize();dt=meta.get('combined_ms',(time.monotonic()-t)*1.e3)*.001
                h=dict(scan=n,arm=label,view=v,median=msha(z),alpha=msha(alpha),rgb=msha(rgb))
                assert all(h[key]==ref[f,v][key] for key in ('median','alpha')),(n,v,label)
                hs.append(h)
                err=(rgb[mask].clamp(0.,1.)-im[mask]).square().mean(-1).double()
                if arm=='Linear':
                    assert h['rgb']==ref[f,v]['rgb'],(n,v,f)
                    errs[f]=err;ids[f]=region38(z[mask],aux,alpha[mask])
                for row in measure(n,label,v,dt,rgb,z,alpha,im,y,sets):
                    row.update(subset='side' if v in SIDE else 'other',**pose,**meta,
                               miss_rate=row['miss']/row['n'],good_rate=row['within5']/row['n'])
                    rows.append(row)
                    if row['part']=='fg':zones+=decomp38(n,label,v,ids[f],err,errs[f],row)
            part=dict(identity=mark,rows=rows,zones=zones,hashes=hs,ref=hashes)
            io.put(path,part)
        files[name]=io.sha(path)
        assert len(part['rows'])==len(arms)*2 and [q['arm'] for q in part['hashes']]==arms
        sums+=part['rows'];audit+=part['zones'];renders+=part['hashes']
        if j%5==4:print('VIEW38',n,j+1,round(time.monotonic()-start,1),flush=True)
    for name,a in [('views',sums),('zones',audit),('view_hashes',renders)]:table(d/(name+'.csv'),a)
    for arm in arms:
        a=[v for v in sums if v['arm']==arm and v['part']=='fg']
        assert len(a)==25
        print('EVAL38',n,arm,*[round(float(np.mean([v[k] for v in a])),7) for k in
            ('L5','L200','psnr','ssim','changed','change','render_seconds')],flush=True)
    finish38(n,tag,d,files,code,start,arms=arms,lock=lock,src=src,data=data,
        proof=proof,truth=hashes,manifest=hh,checks=sanity,repeat=50,type='readout',extra=extra,
        common=io.sha(Path(__file__)),protected=len(renders))
@torch.no_grad()
def run38(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if saved38(n,tag,lock,labels38()):return
    q=receipt38(n,src)[1]
    assert q['arms']==labels38() and q['code']==io.sha(Path(rules.__file__))
    assert q['lock']==freeze38([trunk36(ns),held38(ns)],ns)
    w,M,ctx,Z,stamp=pkg38(n,ns);assert stamp==q['stamp']
    score38(n,ns,src,tag,lock,w,(M,ctx,Z),labels38(),{},angular38,start,__file__,dict(code=q['code']))
if __name__=='__main__':
    a,ns=args37(['src']);lock=freeze38([a.src],ns)
    for n in a.scan:run38(n,ns,a.src,a.out,lock)