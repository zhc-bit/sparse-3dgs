"""R38F. Both complete MAtCha controls, eight matching display rules, unchanged renderer."""
from .r38_display import *
from .r34_matcha import identification
from .r33_official import photometric,PIN
from .r33_full import official_model
from .r33_scale import lattice
import subprocess,sys
BASELINES38=['native','shared']
def keys38f():return [f+'_'+k for f in BASELINES38 for k in COLORS38]
def origin38f(ns):return '34M' if ns==DEV else '34MT'
def baseline38f(n,ns):
    src=origin38f(ns);info=identification(n,src)[1]
    assert info==receipt38(n,src)[1]['models']
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    pcs={k:official_model(info,k,GaussianModel) for k in BASELINES38}
    w=past.get(n,past.source(n,'34E')[0],'full_std')
    centers=torch.stack([calibration(k,e,H,W).raster_settings.campos for k,e in zip(w['K'],w['E'])])
    return w,(pcs,centers),dict(ckpt={k:v['ckpt'] for k,v in info.items()},centers=cpu35(centers).tolist())
def photo38(k,e,h,b,pc):
    z,c,_,a,dt=photometric(k,e,h,b,pc,1)
    return dict(rgb=c,alpha=a,depth=z)
def counter38(n,cam,e,model,k):
    pcs,centers=model
    h,w=cam.raster_settings.image_height,cam.raster_settings.image_width
    a=stamp38();r=release38(cam,centers)
    cams=[]
    for s in (16,8,4,2):
        K,p,q=grid38(k,h,w,s);cams.append((K,(p,q)))
    z=stamp38()
    for f,pc in pcs.items():
        t=stamp38();o=photo38(k,e,h,w,pc);Y=packed38(o)
        color=Y[:,:,:3];A=Y[:,:,3:]
        mu=(color.sum((0,1))/A.sum().clamp_min(1.)).view(1,1,3).clamp(0.,1.)
        common=stamp38();pool=mu
        for _,sz in cams:
            pooled=hwc38(F.interpolate(chw38(Y),size=sz,mode='area'))
            pool=merge38(up38(pooled,(h,w)),pool)
        end_pool=stamp38();pyramid=mu
        for i,(K,(p,q)) in enumerate(cams):
            layer=packed38(photo38(K,e,p,q,pc))
            pyramid=merge38(up38(layer,(h,w)),pyramid)
            if i==0:low=pyramid;end_low=stamp38()
        end_field=stamp38()
        trial=dict(Linear=color,Gray=merge38(Y,.5),Mean=merge38(Y,mu),Unit=color/A.clamp_min(.1),
              Pool=merge38(Y,pool),Coarse=merge38(Y,low),Pyramid=merge38(Y,pyramid),
              Empty=torch.where(A<.5,merge38(Y,pyramid),color))
        assert list(trial)==COLORS38
        for name,trial_color in trial.items():
            extra=0.
            if name=='Pool':extra=end_pool-common
            if name=='Coarse':extra=end_low-end_pool
            if name in ('Pyramid','Empty'):extra=end_field-end_pool
            s=stamp38()
            J=color if name=='Linear' else torch.lerp(color,trial_color.clamp(0.,1.),r)
            dt=(z-a+common-t+extra+stamp38()-s)*1000.
            diff=(J-color).abs().amax(-1)
            meta=dict(prepare_ms=extra*1.e3,changed=float((diff>1./255.).float().mean()),
                change=float(diff.mean()),release=float(r),combined_ms=dt,
                dark=int(((A[...,0]<.001)&(J.mean(2)>.01)).sum()))
            yield f,name,dict(o,rgb=J),meta

@torch.no_grad()
def check38f(n,ns,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if saved38(n,tag,lock,keys38f()):return
    d=out38(n,tag);files={};w,model,stamp=baseline38f(n,ns)
    rows=[]
    for res,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);refs={}
        for f,key,o,meta in counter38(n,cam,e,model,k):
            r=(depth32(o),o['rgb'],o['alpha'])
            if key=='Linear':refs[f]=r
            row=effect36(refs[f],r)
            assert row['bits']==0 and row['alpha']==0 and row['rgb']==0 and meta['release']==0
            rows.append(dict(scan=n,arm=f+'_'+key,view=v,lattice=res,**meta,**row))
        table(d/'source.csv',rows)
        print('DISPLAY38',n,v,res,round(time.monotonic()-start,2),flush=True)
    assert len(rows)==144
    finish38(n,tag,d,files,__file__,start,arms=keys38f(),lock=lock,type='control',
        src=origin38f(ns),stamp=stamp,strict=keys38f(),video=0)
if __name__=='__main__':
    a,ns=args37();lock=freeze38([origin38f(ns),past.source(ns[0],'34E')[0]],ns)
    for n in a.scan:check38f(n,ns,a.out,lock)