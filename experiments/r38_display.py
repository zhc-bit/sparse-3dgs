"""38D. Color-only probes for residual transmittance. No hits or depths are created."""
from .r38_support import *
import torch.nn.functional as F
COLORS38=['Linear','Gray','Mean','Unit','Pool','Coarse','Pyramid','Empty']
def keys38():return [f+'_'+k for f in FIELDS38 for k in COLORS38]
def grid38(k,h,w,s):
    x,y=round(w/s),round(h/s)
    sx,sy=x/w,y/h
    K=np.array([[sx,0.,.5*(sx-1.)],[0.,sy,.5*(sy-1.)],[0.,0.,1.]])@k
    return K,y,x
def release38(cam,centers):
    gap=(cam.raster_settings.campos[None]-centers).norm(dim=1).min()
    limit=(centers[:,None]-centers[None]).norm(dim=-1).max()
    return (gap*4./limit.clamp_min(1.e-6)).clamp(0.,1.)
def chw38(u):return u.permute(2,0,1)[None]
def hwc38(u):return u[0].permute(1,2,0)
def packed38(o):return torch.cat([o['rgb'],o['alpha'][:,:,None]],2)
def merge38(plane,back):
    return plane[:,:,:3]+(1.-plane[:,:,3:]).clamp(0.,1.)*back
def up38(u,shape):return hwc38(F.interpolate(chw38(u),size=shape,mode='bilinear',align_corners=False))
def stamp38():
    torch.cuda.synchronize()
    return time.monotonic()
def display38(n,cam,e,model,k):
    M,ctx,centers=model
    h,w=cam.raster_settings.image_height,cam.raster_settings.image_width
    a=stamp38();r=release38(cam,centers)
    g=query(cam,M);lay=layer36(live37(ctx,e),'Pivot')
    cams=[]
    for s in (16,8,4,2):
        K,p,q=grid38(k,h,w,s);c=calibration(K,e,p,q);cams.append((c,(p,q)))
    z=stamp38();co=[query(c,M) for c,_ in cams];u=stamp38()
    for f in FIELDS38:
        L=lay if f=='Pivot' else None
        t=stamp38();o=render(cam,*compose36(g,L));Y=packed38(o)
        color=Y[:,:,:3];A=Y[:,:,3:]
        mu=(color.sum((0,1))/A.sum().clamp_min(1.)).view(1,1,3).clamp(0.,1.)
        common=stamp38();pool=mu
        for c,sz in cams:
            pooled=hwc38(F.interpolate(chw38(Y),size=sz,mode='area'))
            pool=merge38(up38(pooled,(h,w)),pool)
        end_pool=stamp38();pyramid=mu
        for i,((c,sz),G) in enumerate(zip(cams,co)):
            layer=packed38(render(c,*compose36(G,L)))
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
            if name=='Coarse':extra=end_low-end_pool+u-z
            if name in ('Pyramid','Empty'):extra=end_field-end_pool+u-z
            s=stamp38()
            J=color if name=='Linear' else torch.lerp(color,trial_color.clamp(0.,1.),r)
            dt=(z-a+common-t+extra+stamp38()-s)*1000.
            diff=(J-color).abs().amax(-1)
            meta=dict(prepare_ms=extra*1.e3,changed=float((diff>1./255.).float().mean()),
                change=float(diff.mean()),release=float(r),combined_ms=dt,
                dark=int(((A[...,0]<.001)&(J.mean(2)>.01)).sum()))
            yield f,name,dict(o,rgb=J),meta
def model38d(n,ns):
    w,M,ctx,Z,stamp=pkg38(n,ns)
    return w,(M,ctx,T(stamp['centers'])),stamp
@torch.no_grad()
def prepare38d(n,ns,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if saved38(n,tag,lock,keys38()):return
    d=out38(n,tag);files={};w,model,stamp=model38d(n,ns)
    rows=[]
    for res,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);refs={}
        for f,key,o,meta in display38(n,cam,e,model,k):
            r=(depth32(o),o['rgb'],o['alpha'])
            if key=='Linear':refs[f]=r
            row=effect36(refs[f],r)
            assert row['bits']==0 and row['alpha']==0 and row['rgb']==0 and meta['release']==0
            rows.append(dict(scan=n,arm=f+'_'+key,view=v,lattice=res,**meta,**row))
        table(d/'source.csv',rows)
        print('DISPLAY38',n,v,res,round(time.monotonic()-start,2),flush=True)
    assert len(rows)==144
    finish38(n,tag,d,files,__file__,start,arms=keys38(),lock=lock,type='display',
        src=held38(ns),stamp=stamp,strict=keys38(),video=0)
if __name__=='__main__':
    a,ns=args37();lock=freeze38([trunk36(ns),held38(ns)],ns)
    for n in a.scan:prepare38d(n,ns,a.out,lock)