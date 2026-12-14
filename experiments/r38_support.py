"""R38B. Project unit query directions onto per-primitive support triangles.
At a source direction all strict policies must reproduce the original RGB exactly.
"""
from .r38_state import *
from .r33_light import signature
from .r33_adapt import axes_digest
import torch.nn.functional as F
NAMES38=['Linear','Center','Half','Range','Hull','Damped','Support','Equal','Fixed']
STRICT38=[k for k in NAMES38 if k not in ('Center','Half')]
FIELDS38=['Base','Pivot']
def labels38():return [a+'_'+b for a in FIELDS38 for b in NAMES38]
def prim38(M,centers):
    X=M['parent']['base'][0]
    u=[F.normalize(x[None]-X,dim=1) for x in centers]
    co=[basis_color(M['c'],M['b'],d-M['origin']) for d in u]
    norm=lambda x:x.square().sum(-1,keepdim=True)
    m=M['origin'];V=(1.-norm(m)).clamp(0.,1.)*(norm(m)>1.e-10)
    eq=(1.-norm(sum(u)/3.)).clamp(0.,1.)
    return dict(u=u,lo=torch.stack(co).amin(0),hi=torch.stack(co).amax(0),
        V=V,eq=eq,fixed=eq.mean())
def project38(u,src):
    def inner(x,y):return (x*y).sum(1,keepdim=True)
    a,b,c=src
    # Normal equations are used only for a possible triangle interior.
    d=b-a;e=c-a;v=u-a;g=inner(d,d);h=inner(e,e);j=inner(d,e)
    x=inner(d,v);y=inner(e,v)
    den=g*h-j*j
    r=(x*h-j*y)/den.clamp_min(1.e-15)
    t=(y*g-j*x)/den.clamp_min(1.e-15)
    ok=(den>1.e-6*g*h+1.e-15)&(r>=0)&(t>=0)&(r+t<=1.)
    p=a+d*r+e*t
    dist=torch.where(ok,inner(p-u,p-u),torch.inf)
    for i in range(3):
        s=src[i];j=src[(i+1)%3]-s
        q=s+j*(inner(u-s,j)/inner(j,j).clamp_min(1.e-12)).clamp(0.,1.)
        diff=inner(u-q,u-q);p=torch.where(diff<dist,q,p);dist=torch.minimum(dist,diff)
    close=dist<=1.e-12
    return torch.where(close,u,p),torch.where(close,0.,dist)
def paint38(M,cam,G,Z):
    c,b,m=M['c'],M['b'],M['origin'];u=direction(cam,G[0])
    h,D=project38(u,Z['u'])
    linear=basis_color(c,b,u-m)
    hull=basis_color(c,b,h-m)
    def shrink(x,V):
        g=V/(V+D).clamp_min(1.e-12)
        return torch.where(D==0.,linear,c+g*(x-c))
    colors=dict(Linear=G[3],Center=c,Half=(linear+c)*.5,
        Range=linear.maximum(Z['lo']).minimum(Z['hi']),Hull=hull,
        Damped=shrink(linear,Z['V']),Support=shrink(hull,Z['V']),
        Equal=shrink(hull,Z['eq']),Fixed=shrink(hull,Z['fixed']))
    assert list(colors)==NAMES38
    return {k:x.clamp(0.,1.) for k,x in colors.items()},D
def pkg38(n,ns):
    w,M,ctx,q=restore37(n,ns,held38(ns))
    assert q['ratio']==40 and q['accepted']['Pivot']
    centers=torch.stack([calibration(k,e,H,W).raster_settings.campos for k,e in zip(w['K'],w['E'])])
    Z=prim38(M,centers)
    stamp=dict(color=signature(M),optical=axes_digest(M['parent']),identity=q['identity']['Pivot'],
        centers=cpu35(centers).tolist(),extra=centers.numel()*4,variance=float(Z['V'].mean()),fixed=float(Z['fixed']))
    return w,M,ctx,Z,stamp
def micro38():
    u=T([[.2,.21,.4],[.9,.8,-.2],[-.2,.3,.3],[2.,0.,0.],[.5,.2,0.]])
    a=u*0.;b=a.clone();b[:,0]=1.;c=a.clone();c[:,1]=1.
    q,d=project38(u,[a,b,c])
    err=float((q-T([[.2,.21,0.],[.55,.45,0.],[0.,.3,0.],[1.,0.,0.],[.5,.2,0.]])).abs().max())
    assert err<1.e-6 and float((project38(u,[a,a,b])[0]-u.clamp(0.,1.)*b).abs().max())<1.e-6
    return err
@torch.no_grad()
def prepare38(n,ns,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if saved38(n,tag,lock,labels38()):return
    d=out38(n,tag);files={};checks=micro38()
    w,M,ctx,Z,stamp=pkg38(n,ns);bank,hs=views38(n,w)
    rows=[]
    for res,v,k,e,h,b in cameras36(n,w):
        cam=calibration(k,e,h,b);G=query(cam,M);bank0=live37(ctx,e)
        i=list(SOURCES).index(v)
        im=bank[{'chart':'std','input':'full'}[res]][i][1] if res!='sensor' else None
        torch.cuda.synchronize();t=time.monotonic()
        cols,D=paint38(M,cam,G,Z);torch.cuda.synchronize();ms=(time.monotonic()-t)*1000.
        assert not D.any() and all(torch.equal(cols[key],G[3]) for key in STRICT38)
        for f in FIELDS38:
            P=layer36(bank0,'Parent' if f=='Base' else f)
            ref=read36(cam,compose36(G,P))
            for name,col in cols.items():
                torch.cuda.synchronize();t=time.monotonic()
                r=read36(cam,compose36(set_rgb(G,col),P))
                torch.cuda.synchronize();dt=(time.monotonic()-t)*1.e3
                val=effect36(ref,r)
                assert val['bits']==0 and val['alpha']==0
                if name in STRICT38:assert val['rgb']==0
                rows.append(dict(scan=n,view=v,lattice=res,arm=f+'_'+name,strict=int(name in STRICT38),
                    ms=dt,prepare_ms=ms,psnr=None if im is None else float(ps38(r[1],im)),**val))
        table(d/'source.csv',rows)
        print('SOURCE38',n,v,res,round(time.monotonic()-start,2),flush=True)
    assert len(rows)==162
    finish38(n,tag,d,files,__file__,start,arms=labels38(),lock=lock,checks=checks,type='support',
        src=held38(ns),stamp=stamp,strict=STRICT38,photos=hs,video=0)
if __name__=='__main__':
    a,ns=args37();lock=freeze38([trunk36(ns),held38(ns)],ns)
    for n in a.scan:prepare38(n,ns,a.out,lock)