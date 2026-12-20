"""44G11-M. Test ray search in the original input cameras. No held imagery."""
from . import r44_mipband as D
from .r44_mipband import P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
from torch.nn import functional as F
DEPTHS=96
TOL=.02
VAR=.01
SEED=441101
BLOCK=8192
def previous(sc,t,h):
    p=P.root(sc,t);rec.match(p/'verified.json',h);r=rec.verify(p)['request']
    assert r['scene']==sc and r['inputs']==N and r['tag']==t
    for k,g in r['code'].items():rec.match(Path(__file__).parent/k,g)
    f=D.previous(sc,r['prior'],r['pin']);cert=H.U.table(p/'sealed.csv')
    s=rec.verify(f[3])['request'];assert len(cert)==10 and s['scene']==sc and s['inputs']==N
    cams=P.record(sc,s['source'])
    return p,f,cert,s,cams
def state(j,y):
    p,f,cert,s,cams=y
    x,z,c,mu,idx=D.state(j,f);b=P.load(p/f'base{j}.npz');a=cert[j]
    assert G.R.L.digest(b)==a['base'] and B.sha(b['smooth'])==a['Low']
    assert idx==int(a['idx'])==cams[j][0]['idx'] and len(c['pixel'])==int(a['pixels'])
    return x,z,c['pixel'],b['smooth'],idx
def training(sc,s):
    store=P.model(sc,s['lock']);pin,meta,geo,draw=store
    k,e,z=P.sources(geo,draw,meta);assert P.digest(z)==s['srcDepth'] and s['source']==pin
    (K,E,ims,_),doc=Q.read(sc,pin)
    assert doc==meta and np.array_equal(e,E) and all(i.dtype==np.uint8 for i in ims)
    val=sh.numpy(z[z>.01])
    lo,hi=np.quantile(val,[.01,.99])*np.array([.5,2.])
    assert hi>lo>0 and np.isfinite(hi)
    layers=1./torch.linspace(1./lo,1./hi,DEPTHS,dtype=torch.float64,device='cuda')
    images=torch.as_tensor(np.stack(ims),device='cuda').permute(0,3,1,2).contiguous().float().div_(255.)
    h,w=z.shape[1:]
    for i in range(N):
        np.testing.assert_allclose(k[i],Q.cal.resize(K[i],ims[i].shape[:2],(h,w)),atol=1.e-9,rtol=0.)
    return e,k,z,images,layers,meta['unit']
def matrix(cam,hw,source):
    e,k,z,ims,levels,unit=source
    h,w=hw;K,E=B.camera(cam,w,h);E=Q.invert_unit(E,unit)
    rot=e[:,:3,:3]@E[:3,:3].T
    trans=e[:,:3,3]-rot@E[:3,3]
    ray=k@rot@np.linalg.inv(K);off=(k@trans[...,None])[...,0]
    assert np.isfinite(ray).all() and np.isfinite(off).all()
    a=lambda t:torch.as_tensor(t,device='cuda',dtype=torch.float64)
    return a(ray),a(off)
def query(i,uv,z,images):
    h,w=z.shape[1:];dep=uv[...,2]
    xy=uv[...,:2]/dep.clamp_min(1.e-6)[...,None]
    grid=((xy+.5)*xy.new_tensor([2./w,2./h])-1.).float()
    mask=(dep>.01)&(grid.abs()<1.).all(-1)
    g=grid.clamp(-1.,1.)[None]
    colors=F.grid_sample(images[i:i+1],g,mode='bilinear',padding_mode='border',align_corners=False)[0].permute(1,2,0)
    zs=F.grid_sample(z[i:i+1,None],g,mode='nearest',padding_mode='border',align_corners=False)[0,0]
    return mask,zs,colors
def trace(u,mat,source):
    ray,off=mat;e,k,z,images,levels,unit=source
    n=len(u);v=images.new_zeros((n,DEPTHS));var=v.clone();sse=v.clone()
    col=images.new_zeros((n,DEPTHS,3));free=v.bool()
    bg=images.new_zeros((n,3));have=images.new_zeros(n)
    frustum=v.bool();known=v.bool();ever=v.bool()
    for i in range(N):
        b=u@ray[i].T
        m,_,a=query(i,b[:,None],z,images);bg+=a[:,0]*m.float();have+=m[:,0].float()
        pt=b[:,None]*levels[None,:,None]+off[i]
        m,ref,rgb=query(i,pt,z,images)
        ok=m&(ref>.01);frustum|=m;known|=ok
        diff=((pt[...,2]-ref)/ref.clamp_min(.01)).float()
        agree=ok&(diff.abs()<=TOL);ever|=agree
        free|=ok&(diff< -TOL)
        w=agree.float();v+=w;col+=w[...,None]*rgb
        var+=w*rgb.square().mean(-1)
        sse+=w*(diff/TOL).square()
    col=col/v.clamp_min(1.)[...,None]
    var=(var/v.clamp_min(1.)-col.square().mean(-1)).clamp_min(0.)
    per=sse/v.clamp_min(1.)
    v[free]=0.
    top=v.amax(1);loss=(var/VAR+per).masked_fill(v!=top[:,None],float('inf'))
    best=loss.argmin(1);ar=torch.arange(n,device='cuda')
    take=lambda x:x[ar,best]
    anyvote=top>0
    assert ((take(v)==top)&(take(per)<=1.0001)).all() and not (anyvote&take(free)).any()
    return dict(votes=top.byte(),layer=torch.where(anyvote,best,255).byte(),
        rgb=torch.where(anyvote[:,None],take(col),0.).clamp(0.,1.),
        var=torch.where(anyvote,take(var),0.),loss=torch.where(anyvote,take(loss),0.),
        bg=(bg/have.clamp_min(1.)[:,None]).clamp(0.,1.),have=have.byte(),
        frame=frustum.any(1),known=known.any(1),ever=ever.any(1))
def trace_grid(p,hw,cam,src):
    h,w=hw;mat=matrix(cam,hw,src);acc=[]
    for start in range(0,len(p),BLOCK):
        ix=torch.as_tensor(p[start:start+BLOCK],device='cuda').long()
        u=torch.stack([ix%w,ix//w,torch.ones_like(ix)],-1).double()
        acc.append(trace(u,mat,src))
    q={k:sh.numpy(torch.cat([x[k] for x in acc])) for k in acc[0]}
    assert all(np.isfinite(x).all() and len(x)==len(p) for x in q.values())
    assert (q['frame']>=q['known']).all() and (q['known']>=q['ever']).all() and (q['ever']>=(q['votes']>0)).all()
    q['pixel']=p
    return q
def masks(q):
    v=q['votes'];two=v>=2
    return dict(Hit=v>0,One=v==1,Two=two,Stable=two&(q['var']<=VAR),Sky=q['have']>0,
                NoHit=v==0,Far=(v==0)&(q['have']>0),Outside=~q['frame'],Unknown=~q['known'],
                Rejected=q['ever']&(v==0))
def choices(base,q,i):
    m=masks(q);rand=np.random.default_rng(SEED+N*1000+int(i))
    out={'Low':base}
    for k in ('Hit','Two','Stable','Sky','Far'):
        a=base.copy();sel=m[k];src=q['bg'] if k in ('Sky','Far') else q['rgb']
        a[sel]=src[sel];out[k]=a
        b=base.copy();b[sel]=src[rand.permutation(np.flatnonzero(sel))];out[k+'Mix']=b
    t=np.where(m['Two'],1./(1.+q['loss']),np.float32(.25))
    z=m['Hit']|m['Far']
    pred=np.where(m['Hit'][:,None],q['rgb'],q['bg'])
    out['Soft']=np.clip(base+(t*z)[:,None]*(pred-base),0.,1.)
    assert np.array_equal(base[~z],out['Soft'][~z])
    return out
@torch.no_grad()
def main(sc,h,tag,prior):
    T.setup();y=previous(sc,prior,h);src=training(sc,y[3]);d=P.root(sc,tag)
    meta=dict(tag=tag,scene=sc,inputs=N,prior=prior,pin=h,tol=TOL,var=VAR,seed=SEED,levels=sh.numpy(src[4]).tolist(),
        code={Path(k).name:rec.sha(Path(k)) for k in (__file__,P.__file__,D.__file__,Q.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',meta);files=[d/'request.json'];rows=[];st=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for j,(cam,hw) in enumerate(y[4]):
            x,z,ix,low,idx=state(j,y);assert z.shape==tuple(hw)
            q=trace_grid(ix,hw,cam,src)
            f=d/f'trace{j}.npz';P.deposit(f,**q);files.append(f)
            assert G.R.L.digest(q)==G.R.L.digest(P.load(f))
            colors=choices(low,q,idx)
            assert all(a.dtype==np.float32 and np.isfinite(a).all() for a in colors.values())
            row=dict(index=j,idx=idx,zero=len(ix),sha=G.R.L.digest(q))
            row.update({k:int(v.sum()) for k,v in masks(q).items()})
            row.update({'sha'+k:B.sha(a) for k,a in colors.items()});rows.append(row)
            print('SWEEP',sc,N,idx,len(ix),row['One'],row['Two'],row['Stable'],row['Far'],flush=True)
            del q,x,z,low,colors;gc.collect()
        rec.table(d/'sealed.csv',rows);files.append(d/'sealed.csv')
        rec.seal(d,meta,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,meta);print('SWEEP_LOCK',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='sweep1');p.add_argument('--prior',default='band2')
    a=p.parse_args();assert __debug__;main(a.scene,a.lock,a.tag,a.prior)
