"""G10-M. Low-pass background and frozen residual interventions. Inputs never include test RGB."""
from . import r44_miprim as X
from .r44_miprim import P,H,T,B,Q,A,G,K,sh,rec,np,torch,Path,math,argparse,gc,time,SCENES,N
import torch.nn.functional as fn
LEVELS=[4,8,16,32,64,128,256,512]
SEED=440310
def previous(sc,t,h):
    p=P.root(sc,t);rec.match(p/'verified.json',h);r=rec.verify(p)['request']
    assert r['tag']==t and r['scene']==sc and r['inputs']==N and r['levels']==list(X.LEVELS)
    for f,g in r['code'].items():rec.match(Path(__file__).parent/f,g)
    meta=H.U.table(p/'coverage.csv')
    f,v,a=X.inherit(sc,r['prior'],r['lock'])
    assert v['unit'] and len(a)==len(meta)==10
    return p,r,meta,f,a
def state(j,cache):
    p,r,meta,f,a=cache
    k,x,z=X.original(f,j,a[j]);c=P.load(p/f'layer{j}.npz')
    assert G.R.L.digest(c)==meta[j]['digest']
    assert np.array_equal(c['pixel'],np.flatnonzero(z))
    return x,z,c,np.array(r['mu'],'f4'),int(meta[j]['idx'])
def low(x,z,mu):
    h,w=z.shape
    y=torch.as_tensor(x,dtype=torch.float32,device='cuda')
    avg=torch.as_tensor(mu,device='cuda');mask=torch.as_tensor(z,device='cuda')
    q=torch.cat([y,y.square(),(~mask).float()[...,None]],-1).permute(2,0,1).contiguous()[None]
    a,b=avg.expand(int(mask.sum()),3).clone(),avg.expand(int(mask.sum()),3).clone()
    rest=a.new_ones((len(a),1));material=a.new_zeros((len(a),1))
    for level in LEVELS:
        # Area means of known intensities, second moments and occupancy at matched sample locations.
        y0=fn.interpolate(q,size=(math.ceil(h/level),math.ceil(w/level)),mode='area')
        val=fn.interpolate(y0,size=(h,w),mode='bilinear',align_corners=False)[0].permute(1,2,0)[mask]
        mass=val[:,6:7].clamp(0.,1.);x0=val[:,:3]/mass.clamp_min(1.e-8)
        var=(val[:,3:6]/mass.clamp_min(1.e-8)-x0.square()).clamp_min(0.).mean(1,keepdim=True)
        weight=rest*mass
        scale=1./((1.+level/64.)*(1.+var/.04))
        a.add_(weight*(x0-avg));b.add_(scale*weight*(x0-avg))
        material+=scale*weight;rest*=1.-mass
    assert (material<=1.00001).all() and torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(smooth=sh.numpy(a.clamp(0.,1.)),shrink=sh.numpy(b.clamp(0.,1.)),weight=sh.numpy(material))
def choices(b,c,mu,x,idx):
    p=c['pixel'];near=x.reshape(-1,3)[c['nearest']];first=c['stage']>0
    a=b['smooth'];base=b['shrink']
    gate=np.array([0.,1./1.5,1./2.,1./4.],dtype='f4')[c['stage']]*np.sqrt(np.clip(c['alpha'],0.,1.))
    shift=c['first']-a
    compat=1./(1.+np.mean(shift*shift,axis=1)/.04)
    weight=(gate*compat)[:,None]
    assert not (gate[~first]>0).any()
    rng=np.random.default_rng(SEED+N*1000+idx)
    perm=np.arange(len(p))
    for i in (1,2,3):
        m=np.flatnonzero(c['stage']==i);perm[m]=rng.permutation(m)
    assert np.array_equal(c['stage'][perm],c['stage'])
    def add(u):return np.clip(base+u,0.,1.)
    out={'Mean':np.broadcast_to(mu,base.shape),'Near':near,'Low':a,'Shrink':base,
         'Geo':add(weight*shift),'Shuffle':add(weight*shift[perm]),'NearResidual':add(weight*(near-a)),
         'Half':add(np.float32(.5)*first[:,None]*shift),'Overwrite':np.where(first[:,None],c['first'],base),
         'First':np.where(first[:,None],c['first'],0.)}
    for key in ('Geo','Shuffle','NearResidual','Half','Overwrite'):
        assert np.array_equal(out[key][~first],base[~first])
    return out
@torch.no_grad()
def freeze(sc,tag,h,prior):
    T.setup();p=P.root(sc,tag);cache=previous(sc,prior,h)
    req=dict(scene=sc,inputs=N,tag=tag,pin=h,prior=prior,seed=SEED,levels=LEVELS,
             code={Path(k).name:rec.sha(Path(k)) for k in (__file__,P.__file__,X.__file__)})
    if not (p/'verified.json').exists():
        st=time.monotonic();torch.cuda.reset_peak_memory_stats()
        rec.put(p/'request.json',req);files=[p/'request.json'];rows=[]
        for j in range(10):
            x,z,c,mu,i=state(j,cache);b=low(x,z,mu);f=p/f'base{j}.npz'
            P.deposit(f,**b);files.append(f)
            assert G.R.L.digest(b)==G.R.L.digest(P.load(f))
            out=choices(b,c,mu,x,i);assert all(np.isfinite(y).all() and y.dtype==np.float32 for y in out.values()),[(k,v.dtype,np.isfinite(v).all()) for k,v in out.items()]
            q=dict(index=j,idx=i,pixels=len(c['stage']),opportunities=int((c['stage']>0).sum()),
                   gate=float(b['weight'].mean()) if len(b['weight']) else 0.,base=G.R.L.digest(b))
            q.update({k:B.sha(v) for k,v in out.items()});rows.append(q)
            print('BAND',sc,N,i,q['pixels'],q['gate'],flush=True)
            del out,b,x,z,c;gc.collect()
        rec.table(p/'sealed.csv',rows);files.append(p/'sealed.csv')
        rec.seal(p,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(p,req);print('BAND_LOCK',sc,N,rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('pin')
    p.add_argument('--tag',default='band1');p.add_argument('--prior',default='radius1')
    a=p.parse_args();assert __debug__;freeze(a.scene,a.tag,a.pin,a.prior)
