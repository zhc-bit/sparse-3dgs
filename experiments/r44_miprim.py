"""44G9-M. Virtual tangent continuation and a matched 2D nearest-colour baseline.
Input data, K, committed outputs of G8-M, and cameras only. No held colours.
"""
from . import r44_mipholes as P
from .r44_mipholes import H,T,N,J,B,Q,A,G,K,sh,rec,np,torch,Path,math,argparse,gc,time,SCENES,NS
from scipy.ndimage import distance_transform_edt
LEVELS=(1.5,2.,4.)
def inherit(sc,prior,pin):
    d=P.root(sc,prior);rec.match(d/'verified.json',pin)
    root=rec.verify(d);r=root['request']
    assert r['inputs']==N and r['scene']==sc and r['tag']==prior
    for file,h in r['code'].items():rec.match(Path(__file__).parent/file,h)
    rows=H.U.table(d/'views.csv');assert len(rows)==10
    return d,r,rows
def unpack(z,field,h,w):
    return np.unpackbits(z[field],bitorder='little',count=h*w).reshape(h,w).astype(bool)
def original(d,j,r):
    z=P.load(d/f'frame{j}.npz');k=z.pop('original')
    assert G.R.L.digest(z)==r['setHash'] and B.sha(k)==r['rgb']
    h,w,c=k.shape;assert c==3 and (h,w)==(int(r['H']),int(r['W']))
    x=k.copy();x.reshape(-1,3)[z['pixel']]=z['new']
    z0=unpack(z,'zero',h,w)
    assert B.sha(x)==r['shaCond'] and not z0.reshape(-1)[z['pixel']].any()
    assert (x[z0]==0.).all() and np.array_equal(k[z0],x[z0]) and int(z0.sum())==int(r['zero'])
    return k,x,z0
def grow(state,cam,hw,mul,device,src,zero):
    _,meta,geo,draw=state
    h,w=hw;k,e=B.camera(cam,w,h);E=Q.invert_unit(e,meta['unit'])
    extended=dict(geo,scale=geo['scale']*mul)
    color,frame=H.direct(extended,draw,k,E,h,w)
    z,alpha,rgb=frame['z'],frame['alpha'],frame['rgb']
    assert torch.isfinite(alpha).all() and torch.isfinite(z).all() and torch.isfinite(rgb).all()
    view=NS(k=k,e=E,height=h,width=w)
    obj=dict(extended,color=color,origin=color.new_empty((len(color),0)),coeff=color.new_empty((len(color),0,3)))
    mask=torch.as_tensor(zero,device=z.device)
    sel=mask&(z<=0)&(alpha>0)&(alpha<.5)
    valid=z>0;dep=z.clone()
    fail=0
    if sel.any():
        raster,stack=G.R.forward(obj,view);frame['id']=torch.where(sel,-1,0)
        match,mz,_,s,_,_=G.condition(view,device,raster,stack,frame)
        valid=valid|match;dep[match]=mz[match];fail=s['fail']
    a=mask&valid
    sy,sx=torch.where(a)
    votes,free,seen=P.assess(G.unproject(view,sy,sx,dep[a]),src)
    chosen=torch.zeros_like(mask);chosen[a]=(votes>0)&(free==0)
    c=(rgb[mask]/alpha[mask].clamp_min(1.e-8)[:,None]).clamp(0.,1.)
    assert torch.isfinite(c).all() and not ((alpha<=0.)&chosen).any()
    return sh.numpy(c),sh.numpy(alpha[mask]),sh.numpy(dep[mask]),sh.numpy(chosen[mask]),fail
def proposal(cam,hw,state,device,src,k,x,zero):
    h,w=zero.shape;assert (h,w)==tuple(hw) and (~zero).any()
    outside=np.flatnonzero(zero).astype('i4')
    coords=distance_transform_edt(zero,return_distances=False,return_indices=True)
    nearest=(coords[0][zero]*w+coords[1][zero]).astype('i4')
    assert not zero.ravel()[nearest].any()
    a=dict(pixel=outside,nearest=nearest)
    n=len(outside);stage=np.zeros(n,'u1');col=np.zeros((n,3),'f4');dep=np.zeros(n,'f4')
    opacity=np.zeros(n,'f4');ok=np.zeros(n,bool)
    rates={}
    for m,level in enumerate(LEVELS,1):
        rgb,wgt,d,seen,fail=grow(state,cam,hw,level,device,src,zero)
        has=wgt>0;add=has&(stage==0)
        stage[add]=m;col[add]=rgb[add];dep[add]=d[add];ok[add]=seen[add];opacity[add]=wgt[add]
        rates['new'+str(m)]=int(add.sum());rates['active'+str(m)]=int(has.sum())
        rates['failed'+str(m)]=int(fail)
    assert not (ok&(stage==0)).any() and int((stage>0).sum())==sum(rates['new'+str(j)] for j in (1,2,3))
    # Save aligned colors and depths, direct largest-footprint control independently.
    a.update(stage=stage,first=col,z=dep,support=ok,alpha=opacity,largest=rgb,has=has)
    assert np.isfinite(col).all() and np.isfinite(dep).all() and not (ok&(dep<=0.)).any()
    rates.update(total=n,first=int((stage>0).sum()),support=int(ok.sum()),remain=int((stage==0).sum()))
    return a,rates
def color_prior(sc,h):
    trip,_=Q.read(sc,h);ims=trip[2];assert len(ims)==N
    mu=np.mean([v.mean(axis=(0,1),dtype='f8')/255. for v in ims],axis=0)
    assert ((mu>0)&(mu<1)).all()
    return mu.astype('f4')
def controls(c,x,mu):
    before=c['pixel'];first=c['stage']>0;support=c['support']
    n=x.reshape(-1,3)[c['nearest']]
    uniform=np.broadcast_to(mu,n.shape)
    full=np.ones(len(before),bool)
    arms={'First':(first,c['first']),'Large':(c['has'],c['largest']),'Seen':(support,c['first']),
          'Nearest':(first,n),'Average':(first,uniform),'NearSeen':(support,n),'AvgSeen':(support,uniform),
          'NearAll':(full,n),'AvgAll':(full,uniform),'NearLarge':(c['has'],n),'AvgLarge':(c['has'],uniform)}
    for i in (1,2):arms['Until'+str(i)]=(first&(c['stage']<=i),c['first'])
    return arms
@torch.no_grad()
def main(sc,pin,tag,prior):
    T.setup();f,r,rows=inherit(sc,prior,pin);state=P.model(sc,r['lock']);views=P.record(sc,state[0])
    src=P.sources(state[2],state[3],state[1]);assert P.digest(src[-1])==r['srcDepth']
    dev=G.O.Device(P.root(sc,tag+'cuda'),G.KERNEL,('collect','confidence'))
    assert dev.sha==r['kernel']
    d=P.root(sc,tag);mu=color_prior(sc,state[0])
    req=dict(inputs=N,scene=sc,tag=tag,prior=prior,lock=pin,levels=list(LEVELS),mu=mu.tolist(),
        code={Path(k).name:rec.sha(Path(k)) for k in (__file__,P.__file__,H.__file__,G.__file__,Q.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',req);files=[d/'request.json'];records=[];st=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for j,((cam,hw),row) in enumerate(zip(views,rows)):
            assert int(row['idx'])==cam['idx'];k,x,z=original(f,j,row)
            c,q=proposal(cam,hw,state,dev,src,k,x,z)
            loc=d/f'layer{j}.npz';P.deposit(loc,**c);files.append(loc)
            identity=G.R.L.digest(c);assert G.R.L.digest(P.load(loc))==identity
            for key,(sel,col) in controls(c,x,mu).items():
                q['mask'+key]=B.sha(c['pixel'][sel])
                q['color'+key]=B.sha(col[sel])
            records.append(dict(index=j,idx=cam['idx'],digest=identity,**q))
            print('RIM_VIEW',sc,N,j,q['total'],q['first'],q['support'],flush=True)
            del k,x,z,c;gc.collect()
        assert len(records)==10
        rec.table(d/'coverage.csv',records);files.append(d/'coverage.csv')
        rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('RIM_LOCK',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='radius1');p.add_argument('--prior',default='holes1')
    a=p.parse_args();assert __debug__;main(a.scene,a.lock,a.tag,a.prior)
