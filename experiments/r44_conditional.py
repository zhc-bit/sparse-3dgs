"""44G3d. Compute missing-ray conditional depth from the measured matching
front-to-back raster order, and compare a second three-view reconstruction.
No evaluation masks, target images or reference geometry are used here.
"""
from . import r44_sparsemesh as M,r44_latticeroute as Q
from .r44_sparsemesh import J,A,R,P,S,sh,rec,np,Path,DEV,csv,argparse
from .r44_sparsejoint import B,torch,gc
O=B.O
ARMS=('Full','Mean','Mean25','Cond','Cond25','SpA','SpC','MixA','MixC')
KERNEL=O.KERNEL.replace('int emit){','int emit,const float *native_alpha){').replace(
 'int done=0;','int done=0;float limit=1.f-.5f*native_alpha[xy]; float moment=0.f;').replace(
 'if(T>.5f){median=distance;','moment=fmaf(gain,distance,moment);if(T>limit){median=distance;').replace(
 'o[8]=chosen;','o[8]=moment;')
assert 'native_alpha[xy]' in KERNEL and 'if(T>limit)' in KERNEL and 'o[8]=moment' in KERNEL
def gate(root,n,t):
    return root(t)/'condition'/f'scan{n}'
def source(n,t):
    checks=M.locked();X,donor,u=A.load(n,'pair1',S.PIN);idx,h=S.load(n,'rank1')
    arms={}
    for a,b in [('A','Adjoint'),('C','Clear')]:
        d=J.dirs('guard1',n,b);rec.match(d/'verified.json',checks['pins'][str(n)][b])
        assert rec.verify(d)['request']['selection']==h
        arms[a]=J.recover(d/'delta.npz',donor,idx[b])[0]
    dev=O.Device(R.location(n,t,'44G-conditioned-driver'),KERNEL)
    return X,arms,J.anchors(X.E),dev
def condition(v,dev,cam,g,base):
    rgb,m,bucket,pair,geom=O.forward(cam,g)
    alpha=m[1].contiguous()
    assert torch.equal(rgb.permute(1,2,0),base['rgb']) and torch.equal(alpha,base['alpha'])
    mask=(base['id']<0)&(alpha>0)
    assert (alpha[mask]<.5).all()
    ix=torch.where(mask.flatten())[0].int().contiguous()
    q=len(ix);assert q
    buf=alpha.new_empty((q,9));stub=alpha.new_zeros(1);cnt=ix.new_empty(q)
    dev('collect',q,ix,bucket,pair,geom['plane'],geom['center'],geom['rgba'],g[3].contiguous(),
        g[4].contiguous(),cnt,cnt,stub,stub,stub,buf,cnt,v.width,q,0,alpha)
    assert torch.isfinite(buf).all()
    da=(buf[:,0]-alpha[mask]).abs();dc=(buf[:,2:5]-base['rgb'][mask]).abs().amax(1)
    dw=(buf[:,8]-m[0][mask]).abs()
    ok=((buf[:,0]>0)&(buf[:,1]>.01)&(buf[:,8]>0)&(da<1.e-4)&(dc<1.e-4)&(dw<1.e-4))
    assert int((~ok).sum())<=max(30,q//5000), (q,int((~ok).sum()),float(dw.max()))
    match=torch.zeros_like(mask);match[mask]=ok
    median=alpha.new_zeros(alpha.shape);median[mask]=buf[:,1]
    den=alpha.clamp_min(1.e-8)
    expected=m[0]/den
    assert torch.isfinite(expected).all() and (expected[match]>.01).all()
    info=dict(active=q,fail=int((~ok).sum()),max_a=float(da.max()),max_c=float(dc.max()),max_w=float(dw.max()),
         conditional=R.digest(median),expected=R.digest(expected),mask=R.digest(match))
    return match,median,expected,(base['rgb']/den[:,:,None]).clamp(0.,1.),info
def maps(v,X,arms,ctx,dev):
    a=R.render(X.obj,v)
    cam,g=R.forward(X.obj,v)
    use,med,exp,rgb,z=condition(v,dev,cam,g,a)
    aux={k:J.reserve(v,a,p,ctx) for k,p in arms.items()}
    z.update({key:R.digest(t) for key,t in a.items()})
    for k,y in aux.items():
        z.update({k+'_'+f:R.digest(y[f]) for f in ('z','alpha','rgb')})
    return z,(a,aux,use,med,exp,rgb)
def predict(state):
    a,aux,use,med,exp,rgb=state
    core=use&(a['alpha']>=.25)
    def combine(base,mask,z):
        return dict(z=torch.where(mask,z,base['z']),rgb=torch.where(mask[:,:,None],rgb,base['rgb']))
    yield 'Full',a
    for name,z in [('Mean',exp),('Cond',med)]:
        yield name,combine(a,use,z)
        yield name+'25',combine(a,core,z)
    for k,y in aux.items():yield 'Sp'+k,y
    for k,y in aux.items():yield 'Mix'+k,combine(y,core,med)
@torch.no_grad()
def freeze(n,t):
    X,arms,ctx,dev=source(n,t);views=Q.views(n)
    q=dict(tag=t,scan=n,selection=M.GUARD,ptx=dev.sha,arms=list(ARMS),cameras=Q.cam.HASHES[n][0],
        **R.meta(__file__,M.__file__,Q.__file__,O.__file__,J.__file__,S.__file__))
    d=gate(S.root,n,t)
    if (d/'verified.json').exists():rec.verify(d,q);return
    rec.put(d/'request.json',q);rows=[]
    for i,v in views.items():
        z,source0=maps(v,X,arms,ctx,dev)
        a,aux,ok,med,exp,rgb=source0
        row=dict(scan=n,camera=i,miss=int((a['id']<0).sum()),zero=int((a['alpha']==0).sum()),
            small=int((ok&(a['alpha']<.25)).sum()),large=int((ok&(a['alpha']>=.25)).sum()),**z)
        assert row['miss']==row['zero']+row['active']==row['zero']+row['small']+row['large']+row['fail']
        assert tuple(k for k,_ in predict(source0))==ARMS
        rows.append(row)
    assert len(rows)==25
    rec.table(d/'sealed.csv',rows);rec.seal(d,q,[d/'request.json',d/'sealed.csv']);rec.verify(d,q)
    print('COND_FREEZE',n,*[sum(r[k] for r in rows) for k in ('miss','active','fail')],flush=True)
def seal(t):
    pins={};r=[]
    for n in DEV:
        p=gate(S.root,n,t);a=rec.verify(p)['request']
        assert a['tag']==t and a['scan']==n and a['selection']==M.GUARD and a['arms']==list(ARMS)
        for file,x in a['code'].items():rec.match(Path(__file__).parent/file,x)
        pins[str(n)]=rec.sha(p/'verified.json')
        r+=A.table(p/'sealed.csv')
    assert len(r)==100
    d=S.root(t)/'condition/sealed';req=dict(tag=t,pins=pins,selection=M.GUARD,**R.meta(__file__,O.__file__,J.__file__))
    rec.table(d/'all.csv',r);rec.seal(d,req,[d/'all.csv']);rec.verify(d,req)
    print('COND_LOCK',rec.sha(d/'verified.json'),flush=True)
def test():
    # Unit check a matched composite. The median is defined by T before the step.
    a=np.array([.04,.21,.14]);z=np.array([.45,.62,1.11]);t=np.r_[1.,(1.-a).cumprod()]
    w=t[:-1]*a;A0=w.sum()
    assert 0.<A0<.5 and abs(A0-1.+t[-1])<1.e-7
    j=np.flatnonzero(t[:-1]>(1.-.5*A0))[-1]
    assert j==np.searchsorted(w.cumsum(),A0*.5)==1
    assert .62<(z*w).sum()/A0<1.11
    assert 'if(T>.5f)' not in KERNEL
    print('COND_TEST',j,float(A0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('test','freeze','lock'))
    p.add_argument('--tag',default='median1');a=p.parse_args();assert __debug__
    if a.action=='test':test()
    elif a.action=='lock':seal(a.tag)
    else:
        R.setup();R.renderer.check_id()
        for n in DEV:freeze(n,a.tag);gc.collect();torch.cuda.empty_cache()
