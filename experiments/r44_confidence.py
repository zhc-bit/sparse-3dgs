"""44G5. Source support and concentration of sub-threshold ray contributions.
No held photos, depths, measured geometry, scene choice or scoring in this module.
"""
from . import r44_conditional as C,r44_nativefield as F
from .r44_conditional import R,P,Q,A,S,O,rec,np,torch,sh,csv,Path,DEV,gc,argparse
from types import SimpleNamespace as NS
from unittest.mock import patch
import hashlib
TRANSFER=(55,63,65,69,83,97)
SUBSETS={'dev':DEV,'prior':TRANSFER}
PINS={'0':'ebea4cb589e040cf45e1abd6901c4eacba723b87d1fb7d322862d1c0e584218e',
      '1':'b0fca6908450e44afc5492ced765d07e0ff6b8b5b36135a615d42bcbcdbc5782'}
REV='b1c04c61ef3637459a847ce94d6ddecba73475ff'
SEED=445601
ARMS=('Full','Cond','Cond25','Mass','Plane','Merged','One','Two','Entry','Tight','TopA','Random')
MORE=O.KERNEL.replace('void collect(','void confidence(').replace(
    'int emit){','int emit,const float *candidate){').replace(
    'int done=0;','int done=0; float near_mass=0.f; float flat_mass=0.f; float peak=0.f;').replace(
    'float gain=T*alpha;',"""float gain=T*alpha;
    if(fabsf(distance-candidate[xy])<=.005f)near_mass+=gain;
    if(r<=l)flat_mass+=gain;
    peak=fmaxf(peak,gain);""").replace(
    'o[5]=screen;o[6]=hits;o[7]=behind;', 'o[5]=near_mass;o[6]=flat_mass;o[7]=peak;')
assert 'o[5]=near_mass' in MORE and 'void confidence(' in MORE and 'float near_mass=' in MORE
KERNEL=C.KERNEL+'\n'+MORE
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-support'/t)
def camera(n,group):
    assert n in SUBSETS[group]
    with patch.object(Q,'DEV',SUBSETS[group]):return Q.views(n)
def source(n,group):
    assert n in SUBSETS[group]
    if group=='dev':
        a,k,e,z,_,b,proof=F.field(n)
        info=dict(profile=proof,inputs=b,geom=sh.geo_digest(a))
    else:
        g='0' if n in (55,65,83) else '1'
        base=rec.base(46)/'results/46H-once'
        p=base/'NativeH2/lock'/g
        rec.match(p/'verified.json',PINS[g]);b=rec.verify(p)['request']
        assert b['tag']=='NativeH2' and b['device']==g and b['source']==REV
        q=b['models'][str(n)]['Native']
        d=base/f'NativeH2-{n}-c1/cold/products'
        def fetch(k):return rec.match(d/k,q['files'][k]['sha'])
        a=sh.read(fetch('field.npz'));assert sh.geo_digest(a)==q['geometry']
        with np.load(fetch('median.npz'),allow_pickle=False) as x:k,e,z=[x[m] for m in ('K','E','z')]
        info=dict(device=g,pin=PINS[g],geom=q['geometry'],model=q['files']['field.npz'],median=q['files']['median.npz'])
    assert k.shape==(3,3,3) and e.shape==(3,4,4) and z.shape==(3,504,672)
    assert sh.inspect(a)==(1016064,3) and np.isfinite(z).all()
    return NS(n=n,obj=sh.tensors(a),K=k,E=e,Z=z,info=info)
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
    extra=buf.new_empty(buf.shape)
    dev('confidence',q,ix,bucket,pair,geom['plane'],geom['center'],geom['rgba'],g[3].contiguous(),
        g[4].contiguous(),cnt,cnt,stub,stub,stub,extra,cnt,v.width,q,0,median.contiguous())
    assert torch.equal(extra[:,0],buf[:,0]) and torch.isfinite(extra).all()
    a0=extra[:,5:7]/buf[:,:1].clamp_min(1.e-8)
    assert a0[ok].min()>=0 and a0[ok].max()<=1.00015
    return match,median,(base['rgb']/den[:,:,None]).clamp(0.,1.),info,a0[ok],extra[ok,7]
def unproject(v,yy,xx,z):
    dev=z.device
    a=lambda x:torch.as_tensor(np.array(x,copy=True),dtype=torch.float64,device=dev)
    pix=torch.stack([xx,yy,torch.ones_like(xx)],1).double()
    rays=pix@a(np.linalg.inv(v.k.astype('f8'))).T
    e=a(v.e)
    return ((z.double()[:,None]*rays)-e[:3,3])@e[:3,:3]
def support(pts,k,e,z):
    f=lambda a:torch.as_tensor(np.array(a,copy=True),device=pts.device,dtype=torch.float64)
    K=f(k);E=f(e);depth=f(z)
    src=pts[None,:,:]@E[:,:3,:3].transpose(1,2)+E[:,None,:3,3]
    D=src[:,:,2];xy=src@K.transpose(1,2)
    px=(xy[:,:,:2]/D.clamp_min(.01)[:,:,None]+.5).floor().long()
    x=px[:,:,0];y=px[:,:,1]
    h,w=z.shape[1:];c=(D>.01)&(x>=0)&(y>=0)&(x<w)&(y<h)
    idx=torch.arange(3,device=pts.device)[:,None]
    p=depth[idx,y.clamp(0,h-1),x.clamp(0,w-1)]
    legal=c&(p>.01);delta=D-p
    compatible=legal&(delta.abs()<=.005)
    free=legal&(delta<-.005)
    return compatible.sum(0),free.sum(0),legal.sum(0)
def control(w,q,n,v):
    k=int(q.sum());rank=torch.argsort(w,descending=True,stable=True)
    rng=np.random.default_rng(SEED+n*4096+v)
    r=torch.as_tensor(rng.permutation(len(q)),device=w.device)
    a=torch.zeros_like(q);x=torch.zeros_like(q);a[rank[:k]]=True;x[r[:k]]=True
    assert int(a.sum())==k==int(x.sum())
    return a,x
def gate(n,i,w,frac,count,free):
    m=frac[:,0]>=.80;p=frac[:,1]>=.50
    one=(count>=1)&(free==0);two=(count>=2)&(free==0)
    z=m&p&one
    a,b=control(w,z,n,i)
    return dict(Full=torch.zeros_like(m),Cond=torch.ones_like(m),Cond25=w>=.25,
        Mass=m,Plane=p,Merged=m&p,One=one,Two=two,Entry=z,Tight=m&p&two,TopA=a,Random=b)
def maps(n,i,v,o,dev):
    assert i not in rec.INPUTS and v.role=='readout' and len(o.Z)==3
    base=R.render(o.obj,v);cam,g=R.forward(o.obj,v)
    area,median,rgb,row,frac,peak=condition(v,dev,cam,g,base)
    y,x=torch.where(area);d=median[y,x];w=base['alpha'][y,x]
    assert len(frac)==len(x) and (w>0).all() and (w<.5).all()
    pts=unproject(v,y,x,d)
    count,free,legal=support(pts,o.K,o.E,o.Z)
    choices=gate(n,i,w,frac,count,free)
    assert tuple(choices)==ARMS
    assert not torch.any(choices['Tight']&~choices['Entry'])
    assert not torch.any(choices['Entry']&~choices['One'])
    assert not (base['id'][area]>=0).any()
    row.update({k:R.digest(z) for k,z in base.items()})
    row.update(feature=R.digest(torch.column_stack((w,frac,peak))),support=R.digest(torch.column_stack((count,free,legal))),
        votes=R.digest(torch.stack(list(choices.values()))),readcolor=R.digest(rgb[area]))
    row.update({k:int(z.sum()) for k,z in choices.items()})
    return row,(base,median,rgb,area,choices)
def render(payload):
    base,median,rgb,area,choices=payload
    for key,y in choices.items():
        idx=torch.zeros_like(area);idx[area]=y
        yield key,idx,torch.where(idx,median,base['z']),torch.where(idx[:,:,None],rgb,base['rgb'])
def device(t,n):
    return O.Device(root(t)/'cuda'/f'scan{n}',KERNEL,('collect','confidence'))
def request(n,t,group,src,engine):
    return dict(tag=t,scan=n,group=group,model=src.info,ptx=engine.sha,arms=list(ARMS),seed=SEED,cameras=Q.cam.HASHES[n][0],
        **R.meta(__file__,C.__file__,A.__file__,Q.__file__,F.__file__,O.__file__))
@torch.no_grad()
def freeze(n,t,group):
    x=source(n,group);vs=camera(n,group);eng=device(t,n)
    d=root(t)/'freeze'/f'scan{n}';req=request(n,t,group,x,eng)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    rows=[]
    for i,v in vs.items():
        s,packed=maps(n,i,v,x,eng)
        assert s['Entry']==s['TopA']==s['Random']
        rows.append(dict(scan=n,camera=i,**s));del packed
    assert len(rows)==25
    rec.table(d/'sealed.csv',rows);rec.seal(d,req,[d/'request.json',d/'sealed.csv']);rec.verify(d,req)
    print('SUPPORT_FREEZE',n,*[sum(v[k] for v in rows) for k in ('Cond','Cond25','Entry','Tight')],flush=True)
def seal(t,group):
    proof={};allviews=[]
    for n in SUBSETS[group]:
        d=root(t)/'freeze'/f'scan{n}';a=rec.verify(d)['request']
        assert a['tag']==t and a['scan']==n and a['group']==group and tuple(a['arms'])==ARMS
        for f,h in a['code'].items():rec.match(Path(__file__).parent/f,h)
        proof[str(n)]=rec.sha(d/'verified.json')
        rows=A.table(d/'sealed.csv');assert len(rows)==25
        assert all(r['Entry']==r['Random']==r['TopA'] for r in rows)
        allviews+=rows
    q=dict(tag=t,group=group,pins=proof,arms=list(ARMS),**R.meta(__file__,C.__file__,O.__file__))
    p=root(t)/'sealed';rec.table(p/'all.csv',allviews);rec.seal(p,q,[p/'all.csv']);rec.verify(p,q)
    print('SUPPORT_LOCK',rec.sha(p/'verified.json'),flush=True)
def test():
    k=np.tile(np.eye(3)[None],(3,1,1))
    e=np.tile(np.eye(4)[None],(3,1,1));z=np.ones((3,8,8));z[2,1,2]=1.010
    p=torch.tensor([[2.,1.,1.],[4.,1.,1.],[0.,0.,.984],[0.,0.,1.021],[25.,0.,1.]],dtype=torch.float64)
    a,b,c=support(p,k,e,z);assert a.tolist()==[2,3,0,0,0] and b.tolist()==[1,0,3,0,0]
    assert c.tolist()==[3,3,3,3,0]
    pix=NS(k=k[0],e=e[0]);X=unproject(pix,torch.tensor([1,1]),torch.tensor([2,4]),p[:2,2])
    assert torch.equal(X,p[:2])
    rng=np.random.default_rng(SEED);k0=np.array([[430.,0.,252.],[0.,429.,220.],[0.,0.,1.]])
    e0=np.eye(4)
    rot,_=np.linalg.qr(rng.normal(size=(3,3)));e0[:3,:3]=rot;e0[:3,3]=rng.normal(size=3)
    zz=rng.uniform(.3,3.,(63,));yx=rng.integers(0,420,size=(63,2))
    px=NS(k=k0,e=e0)
    pts=unproject(px,torch.tensor(yx[:,0]),torch.tensor(yx[:,1]),torch.tensor(zz)).numpy()
    uv,depth=P.project(pts,k0,e0);np.testing.assert_allclose(uv,yx[:,::-1],atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(depth,zz,atol=1.e-10,rtol=0.)
    for sz in (0,1,97):
        vals=torch.linspace(.08,.45,sz);f=torch.ones((sz,2));cnt=torch.ones(sz);free=torch.zeros(sz)
        f[::2,0]=.79;f[1::3,1]=.4
        out=gate(24,3,vals,f,cnt,free);assert tuple(out)==ARMS
        assert not out['Tight'].any() and torch.equal(out['Entry'],out['Merged'])
        assert torch.equal(out['TopA'],vals>=vals[len(vals)-int(out['Entry'].sum())]) if int(out['Entry'].sum()) else not out['TopA'].any()
    print('SUPPORT_UNIT_OK',len(KERNEL),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['test','freeze','lock'])
    p.add_argument('--tag',default='proof1');p.add_argument('--group',choices=SUBSETS,default='dev')
    p.add_argument('--scan',nargs='+',type=int,choices=DEV+TRANSFER);a=p.parse_args()
    assert __debug__ and a.tag.isalnum() and set(a.scan or [])<=set(SUBSETS[a.group])
    if a.stage=='test':test()
    elif a.stage=='lock':seal(a.tag,a.group)
    else:
        R.setup()
        for n in a.scan or SUBSETS[a.group]:freeze(n,a.tag,a.group);gc.collect();torch.cuda.empty_cache()
