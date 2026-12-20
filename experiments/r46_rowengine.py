"""K full-frame SH3, direct 3-source fitting, deployment and grid.
The angular records are read and shaded without dense SH3 reconstruction.
"""
from . import r46_sparseop as Rows
from . import r46_singlesh as core,r46_kernel as K,r46_directcuda as U
from .r46_singlesh import torch,np,rec,sh,A,k,light,Path,patch
from contextlib import contextmanager,ExitStack
from types import SimpleNamespace as NS
from .r46_kernel import Z
BASE=core.identity
FORMAT="K-native-SH3/3-views/centered-differences/v1"
PRODUCT=('field.json','geometry.npz','angles.bin')
def identity():
    d=BASE()
    d.update(geometry_solver=d['solver'],solver=rec.sha(Path(__file__)),kernel=rec.sha(Path(K.__file__)),
        row_operator=rec.sha(Path(Rows.__file__)),row_kernel=rec.sha(Rows.place()[0]/"verified.json"),shading=rec.sha(Path(U.__file__)),codec=rec.sha(Path(Z.__file__)),representation=FORMAT)
    return d
def forbidden(*args,**kw):raise AssertionError("Dense SH3 coefficient path used")
@contextmanager
def strict():
    with ExitStack() as stack:
        for mod,key in ((sh,'design'),(K.la,'prepare'),(K.la,'recover'),(Z,'choose'),(Z,'decode'),(K.opt,'run')):
            stack.enter_context(patch.object(mod,key,forbidden))
        yield
def centres(S,xyz):
    c=torch.stack([m['cam'].raster_settings.campos for m in S[0][:3]]).contiguous()
    d=Z.directions(xyz,c)
    assert len(S[0])==6 and all(torch.equal(m['d'],d[:,i%3]) for i,m in enumerate(S[0]))
    return c
def op(m,x,grad):
    z=m["cache"]
    return z.apply(1,x.contiguous(),m["y"]).float() if grad else z.apply(0,x.contiguous())
def cache(bank,m,lib):
    X=m["base"][0];h=X.new_zeros(len(X));bar=torch.zeros_like(X);views=[];ad=0.;cost=0
    for label in ("full","std"):
        for cam,y in bank[label]:
            op=light.query(cam,m)
            w=(672*504)/(y.shape[0]*y.shape[1]*2.)
            v=dict(cam=cam,y=y.contiguous(),op=op,d=light.direction(cam,X),weight=w)
            x=op[3].contiguous()
            z=Rows.Rows(lib,v,x)
            a=z.apply(3)
            mass=z.alpha.double().sum()
            gap=float((a[:,0].sum()-mass).abs()/mass)
            assert gap<1.e-6 and torch.isfinite(a).all() and a.min()>=0.
            rhs=(z.original-v["y"]).contiguous()
            g=z.apply(2,None,rhs)
            dot=float(((z.original.double()*rhs).sum()-(g*x).sum()).abs()/(z.original.double().norm()*rhs.double().norm()).clamp_min(1.))
            ad=max(ad,dot)
            assert dot<1.e-6 and float((z.apply(0,x)-z.original).abs().max())<1.e-6
            del z.original,z.alpha,x,rhs,g
            v.update(cache=z,v=a[:,0].float()*w);del a
            h+=v["v"];bar+=v["v"][:,None]*v["d"];cost+=z.bytes
            views.append(v)
    return (views,h,bar/h[:,None].clamp_min(1.e-12),ad),cost

def appearance(views,M,c0,callback):
    lib=Rows.load()
    S,cost=cache(views,M,lib)
    assert [tuple(a['y'].shape) for a in S[0]]==[(1200,1600,3)]*3+[(504,672,3)]*3
    src=centres(S,M['base'][0])
    callback('appearance_input')
    payload,h,y,diag=K.solve(S,c0,op)
    diag["cache_bytes"]=cost
    assert len(h)==6 and h[-1]['step']==diag['step']==24 and diag['angle']==3 and len(y)==36
    callback('colour')
    return (payload,src),h,y,diag
def package(d,geo,payload,c):
    assert set(geo)==set(sh.GEOMETRY)
    g=sh.geo_digest(geo);n=len(geo['xyz'])
    assert n==len(payload['code']) and c.shape==(3,3)
    with rec.produce(d/'angles.bin') as f:b=K.store(f,payload,c,g)
    with rec.produce(d/'geometry.npz') as f:
        np.savez(f,**{x:sh.numpy(geo[x]) for x in sh.GEOMETRY})
    v=dict(format=FORMAT,count=n,degree=3,geometry=g,stat=b,
        files={k:rec.sha(d/k) for k in PRODUCT[1:]},camera=A.hash_tensor(c))
    assert b['literal']==0 and b['size']==(d/'angles.bin').stat().st_size
    rec.put(d/'field.json',v)
    return dict(count=n,nbytes=sum((d/x).stat().st_size for x in PRODUCT),geometry=g,degree=3,
        sha=rec.sha(d/'field.json'),representation=FORMAT,angular=b['size'],files=v['files'])
def arrays(d,pin=None):
    p=rec.checked(d/'field.json');q=rec.read(p,pin) if pin else rec.read(p)
    assert q['format']==FORMAT and q['degree']==3 and q['stat']['literal']==0
    assert set(q['files'])==set(PRODUCT[1:])
    for x,h in q['files'].items():rec.match(d/x,h)
    with np.load(d/'geometry.npz',allow_pickle=False) as f:geo=dict(f)
    assert set(sh.GEOMETRY)==set(geo) and q['geometry']==sh.geo_digest(geo)
    n=q['count']
    for a,tail in sh.GEOMETRY.items():
        x=geo[a];assert x.shape==(n,*tail) and x.dtype==np.float32 and np.isfinite(x).all()
    assert geo['axis'].min()>=0 and geo['axis'].max()<=np.float32(.86)
    assert geo['scale'].min()>0 and q['stat']['size']==(d/'angles.bin').stat().st_size
    return geo,q
def fetched(d,pin=None):
    geo,q=arrays(d,pin);x=sh.tensors(geo)
    args=U.stream(d/'angles.bin',q['count'],q['geometry'])
    assert A.hash_tensor(args[3])==q['camera']
    return NS(geo=x,params=args,run=U.runner(U.load(),x['xyz'],args),manifest=q)
def rays(obj,K0,E,h,w):
    e=np.asarray(E,dtype=np.float64)
    c=torch.as_tensor(-e[:3,3]@e[:3,:3],device=obj.geo['xyz'].device,dtype=torch.float32).contiguous()
    col=obj.run(c)
    item=dict(obj.geo,color=col,origin=col.new_empty((len(col),0)),coeff=col.new_empty((len(col),0,3)))
    return sh.rays(item,K0,E,h,w)
def replay(field,x,src):
    dc,bank,offset,c=field.params
    assert torch.equal(x['dc'],dc) and torch.equal(c,src)
    bits=offset.long()&0xffffffff
    assert torch.equal((bits>>24).byte(),x['code'])
    for key in (3,5,6,7):
        ids=torch.where(x['code']==key)[0];r=Z.size(key,3)
        for j in range(r):assert torch.equal(bank[(bits[ids]&0xffffff)+j],x['coef'][ids,j])
    return True
def export(d,M,photo,w):
    X,Q,U0=M['base'][:3]
    geo=dict(xyz=X,quat=Q,scale=U0,reference=M['reference'],axis=M['a'].T.contiguous())
    payload,c=photo
    state=package(d,geo,payload,c)
    assert state['count']==1016064 and state['nbytes']<state['count']*110
    val=fetched(d,state['sha'])
    assert all(torch.equal(val.geo[x],v) for x,v in geo.items()) and replay(val,payload,c)
    check=[];old=NS(geo=geo,run=val.run)
    for j,(cam,e) in enumerate(zip(w['K'],w['E'])):
        y=rays(old,cam,e,504,672);z=rays(val,cam,e,504,672)
        assert all(torch.equal(v,z[x]) and torch.isfinite(v).all() for x,v in y.items())
        check.append(dict(camera=j,rgb=A.hash_tensor(y['rgb']),z=A.hash_tensor(y['z']),alpha=A.hash_tensor(y['alpha'])))
    return state,check
def grid(d,w):
    model=fetched(d)
    z=[]
    for i,(cam,e) in enumerate(zip(w['K'],w['E'])):
        k.io.npz_atomic(d/f'camera{i}.npz',K=cam,w2c=e,hw=np.array([504,672]))
        z.append(sh.numpy(rays(model,cam,e,504,672)['z']))
    Z0=np.stack(z)
    assert Z0.shape==(3,504,672) and np.isfinite(Z0).all()
    k.io.npz_atomic(d/'median.npz',z=Z0,K=w['K'],E=w['E'])
    return k.write_mesh(d/'surface.ply',k.grid(w,Z0))
@contextmanager
def trajectory(callback):
    # Reuse 46H's actual K geometry and risk code intact. Activation is scoped
    # to one process. No changes to the frozen launcher or historical modes.
    with strict(),patch.object(core,'identity',identity),patch.object(core,'appearance',appearance),patch.object(core,'export',export):
        with core.trajectory(callback):yield
def points():
    return patch.object(k,'export',grid)
