"""44F10. A three-camera occlusion volume tied to both full-frame image-based parents.
The four side cameras supply matrices only. No side samples, labels or test views.
"""
from . import r44_air as O,r44_realcap as D,r44_fdonor as T
from .r44_air import W,rec,L,B,R,P,sh,rk,f,torch,np,argparse,SimpleNamespace,gc,IDS
from scipy.spatial import cKDTree
from pathlib import Path
DEV=D.DEV
PIN='9e831957a78106f04b4ed4e8225b6b1d5568036694f821d438ab3998ec9b56b2'
DEPTH=np.arange(8,321,4,dtype='i4')
GROUPS=('Legacy','Coarse','Dense','Long','Nearby')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-open'/t)
def folder(t,n):
    assert n in DEV
    return root(t)/f'scan{n}'
def spec(t,n):
    return dict(tag=t,scan=n,parent=PIN,profile=D.X.NATIVE,legacy=T.PIN,
        poses=P.CAMPIN,ids=list(IDS),step=3,depth=DEPTH.tolist(),minimum=6,
        **R.meta(__file__,D.__file__,D.X.__file__,T.__file__,O.__file__,f.__file__,P.__file__,W.__file__,B.__file__))
def sensor(x):
    views=[v for v in x.actual if v.key.startswith('sensor-')]
    assert [v.source for v in views]==[22,25,28]
    return views,[R.render(x.obj,v) for v in views]
def sideviews(n):
    k,e=P.cams(n,IDS);assert IDS==(46,42,47,43)
    return [R.P.View('side',a,u,1200,1600,'readout',-1) for a,u in zip(k,e)]
def depthmap(ctx,b,v):
    cam,g=R.forward(ctx.X.obj,v)
    w=B.weights(b,v,('Local',))['Local']
    return B.render(v,cam,B.combine(g,b,w))['z'].contiguous()
def available(v,xyz,z):
    p,d=B.query.uvw35(xyz,v.k,v.e);a,b=(p+.5).floor().long().T
    inside=(d>.2)&(a>=0)&(a<v.width)&(b>=0)&(b<v.height)
    dep=z[b.clamp(0,v.height-1),a.clamp(0,v.width-1)]
    empty=inside&(dep<=.01)
    valid=empty|(inside&(d+.005<=dep))
    code=(b//4)*(v.width//4)+a//4
    return valid,empty,torch.where(valid,code,-1)
def sample(ctx,part,parents):
    views,s=sensor(ctx.X);centre=views[1]
    ss=[B.move(part[h].copy()) for h in ('stable2','stable3')]
    sides=sideviews(ctx.n)
    aux=[[depthmap(ctx,b,v) for v in sides] for b in parents]
    r,c=np.mgrid[3:1199:3,3:1599:3];z=sh.numpy(s[1]['z'])[r,c];good=z>.2
    uv=np.column_stack([c[good],r[good]]).astype('i4');base=z[good].astype('f8')
    short=(uv%6==3).all(1);inds=np.arange(len(uv),dtype='i4')
    assert len(uv)>0 and np.isfinite(base).all()
    seen=np.zeros((3,3),'i8');records=[]
    for start in range(0,len(inds),3072):
        sub=inds[start:start+3072];ray=np.repeat(sub,len(DEPTH));mm=np.tile(DEPTH,len(sub))
        d=base[ray]+mm*.001
        xyz=R.P.unproject(uv[ray],d,centre.k,centre.e).astype('f4')
        if start==0:
            q,depth=R.P.project(xyz,centre.k,centre.e)
            assert abs(q-uv[ray]).max()<.01 and abs(depth-d).max()<.000003
        bins=np.stack([short[ray]&(mm<=128),mm<=128,np.ones(len(mm),bool)],1)
        seen[:,0]+=bins.sum(0)
        a=B.move(xyz);flags=[]
        for v,y in zip(views,s):
            u,rho=B.query.uvw35(a,v.k,v.e)
            flags.append(f.front(u,rho,y,*ss)[0])
        strength=torch.stack(flags,1)
        valid=torch.where(strength.amin(1)>=6)[0];idx=sh.numpy(valid)
        seen[:,1]+=bins[idx].sum(0)
        a=a[valid];codes=[];pair=[]
        for scan in aux:
            cells=torch.stack([available(v,a,w)[-1] for v,w in zip(sides,scan)],1)
            ok=(cells[:,:2]>=0)&(cells[:,2:]>=0)
            pair.append(ok);codes.append(torch.where(ok,cells[:,:2],-1))
        pick=torch.where(pair[0].any(1))[0];loc=idx[sh.numpy(pick)]
        seen[:,2]+=bins[loc].sum(0)
        ids=sh.numpy(torch.stack(codes,1)[pick]).astype('i4')
        records.append(dict(x=xyz[loc],ray=ray[loc],mm=mm[loc].astype('i2'),coarse=bins[loc,0],
             side=ids,front=sh.numpy(strength[valid[pick]])))
    p={x:np.concatenate([r[x] for r in records]) for x in records[0]}
    assert len(p['ray'])==seen[-1,-1] and (p['front']>=6).all()
    print('GRID_F10',ctx.n,*seen[-1],flush=True)
    return p,seen,uv,base
def expose(ctx,parents,p):
    views=ctx.X.virtual;assert len(views)==72
    m=len(p['x']);out=np.zeros((2,m,9),'u1')
    if not m:return out
    pts=B.move(p['x'])
    for k,b in enumerate(parents):
        for j,v in enumerate(views):
            z=depthmap(ctx,b,v)
            hit=torch.cat([available(v,x,z)[1] for x in pts.split(200000)])
            out[k,:,j//8]|=sh.numpy(hit).astype('u1')<<(j%8)
        print('ROOM_F10',ctx.n,k,int((np.unpackbits(out[k],axis=1).sum(1)>=2).sum()),flush=True)
    return out
@torch.no_grad()
def write(t,n):
    p=folder(t,n);req=spec(t,n)
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);start=R.now();torch.cuda.reset_peak_memory_stats()
    x,part,pin=D.parent(n);ctx=SimpleNamespace(n=n,X=x,dev=W.aperture.engine(n,t),stable=part['stable2'],pin=pin)
    reg=D.book('fullcap1',PIN);parents=[D.load(n,h,reg,ctx) for h in ('Low','Mid')]
    old=T.region(n,T.BALLS,T.PIN)['xyz'].astype('f8');assert old.shape==(24,3)
    a,breakdown,uv,base=sample(ctx,part,parents)
    gaps=expose(ctx,parents,a);vis=np.unpackbits(gaps,axis=2).sum(2)
    sel=vis[0]>=2;packed={h:q[sel] for h,q in a.items()}
    both=(packed['side']>=0).all(1)
    both=both.any(1)&(vis[1,sel]>=2)
    stable=sh.numpy(x.obj['xyz'])[ctx.stable].astype('f8')
    assert stable.ndim==2 and len(stable)>0
    dist=cKDTree(stable).query(packed['x'].astype('f8'),workers=2,distance_upper_bound=.021)[0]*1000.
    near=both&(dist>5.)&(dist<=20.)
    packed.update(distance=np.minimum(dist,21.),both=both,near=near,legacy=old,
        counts=breakdown,uv=uv,base=base,room=gaps[:,sel],total=np.array([len(stable)]))
    path=p/'probes.npz';rk.pack(path,**packed)
    ident=L.digest(packed);assert ident==L.digest(rk.arr(path))
    rows=[]
    for j,mask in enumerate([packed['coarse'],packed['mm']<=128,np.ones(len(near),bool)]):
        rows.append(dict(scan=n,domain=GROUPS[1+j],rays=int(len(np.unique(packed['ray'][mask]))),
           queried=int(breakdown[j,0]),strict=int(breakdown[j,1]),side=int(breakdown[j,2]),
           clear=int(mask.sum()),common=int((both&mask).sum()),adjacent=int((near&mask).sum())))
    rec.table(p/'coverage.csv',rows);files=[p/'request.json',path,p/'coverage.csv']
    rec.seal(p,req,files,digest=ident,elapsed=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(p,req);print('CANDIDATE_F10',n,int(sel.sum()),int(both.sum()),int(near.sum()),flush=True)
def lock(t):
    pins={}
    for n in DEV:
        d=folder(t,n);rec.verify(d,spec(t,n));pins[str(n)]=rec.sha(d/'verified.json')
    q=dict(tag=t,baseline=PIN,pins=pins,**R.meta(__file__))
    p=root(t)/'frozen'
    rec.put(p/'request.json',q);rec.seal(p,q,[p/'request.json']);rec.verify(p,q)
    print('OPEN_LOCK',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='space1')
    a=p.parse_args();assert __debug__;R.setup();R.renderer.check_id()
    for n in DEV:write(a.tag,n);gc.collect();torch.cuda.empty_cache()
    lock(a.tag)
