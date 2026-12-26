"""R52 predetermined objective panels. Black stays black. Missing geometry stays missing.
No completion, recoloring, or display-driven camera choice. All arrays in metres.
"""
from r52_seal import *
import r52_views as V
import r52_draw as W
import numpy as np,cv2,torch,gc
import open3d as o
from types import SimpleNamespace
DIR=O/'visual'
THIS=sha(Path(__file__))
def array(x):return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def image(d,label,rgb):
    x=np.ascontiguousarray(rgb)
    assert x.dtype==np.uint8 and x.ndim==3
    ok,bytes0=cv2.imencode('.png',x[:,:,::-1]);assert ok
    with R.produce(d/(label+'.png')) as f:f.write(bytes0.tobytes())
def asrgb(x):return np.rint(array(x).clip(0.,1.)*255.).astype(np.uint8)
def color(x,good,a,b,palette=cv2.COLORMAP_TURBO):
    out=np.where(good,x,a)
    val=np.rint(np.clip((out-a)/max(b-a,1.e-8),0,1)*255.).astype(np.uint8)
    img=cv2.applyColorMap(val,palette)[:,:,::-1].copy()
    img[~good]=0
    return img
def layers(launch,h,w,n,m=False):
    # Capture the actual sorted surfel buffers. No median/expected-depth substitution.
    from diff_surfel_rasterization import _C
    from experiments.r42_serve import extract
    import r51_layers as L
    old=_C.rasterize_gaussians;cache=[]
    def observe(*a,**kw):
        out=old(*a,**kw);cache.append(out);return out
    with patch.object(_C,'rasterize_gaussians',observe):r=launch()
    assert len(cache)==1
    size,_,maps,_,gb,bb,ib=cache[0]
    if not size:
        assert not r['alpha'].any()
        return r,np.zeros((h,w),'f4'),dict(events=0,mismatch=0,empty=True)
    viewof=lambda t,z:dict(L.O.views_of(t,z))
    fp,si=torch.float32,torch.int32
    geom=viewof(gb,[('depth',n,4,fp),('skip',3*n,1,None),('radii',n,4,si),('center',2*n,4,fp),('plane',9*n,4,fp),('rgba',4*n,4,fp)])
    order=viewof(bb,[('list',size,4,si)])['list']
    tiles=((h+15)//16)*((w+15)//16)
    ranges=viewof(ib,[('acc',h*w*3,4,fp),('n',h*w*2,4,si),('bins',2*tiles,4,si)])['bins']
    assert order.min()>=0 and order.max()<n and ranges.min()>=0 and ranges.max()==size
    ids=extract(cache[0],h,w,n,r['z'],r['alpha'])
    if 'id' in r:assert torch.equal(ids,r['id'])
    else:r['id']=ids
    engine=device(m)
    buf=(ranges,order,geom['plane'],geom['center'],geom['rgba'])
    first=[];mismatch=count=0
    for ix in torch.arange(h*w,device='cuda').split(65536):
        b=L.stream(engine,ix,r,buf)
        first.append(array(b['trace'][:,3]).copy())
        count+=len(b['table']);mismatch+=int(b['disagree'].sum())
        del b
    return r,np.concatenate(first).reshape(h,w)*.001,dict(events=count,mismatch=mismatch,empty=False)
@lru_cache(None)
def device(m):
    import r51_layers as L
    if not m:return L.engine()
    # MAtCha can exceed K5's .86 opacity cap; relax only the enumeration prefilter to one.
    prog=L.PROGRAM.replace('if(.86f*h<1.f/255.f)','if(1.f*h<1.f/255.f)')
    assert prog!=L.PROGRAM
    return L.O.Device(J/'temp51'/('vis52-'+THIS[:14]),prog,('layers','nearest_layer'))
def geometry(p):
    g=o.io.read_triangle_mesh(str(p))
    assert len(g.triangles) and np.isfinite(np.asarray(g.vertices)).all()
    rc=o.t.geometry.RaycastingScene(nthreads=2)
    rc.add_triangles(o.t.geometry.TriangleMesh.from_legacy(g))
    return rc
def mesh_z(rc,k,e,h,w):
    y,x=np.indices((h,w))
    ray=np.stack((x,y,np.ones_like(x)),axis=-1)@np.linalg.inv(k).T@e[:3,:3]
    c=-e[:3,3]@e[:3,:3]
    queries=np.concatenate((np.broadcast_to(c,(h,w,3)),ray),axis=-1).astype('f4')
    out=rc.cast_rays(o.core.Tensor.from_numpy(queries),nthreads=2)['t_hit'].numpy()
    return np.where(np.isfinite(out)&(out>0),out,0.).copy()
def frame(dst,spec,ref,gt,r,first,mz,scale,info):
    h,w=gt.shape
    z=array(r['z']).astype('f4')/scale
    a=array(r['alpha']).astype('f4')
    raw=asrgb(r['rgb']);reference=asrgb(ref)
    mask=np.isfinite(gt)&(gt>0)
    assert z.shape==a.shape==mz.shape==gt.shape and raw.shape==(h,w,3)
    if first is not None: first=first.astype('f4')/scale
    else: first=np.zeros_like(z)
    valid=z>0;mesh=mz/scale
    assert all(np.isfinite(x).all() for x in (z,a,mesh,first))
    cutoff=.02 if spec['dataset']=='DTU' else .20
    # One range per camera, determined from the reference, for all methods and depth maps.
    low,high=np.percentile(gt[mask],[1.,99.]) if mask.any() else (0.,1.)
    low=float(low);high=max(float(high),low+1.e-6)
    err=np.where(valid&mask,z-gt,0.)
    bgr=np.zeros_like(raw);mag=np.minimum(np.abs(err)/cutoff,1.)
    bgr[:,:,0]=np.where(err>=0,255,255*(1.-mag))
    bgr[:,:,1]=255*(1.-mag)
    bgr[:,:,2]=np.where(err<0,255,255*(1.-mag))
    bgr[~mask]=[38,38,38];bgr[mask&~valid]=[0,0,0]
    maps=dict(reference=reference,rgb=raw,truth=color(gt,mask,low,high),depth=color(z,valid,low,high),
        first=color(first,first>0,low,high),coverage=np.repeat(np.rint(255*a.clip(0,1)).astype('u1')[:,:,None],3,axis=2),
        error=bgr,mesh=color(mesh,mesh>0,low,high))
    out=dict(spec=spec,scale_normalized_per_metre=float(scale),min_m=low,max_m=high,signed_clip_m=cutoff,
        missing=int((mask&~valid).sum()),valid=int(mask.sum()),audit=info,
        note='Top row ref / RGB / alpha / signed depth error. Bottom row reference depth / rendered depth / first contributing layer if available / mesh. Hole black. No truth dark gray. Red far, blue near. All fixed cameras. Raw z, reference, first, mesh in metres.')
    R.put(dst/'display.json',out)
    for n,x in maps.items():image(dst,n,x)
    sheet=np.vstack((np.hstack([maps[x] for x in ('reference','rgb','coverage','error')]),np.hstack([maps[x] for x in ('truth','depth','first','mesh')])))
    sh=min(600,w);image(dst,'panel',cv2.resize(sheet,(sh*4,round(2*h*sh/w)),interpolation=cv2.INTER_AREA))
    with R.produce(dst/'depths.npz') as f:
        np.savez_compressed(f,reference=gt.astype('f4'),z=z,alpha=a,first=first,mesh=mesh.astype('f4'))
    paths=[dst/(n+'.png') for n in list(maps)+['panel']]+[dst/'depths.npz',dst/'display.json']
    R.seal(dst,spec,paths,first_available=info.get('observable',True))
    R.verify(dst,spec)
    print('FRAME52',dst.parent.parent.name,dst.parent.name,dst.name,info.get('mismatch','NA'),flush=True)
def inputs(dst,paths,pin):
    req=dict(code=THIS,gate=gate()[1],source=pin)
    if (dst/'verified.json').exists():R.verify(dst,req);return
    files=[]
    for j,(path,h) in enumerate(paths):
        f=dst/f'{j}.png'
        x=cv2.imread(str(match(path,h)),cv2.IMREAD_COLOR);assert x is not None
        image(dst,str(j),x[:,:,::-1])
        files.append(f)
    assert len(files)==3
    R.seal(dst,req,files)
@torch.no_grad()
def dtu(name,scans):
    A=V.start(name)
    for n in scans:
        if not V.tags(n,name):continue
        sub=DIR/'DTU'/f'scan{n}'
        if name=='native':
            src=read(K.SRC/f'scan{n}.json',Z.Q['manifest'][str(n)])
            inputs(sub/'inputs',[(Path(x['file']),x['sha256']) for x in src['photos']],Z.Q['manifest'][str(n)])
            d=Z.SRC/'handoff/inputs'
            c=read(d/f'scan{n}.checks.json')
            u=read(d/f'scan{n}.json',c['manifest'])
            inputs(sub/'centered',[(Path(x['file']),x['sha256']) for x in u['photos']],c['manifest'])
        bank,proof=V.bank(n)
        for t in V.tags(n,name):
            p,m=get(n,t);f,rec=get(n,t,'fields')
            rc=geometry(p);renderer,obj=V.prediction(n,t,A)
            for v,kv,ex,im,y,areas in bank:
                if v not in (1,23):continue
                req=dict(dataset='DTU',code=THIS,scan=n,tag=t,camera=v,gate=gate()[1],mesh=m['sha'],model=rec['sha'],truth=proof[str(v)])
                dst=sub/t/f'v{v}'
                if (dst/'verified.json').exists():R.verify(dst,req);continue
                if name=='dp':
                    r=renderer(v,kv,ex);first=None
                    info=dict(observable=False,note='DPP plane output. First contributing surfel not provided. Panel cell intentionally empty.')
                else:
                    points=1016064 if name=='native' else obj[-1]
                    r,first,info=layers(lambda:renderer(v,kv,ex),1200,1600,points,name=='other')
                frame(dst,req,im,array(y).astype('f4')*.001,r,first,mesh_z(rc,kv,ex,1200,1600),1.,info)
                del r
            del obj,renderer,rc
        del bank;gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def external(scenes):
    import r52_external as U
    U.KX.init();U.KX.k.precise();U.KX.k.reset39()
    from experiments import r46_rowengine as M
    for s in scenes:
        req,trip,kv,ex,q,pose=U.verify_scene(s)
        unit=req['unit'];sub=DIR/'ETH3D'/s
        x=U.I.here(s);z=read(x/'unit.json')
        inputs(sub/'inputs',[(Path(p['file']),p['sha256']) for p in z['photos']],sha(x/'verified.json'))
        fixed=[3,len(req['names'])-1]
        with U.P.safe_cache(s):
            values={j:U.prepare(s,j,req,q) for j in fixed}
        for tag in Z.ETH:
            src=ETH/s/tag;v=R.verify(src);rc=geometry(src/'surface.ply')
            obj=M.fetched(src,v['field']['sha'])
            for j in fixed:
                gt,ref,_,audit=values[j]
                spec=dict(dataset='ETH3D',code=THIS,scene=s,tag=tag,camera=j,gate=gate()[1],
                         model=v['field']['sha'],mesh=v['mesh']['sha'],truth=audit)
                dst=sub/tag/f'v{j}'
                if (dst/'verified.json').is_file():R.verify(dst,spec);continue
                r,first,info=layers(lambda:M.rays(obj,kv[j],ex[j],504,672),504,672,1016064)
                frame(dst,spec,ref,gt,r,first,mesh_z(rc,kv[j],ex[j],504,672),unit,info)
                del r
            del rc,obj
        del values;gc.collect();torch.cuda.empty_cache()
def collect():
    rows=[];sources={}
    for system,scenes in [('DTU',ALL),('ETH3D',Z.NAMES)]:
        for n in scenes:
            isd=system=='DTU';root=DIR/system/(f'scan{n}' if isd else n)
            for k0 in (['inputs','centered'] if isd else ['inputs']):
                d=root/k0
                assert R.verify(d)['request']['gate']==gate()[1]
                sources[str(d.relative_to(DIR))]=sha(d/'verified.json')
            tags=[t for t in Z.METHODS if n in L.COMPARE or t.startswith('K5')] if isd else Z.ETH
            views=[1,23] if isd else [3,Z.CAM['manifest'][n]['all']-1]
            for tag in tags:
                for v in views:
                    d=root/tag/f'v{v}';q=R.verify(d);req=q['request']
                    assert req['gate']==gate()[1] and req['tag']==tag and req['camera']==v
                    rows.append(dict(dataset=system,scene=n,tag=tag,camera=v,first=q['first_available'],path=str(d.relative_to(J)),sha=sha(d/'verified.json')))
    assert len(rows)==108 and len(sources)==36
    R.table(DIR/'index.csv',rows)
    R.put(DIR/'index.json',dict(rows=rows,inputs=sources,gate=gate()[1],program=THIS))
    print('VIS52',len(rows),len(sources),sha(DIR/'index.json'),flush=True)
if __name__=='__main__':
    gate()
    if sys.argv[1]=='collect':collect()
    elif sys.argv[1]=='external':external(sys.argv[2:] or Z.NAMES)
    else:
        assert sys.argv[1] in ('native','other','dp')
        dtu(sys.argv[1],[int(n) for n in sys.argv[2:]] or ALL)
