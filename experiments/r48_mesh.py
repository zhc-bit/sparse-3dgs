"""Shoot independent integer-centre rays at sealed meshes in metres.
Readout colour is a separate diagnostic. Use each vertex's native source RGB
by recovering the exact used pixel order, with no access to target photos.
"""
from r48_depth import *
import r48_depth as D
from experiments import r7_mesh as grid
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
import open3d as o
SELF=Path(__file__).resolve()
def build(d,w):
    z=load(d/'median.npz')
    a=o.io.read_triangle_mesh(str(d/'surface.ply'))
    X=np.asarray(a.vertices);F=np.asarray(a.triangles)
    assert z['z'].shape==(3,504,672) and w['rgb'].shape==(3,504,672,3)
    assert all(np.array_equal(z[t],w[t]) for t in ('K','E'))
    x,f=grid.merge(k.grid(w,z['z']))
    assert np.array_equal(X,x) and np.array_equal(F,f)
    # The same exported grid routine applied to RGB returns used colours, in mesh order.
    rgb0=w['rgb'];ii=iter(rgb0)
    with patch.object(grid,'points',lambda v,z:next(ii).reshape(-1,3)):
        rgb,g=grid.merge(k.grid(w,z['z']))
    assert np.array_equal(g,F) and rgb.shape==X.shape
    assert rgb.min()>=0 and rgb.max()>1 and rgb.max()<=255
    s=o.t.geometry.RaycastingScene(nthreads=4)
    s.add_triangles(o.t.geometry.TriangleMesh.from_legacy(a))
    return s,torch.as_tensor(F.copy(),device='cuda'),k.T(rgb.copy())/255.
def cast(scene,ray):
    r=scene[0].cast_rays(ray,nthreads=4)
    return [r[key] for key in ('t_hit','primitive_ids','primitive_uvs')]
def unpack(scene,out):
    z,ids,uv=out
    t=torch.as_tensor(z.numpy(),device='cuda');ok=t.isfinite()
    assert torch.all(t[ok]>.01)
    ii=torch.as_tensor(ids.numpy().view(np.int32),device='cuda')[ok]
    assert torch.all(ii>=0) and ii.max()<len(scene[1])
    a,b,c=scene[2][scene[1][ii.long()].long()].unbind(1)
    u,v=torch.as_tensor(uv.numpy(),device='cuda')[ok].unbind(1)
    rgb=torch.zeros((1200,1600,3),device='cuda')
    rgb[ok]=a+(b-a)*u[:,None]+(c-a)*v[:,None]
    return rgb,t,ok
def meshscan(n,pack,req):
    start=time.monotonic()
    base=OUT/'field'/f'scan{n}';R.verify(base)
    d=OUT/'mesh'/f'scan{n}'
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,sig=B.inputs(n)
    bank,proof=E.A.E.bank(n);assert len(bank)==25
    scenes={a:build(pack[a][n][1],w) for a in TAGS}
    print('MESH_START',n,len(scenes),round(time.monotonic()-start,2),flush=True)
    rows=[];pairs=[];photos=[];grid0=torch.arange(1920000,device='cuda')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for it,(v,kv,e,im,y,s) in enumerate(bank):
            valid=y>0;idx=valid.reshape(-1).nonzero().flatten()
            truth=y.reshape(-1)[idx].double()
            c,q=rays(kv,e,grid0)
            x=torch.cat([c.expand_as(q),q],1).float().view(1200,1600,6)
            ray=o.core.Tensor.from_numpy(x.contiguous().cpu().numpy())
            tasks={a:pool.submit(cast,scenes[a],ray) for a in TAGS}
            with np.load(base/f'labels{v}.npz') as z:
                label=k.T(z['label'],torch.uint8)
                assert np.array_equal(z['valid'],np.packbits(valid.cpu().numpy()))
            depths={};rgbs={'truth':im}
            for a in TAGS:
                rgb,t,ok=unpack(scenes[a],tasks.pop(a).result())
                depths[a]=t.reshape(-1)[idx].double()*1000.
                if v in (23,27):rgbs[a]=rgb
                photos+=V.measure(n,a,v,0.,rgb,torch.where(ok,t,0.),ok.float(),im,y,s)
            if v in (23,27):examples(d,n,v,idx,truth,depths,rgbs,label,valid)
            row,tr=reduce(n,v,truth,label,depths,'mesh')
            rows.extend(row);pairs.extend(tr)
            if it==0 or (it+1)%5==0:print('MESH_RAYS',n,v,it+1,round(time.monotonic()-start,2),flush=True)
    for name,vals in [('depth',rows),('transition',pairs),('photo',photos)]:R.table(d/(name+'.csv'),vals)
    R.seal(d,req,B.allfiles(d),front=sig,seconds=time.monotonic()-start)
    R.verify(d,req)
    print('MESH_DONE',n,sha(d/'verified.json'),flush=True)
@torch.no_grad()
def runmesh(group):
    eng.setup();torch.set_num_threads(2);assert group in ('dev','six')
    inputs,pack=data(group)
    for n in sets[group]:
        base=OUT/'field'/f'scan{n}/verified.json'
        while not base.is_file():
            if (J/'logs/48Df.rc').exists():raise RuntimeError('field pending')
            time.sleep(3)
        req=dict(scan=n,program=sha(SELF),field=sha(base),readout=sha(D.HERE),parents=inputs,visibility='first triangle at integer centre',
            diagnostic='unlit barycentric colour from source RGB, black missing',open3d=o.__version__)
        meshscan(n,pack,req)
        gc.collect();torch.cuda.empty_cache()
    R.put(OUT/f'mesh-{group}.json',{str(n):sha(OUT/f'mesh/scan{n}/verified.json') for n in sets[group]})
    print('DONE',group,'mesh',flush=True)
if __name__=='__main__':runmesh(*sys.argv[1:])
