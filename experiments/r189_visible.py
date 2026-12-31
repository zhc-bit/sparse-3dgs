"""Display only. Inspect unmodified Pile triangles at the original camera path.
Use normalized source depths. No source geometry or evaluation artifact is written.
"""
import json, os, sys, argparse, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import r189_video as V
import r189_fragments as F

def support(X, z, K, E):
    import torch as t
    t.backends.cuda.matmul.allow_tf32=False
    A=lambda a:t.as_tensor(a,dtype=t.float32,device='cuda')
    Z=A(z)
    height,width=z.shape[-2:]
    support=[];blocked=[]
    cams=A(K)@A(E)[:,:3,:4]
    for b in range(0,len(X),350000):
        x=A(X[b:b+350000])
        ab=x.new_zeros(len(x),dtype=t.int16)
        bad=ab.clone()
        for i,P in enumerate(cams):
            proj=x@P[:,:3].T+P[:,3]
            d=proj[:,2]
            uv=(proj[:,:2]/d[:,None].clamp_min(.001)).round().long()
            u,v=uv.T
            ok=(d>.01)&(u>=0)&(v>=0)&(u<width)&(v<height)
            q=Z[i,v.clamp(0,height-1),u.clamp(0,width-1)]
            good=ok&(q>.01)
            tol=(.004+.003*d.clamp(.0,2.))
            ab+=good&((q-d).abs()<=tol)
            bad+=good&(q-d>2*tol)
        support.append(ab.cpu().numpy())
        blocked.append(bad.cpu().numpy())
    return np.concatenate(support),np.concatenate(blocked)

def islands(x,f,mask):
    # Use a grid of close surface samples. Retain the largest spatial group.
    import scipy.ndimage as ndi
    take=np.nonzero(mask)[0]
    c=x[f[take]].mean(1)
    ids=np.floor((c-c.min(0))/.0075).astype(np.int32)+1
    dims=tuple(ids.max(0)+2)
    V.need(np.prod(dims)<80000000,'extent')
    grid=np.zeros(dims,bool);grid[tuple(ids.T)]=True
    lab,num=ndi.label(grid,np.ones((3,3,3),bool))
    group=lab[tuple(ids.T)]
    counts=np.bincount(group)
    ans=np.zeros(len(f),bool)
    ans[take]=group==np.argmax(counts)
    return ans

def run(root,scene,tier,movie):
    import open3d as o,cv2
    cv2.setNumThreads(2)
    base=V.path(root,root/'video189'/'v3'/scene)
    meta=json.loads((base/'preview.json').read_bytes())
    src=meta['identity']['source']
    out=V.path(root,root/'video189'/'support1'/scene)
    out.mkdir(exist_ok=True,parents=True)
    for k in ('HOME','TMPDIR','CUDA_CACHE_PATH','TORCH_HOME','MPLCONFIGDIR','XDG_CACHE_HOME'):
        os.environ[k]=str(out)
    params=SimpleNamespace(**meta['identity']['params'])
    mesh=V.path(root,src['mesh'])
    V.need(V.sha(mesh)==src['mesh_sha256'],'mesh')
    sealed=json.loads((mesh.parents[1]/'complete.json').read_bytes())
    med=mesh.parent/'median.npz'
    V.need(V.sha(med)==sealed['files']['Pile/median.npz'],'depth')
    gauge=json.loads((mesh.parents[1]/'inputs.json').read_bytes())['gauge']
    D=np.load(med)
    obj=o.io.read_triangle_mesh(str(mesh))
    x=np.array(obj.vertices)
    f=np.asarray(obj.triangles).copy()
    obj.compute_vertex_normals()
    norms=np.array(obj.vertex_normals,dtype=np.float32)
    del obj
    scale=meta['world_units_per_camera_distance']
    lo,hi=meta['vertical_interval']
    ids=V.keep_faces(x,f,np.array(meta['display_center']),np.array(meta['world_up']),scale,meta['display_radius']/scale,lo/scale,hi/scale)
    V.need(int(ids.sum())==meta['display_triangles'],'framing')
    tri=f[ids].copy()
    used=np.zeros(len(x),bool);used[tri]=True
    g=(np.cumsum(used,dtype='i4')-1)[tri]
    V.need(hashlib.sha256(g.tobytes()).hexdigest()==meta['display_face_ids_sha256'],'view identity')
    pts=x[used]
    ns=norms[used]
    del x,f,norms,tri
    y=((pts-np.array(gauge['origin']))/gauge['scale']).astype('f4')
    stats=out/'stats.json'
    if not stats.exists():
        hits,bad=support(y,D['z'],D['K'],D['E'])
        V.need((hits>=1).mean()>.97,'depth gauge')
        print('VOTES',scene,len(hits),np.bincount(hits),np.bincount(bad),flush=True)
        # Test agreement and strongly contradictory free-space separately.
        masks={'original':None}
        for k,minviews in [('two',2),('three',3),('four',4)]:
            ok=(hits>=minviews)&(bad<=np.maximum(1,hits//2))
            keep=ok[g].sum(1)>=2
            masks[k]=islands(y,g,keep)
            V.safe_write(out/(k+'.bits'),np.packbits(masks[k]).tobytes())
        diag={'source':src,'driver':V.sha(Path(__file__).absolute()),'triangles':len(g),
              'agree':np.bincount(hits).tolist(),'contradict':np.bincount(bad).tolist(),
              'kept':{k:int(m.sum()) for k,m in masks.items() if m is not None}}
        print('KEPT',scene,diag['kept'],len(g),flush=True)
        F.compare(out,meta,pts,g,ns,masks)
        V.dump(stats,diag)
    if not movie:return
    diag=json.loads(stats.read_bytes())
    V.need(diag['driver']==V.sha(Path(__file__).absolute()) and diag['source']==src,'driver')
    mask=np.unpackbits(np.fromfile(out/(tier+'.bits'),dtype='u1'))[:len(g)].astype(bool)
    V.need(int(mask.sum())==diag['kept'][tier],'selected')
    pivot=np.array(meta['pivot'])
    vertices=((pts-pivot)/scale).astype('f4')
    ren=V.CudaRenderer(vertices,g[mask],ns,params)
    poses=np.array(meta['world_to_camera'])
    def frames():
        for i,p in enumerate(poses):
            t=(p[:,:3]@pivot+p[:,3])/scale
            V.need(abs(t[:2]).max()<1e-6 and t[2]>0,'camera')
            image,_=ren.render(p[:,:3].copy(),meta['focal_px'],float(t[2]),params.width,params.height,params.aa)
            if i==0:V.jpeg(out/(tier+'-frame.jpg'),image)
            if i%50==0:print('FRAME',scene,i,flush=True)
            yield image
    vid=V.write_movie(out/(tier+'.mp4'),frames(),params.width,params.height,params.fps,len(poses))
    V.dump(out/(tier+'.json'),dict(video=vid,mask=V.sha(out/(tier+'.bits')),base=V.sha(base/'preview.json'),statistics=V.sha(stats)))
    print('MOVIE',scene,vid,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('scene',choices=V.SCENES)
    p.add_argument('--movie',choices=['two','three','four'])
    a=p.parse_args()
    root=Path(os.environ['R'])
    V.need(root.resolve()==root and any(v in root.parents for v in V.ALLOWED),'root')
    run(root,a.scene,a.movie,bool(a.movie))

