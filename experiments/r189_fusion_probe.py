"""Display-only TSDF sensitivity test on Pile median depth. Not a DP-GS run.
$MP -Bu "$R/r189_fusion_probe.py" Barn Caterpillar
$MP -Bu "$R/r189_fusion_probe.py" Barn --movie
"""
import argparse, hashlib, json, os, time, traceback, gc
from types import SimpleNamespace
from pathlib import Path
import r189_video as V
import numpy as np

need,sha,path = V.need,V.sha,V.path
ANGLES=(0,75,150,225)
NOTE=('Uses the 20 rendered median-depth maps of one fitted Pile field. No external mask. '
      'The gauge origin is the optical-axis focus of the input cameras. The radius is the '
      'minimum camera-center distance to this normalized origin. Focus, depth readout and '
      'masking can differ from DP-GS. This is an extraction/display probe only, not a '
      'reproduction, geometry evaluation, or replacement of the scored mesh.')

def cutoff(sizes):
    n=sorted(map(int,sizes),reverse=True)
    return max(50,n[2] if len(n)>=3 else 0)

def parameters(e):
    c=-np.einsum('nji,nj->ni',e[:,:3,:3],e[:,:3,3])
    radii=np.linalg.norm(c,axis=1)
    r=float(radii.min())
    need(np.isfinite(radii).all() and r>0,'nonpositive camera radius')
    return c,dict(camera_radii=radii.tolist(),rmin=r,focus=[0,0,0],depth_max=2*r,voxel=2*r/1024,
                  truncation=5*2*r/1024,depth_scale=1.,units='normalized Pile solver coordinates')

def fuse(o,Z,K,E,p,log):
    api=getattr(o,'pipelines',o).integration
    # Use the legacy Open3D interface. RGB values are placeholders, never used
    # for rendering. Leave block allocation and sampling at library defaults.
    vol=api.ScalableTSDFVolume(voxel_length=p['voxel'],sdf_trunc=p['truncation'],
                               color_type=api.TSDFVolumeColorType.RGB8)
    h,w=Z.shape[1:]
    rgb=o.geometry.Image(np.zeros((h,w,3),dtype='u1'))
    rows=[]
    for i,(z,k,e) in enumerate(zip(Z,K,E)):
        intr=o.camera.PinholeCameraIntrinsic(w,h,float(k[0,0]),float(k[1,1]),float(k[0,2]),float(k[1,2]))
        need(np.allclose(intr.intrinsic_matrix,k,atol=1e-5),'unexpected non-pinhole calibration')
        dep=o.geometry.Image(np.array(z,dtype='f4',order='C',copy=True))
        image=o.geometry.RGBDImage.create_from_color_and_depth(rgb,dep,depth_scale=1.,
                  depth_trunc=p['depth_max'],convert_rgb_to_intensity=False)
        valid=int((z>0).sum())
        used=int((np.asarray(image.depth)>0).sum())
        rows.append(dict(slot=i,positive=valid,used=used,clipped=valid-used))
        vol.integrate(image,intr,np.ascontiguousarray(e,dtype='f8'))
        log('integrated',**rows[-1])
    mesh=vol.extract_triangle_mesh()
    need(len(mesh.triangles)>0,'empty TSDF')
    return mesh,rows

def cluster(mesh):
    ids,n,area=mesh.cluster_connected_triangles()
    ids=np.asarray(ids)
    n=np.asarray(n,dtype='i8')
    area=np.asarray(area,dtype='f8')
    need(np.array_equal(np.bincount(ids),n) and len(ids)==len(mesh.triangles),'cluster counts')
    threshold=cutoff(n)
    take=n>=threshold
    selected=take[ids]
    need(selected.any(),'no surviving components')
    stats=dict(threshold=threshold,rule='shared edges, >= max(50, third-largest face count), all ties kept',
               components=len(n),kept_components=int(take.sum()),top10=sorted(map(int,n),reverse=True)[:10],
               raw_triangles=len(ids),kept_triangles=int(selected.sum()),
               raw_area=float(area.sum()),kept_area=float(area[take].sum()),
               below50_components=int((n<50).sum()),below50_triangles=int(n[n<50].sum()))
    return selected,stats

def display(mesh,meta,gauge,origin):
    # The full TSDF is clustered before any display crop. Convert to original
    # coordinates only for the v3 camera and fixed world-cylinder selection.
    x=np.asarray(mesh.vertices)
    f=np.asarray(mesh.triangles)
    need(len(f) and f.min()>=0 and f.max()<len(x) and np.isfinite(x).all(),'bad triangle mesh')
    if not origin:x=x*gauge['scale']+np.array(gauge['origin'])
    scale=meta['world_units_per_camera_distance']
    lo,hi=meta['vertical_interval']
    inside=np.ones(len(f),bool) if meta['display_selection']=='all' else V.keep_faces(
        x,f,np.array(meta['display_center']),np.array(meta['world_up']),scale,
        meta['display_radius']/scale,lo/scale,hi/scale)
    tri=f[inside]
    used=np.zeros(len(x),bool)
    used[tri]=True
    remap=(np.cumsum(used,dtype='i4')-1)[tri]
    if origin:
        need(len(remap)==meta['display_triangles'] and
             hashlib.sha256(remap.tobytes()).hexdigest()==meta['display_face_ids_sha256'],'v3 crop identity')
    mesh.compute_vertex_normals()
    n=np.asarray(mesh.vertex_normals)[used].astype('f4')
    pts=((x[used]-np.array(meta['pivot']))/scale).astype('f4')
    return pts,remap,n,inside,dict(vertices=len(x),triangles=len(f),shown_vertices=len(pts),shown_triangles=len(tri))

def render(renderer,meta,frame,w,h,aa):
    p=np.asarray(meta['world_to_camera'][frame])
    t=(p[:,:3]@meta['pivot']+p[:,3])/meta['world_units_per_camera_distance']
    need(abs(t[:2]).max()<1.e-6 and t[2]>0,'camera')
    focal=meta['focal_px']*w/meta['identity']['params']['width']
    return renderer.render(p[:,:3].copy(),focal,float(t[2]),w,h,aa)

def row(meta,params,x,f,n,desc):
    need(len(f)>0,'empty visible surface')
    model=V.CudaRenderer if meta['renderer']['renderer']=='cuda' else V.CpuRenderer
    ren=model(x,f,n,params)
    panels=[];coverage=[]
    for i in ANGLES:
        im,frac=render(ren,meta,i,600,450,min(params.aa,2))
        panels.append(im)
        coverage.append(float(frac))
    desc.update(coverage=coverage)
    return np.hstack(panels),ren

def compare_image(cv,scene,images):
    strips=[]
    for text,im in zip(('Pile  /  Original grid mesh','Pile  /  TSDF fusion','Pile  /  TSDF fusion + component filter'),images):
        band=np.full((54,im.shape[1]),234,'u1')
        cv.putText(band,text,(16,36),cv.FONT_HERSHEY_DUPLEX,.88,48,2,cv.LINE_AA)
        cv.putText(band,scene+'   /   20 views   /   Display test',(1790,35),cv.FONT_HERSHEY_SIMPLEX,.83,66,1,cv.LINE_AA)
        strips.extend((band,im))
    return np.vstack(strips)

def process(root,out,scene,movie,log):
    import cv2 as cv, open3d as o
    cv.setNumThreads(2)
    base=path(root,root/'video189'/'v3'/scene/'preview.json')
    meta=json.loads(base.read_bytes())
    src=meta['identity']['source']
    params=SimpleNamespace(**meta['identity']['params'])
    need(meta['identity']['scene']==scene and
         (params.width,params.height,params.fps,len(meta['world_to_camera']))==(1600,1200,30,300),'v3 parameters')
    mesh=path(root,src['mesh'])
    job=mesh.parents[1]
    med=path(root,mesh.parent/'median.npz')
    inp=path(root,job/'inputs.json')
    pins=json.loads(path(root,job/'complete.json').read_bytes())['files']
    need(sha(mesh)==src['mesh_sha256']==pins['Pile/surface_world.ply'] and
         sha(med)==pins['Pile/median.npz'] and sha(inp)==pins['inputs.json'],'frozen input check')
    rec=json.loads(inp.read_bytes())
    gauge=rec['gauge']
    ident=dict(scene=scene,mesh=src,preview=sha(base),camera_input=pins['inputs.json'],
               median_depth=pins['Pile/median.npz'],driver=sha(Path(__file__)),renderer=sha(Path(V.__file__)),
               open3d=o.__version__)
    report=path(root,out/'probe.json')
    sheet=path(root,out/'compare.jpg')
    mr=path(root,out/'post.json')
    mp4=path(root,out/'post.mp4')
    prior=json.loads(report.read_bytes()) if report.exists() else None
    if prior:
        need(prior['identity']==ident and sha(sheet)==prior['preview_sha256'],'previous probe changed')
        if not movie or mr.exists():
            if movie:
                vm=json.loads(mr.read_bytes())
                need(vm['probe']==sha(report) and vm['video']['sha256']==sha(mp4),'movie integrity')
            log('reused',report=str(report))
            return
    with np.load(med,allow_pickle=False) as d:
        Z,K,E=d['z'],d['K'],d['E']
    need(Z.shape==(20,504,672) and E.shape==(20,4,4) and K.shape==(20,3,3)
         and np.isfinite(Z).all() and np.min(Z)>=0,'depth dimensions')
    centers,p=parameters(E.astype('f8'))
    np.testing.assert_allclose(centers,np.asarray(gauge['camera_centers_solver']),atol=2e-5,rtol=2.e-5)
    log('start',identity=ident,settings=p,note=NOTE)
    if not prior:
        raw=o.io.read_triangle_mesh(str(mesh))
        x,f,n,inside,original=display(raw,meta,gauge,True)
        del raw,inside
        first,r=row(meta,params,x,f,n,original)
        log('native',**original)
        del r,x,f,n
        gc.collect()
    fused,depth_stats=fuse(o,Z,K,E,p,log)
    del Z,K,E
    log('extracted',vertices=len(fused.vertices),triangles=len(fused.triangles))
    selected,cc=cluster(fused)
    log('components',**cc)
    total_vertices=len(np.unique(np.asarray(fused.triangles)[selected]))
    x,f,n,inside,rawstats=display(fused,meta,gauge,False)
    del fused
    post=f[selected[inside]]
    poststats=dict(vertices=total_vertices,triangles=int(selected.sum()),
                   shown_vertices=len(np.unique(post)),shown_triangles=len(post))
    if not prior:
        second,r=row(meta,params,x,f,n,rawstats)
        del r
        log('tsdf',**rawstats)
    del f,selected,inside
    third,ren=row(meta,params,x,post,n,poststats)
    log('post',**poststats)
    if prior:
        for k in ('triangles','vertices','shown_triangles','shown_vertices'):
            need(prior['post'][k]==poststats[k],'nonmatching rerun')
    else:
        V.jpeg(sheet,compare_image(cv,scene,(first,second,third)))
        V.dump(report,dict(identity=ident,note=NOTE,settings=p,per_camera=depth_stats,
                grid=original,tsdf=rawstats,post=poststats,cluster=cc,
                camera_frames=list(ANGLES),preview_sha256=sha(sheet),
                display='Identical v3 poses, focal length and framing. Fixed cylinder applied after extraction and filtering. Interpolated vertex normals shared across both TSDF panels. No external masks.'))
    log('probe',image=str(sheet),report=str(report))
    if movie:
        def frames():
            for i in range(300):
                im,ratio=render(ren,meta,i,params.width,params.height,params.aa)
                if i%50==0:log('frame',frame=i,coverage=float(ratio))
                yield im
        video=V.write_movie(mp4,frames(),params.width,params.height,params.fps,300)
        V.dump(mr,dict(probe=sha(report),video=video,description=NOTE))
        log('post_video',file=str(mp4),video=video)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes',nargs='*',default=['Barn','Caterpillar'])
    parser.add_argument('--movie',action='store_true')
    parser.add_argument('--root',default=os.environ.get('R'))
    parser.add_argument('--self-test',action='store_true')
    a=parser.parse_args()
    if a.self_test:
        e=np.stack([np.eye(4)]*20)
        e[:,2,3]=np.linspace(.75,1.25,20)
        c,p=parameters(e)
        need(c[0,2]==-.75 and p['voxel']==1.5/1024 and p['truncation']==7.5/1024,'units')
        need(cutoff([300,100,98,98,2])==98 and cutoff([10,100,200])==50 and cutoff([500,501])==50,'threshold')
        print('PASS: source gauge and connected-component threshold')
        return
    root=Path(a.root)
    need(root.resolve()==root and root.is_dir() and any(v in root.parents or v==root for v in V.ALLOWED),'root')
    need(set(a.scenes).issubset(V.SCENES),'unknown scene')
    for scene in a.scenes:
        out=path(root,root/'video189'/'fusion1'/scene)
        out.mkdir(exist_ok=True,parents=True)
        for k in ('TMPDIR','HOME','MPLCONFIGDIR','XDG_CACHE_HOME','IMAGEIO_USERDIR','TORCH_HOME'):
            os.environ[k]=str(out)
        os.environ['CUDA_CACHE_DISABLE']='1'
        start=time.monotonic()
        with path(root,out/('events-%d.jsonl'%time.time_ns())).open('x') as h:
            def log(stage,**info):
                row=dict(stage=stage,scene=scene,elapsed=round(time.monotonic()-start,3),**info)
                h.write(json.dumps(row,allow_nan=False)+'\n')
                h.flush()
                os.fsync(h.fileno())
                print(scene,stage,row['elapsed'],info,flush=True)
            try:
                process(root,out,scene,a.movie,log)
            except Exception:
                log('failed',error=traceback.format_exc())
                raise

if __name__=='__main__':
    main()
