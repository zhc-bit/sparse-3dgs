"""R189 read-only diagnosis. No fitted or scored file is changed.
$MP -Bu "$R/r189_fragments.py" --root "$R" --compare
Masks index the original displayed triangles, in file order. These masks
are for visual diagnosis only. Blocks are projections of ONE fitted field,
not independent evidence from other photographs or ground truth.
"""
import argparse, csv, hashlib, io, json, os
from pathlib import Path
from types import SimpleNamespace
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import r189_video as V
need,sha,path=V.need,V.sha,V.path

def counts(n):
    # Component size is measured in triangles, not vertices.
    bounds=(1,2,5,17,65,129,513,2049,8193,65537,2**31)
    out={}
    for a,b in zip(bounds,bounds[1:]):
        m=n[(n>=a)&(n<b)]
        out[str(a) if b==a+1 else ('%d-%d'%(a,b-1) if b<2**31 else '65537+')]=[len(m),int(m.sum())]
    return out

def edge_pairs(f):
    # In every unmerged camera block each undirected mesh edge has <=2 owners.
    u,v=f.ravel().astype('i8'),f[:,[1,2,0]].ravel().astype('i8')
    key=(np.minimum(u,v)<<32)|np.maximum(u,v)
    order=np.argsort(key,kind='stable')
    dup=key[order[1:]]==key[order[:-1]]
    need(not (dup[1:]&dup[:-1]).any(),'not an unmerged grid mesh')
    return (order[:-1][dup]//3).astype('i4'),(order[1:][dup]//3).astype('i4')

def components(n,i,j):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    adj=csr_matrix((np.ones(len(i),np.uint8),(i,j)),shape=(n,n))
    _,lab=connected_components(adj,directed=False)
    return lab,np.bincount(lab).astype('i4')

def topology(x,f,vis,blocks,names):
    labels=[];before=[];sizes=[];all_sizes=[];rows=[];camera=[]
    v0=f0=pos=0
    for slot,b in enumerate(blocks):
        nv,nf=b['vertices'],b['faces']
        tri=f[f0:f0+nf]-v0
        ok=vis[f0:f0+nf]
        need(b['camera']==slot and len(tri)==nf and tri.min()>=0 and tri.max()<nv,'slot boundaries')
        i,j=edge_pairs(tri)
        lab,orig=components(nf,i,j)
        before.append(orig[lab[ok]])
        all_sizes.append(orig)
        both=ok[i]&ok[j]
        ids=np.cumsum(ok,dtype='i4')-1
        curr,num=components(int(ok.sum()),ids[i[both]],ids[j[both]])
        labels.append(curr+pos)
        sizes.append(num)
        pos+=len(num)
        camera.append(np.full(len(curr),slot,'u1'))
        shown=tri[ok]
        rows.append(dict(slot=slot,name=names[slot],vertex0=v0,vertices=nv,triangle0=f0,triangles=nf,
            raw_components=len(orig),shown_vertices=len(np.unique(shown)),shown_triangles=len(curr),
            shown_components=len(num),largest=int(num.max()) if len(num) else 0,
            original_size_le16=int((before[-1]<=16).sum()),shown_size_le16=int(num[num<=16].sum())))
        v0+=nv;f0+=nf
    need(v0==len(x) and f0==len(f),'source totals')
    return tuple(np.concatenate(k) for k in (labels,before,sizes,all_sizes,camera))+(rows,)

def vox(c,flags):
    need(c.min()>=-1048576 and c.max()<1048576,'voxel domain')
    p=c.astype(np.int64)+1048576
    key=(p[:,0]<<42)|(p[:,1]<<21)|p[:,2]
    ids,first,inv=np.unique(key,return_index=True,return_inverse=True)
    inv=inv.reshape(-1).astype('i4')
    bits=np.zeros(len(ids),'u4')
    np.bitwise_or.at(bits,inv,flags)
    n=np.unpackbits(bits.view('u1').reshape(-1,4),axis=1).sum(1).astype('u1')
    return c[first],inv,bits,n

def support(centers,slots):
    # Exact nested grids anchored at the display center and aligned with the
    # source-derived axes. Each triangle contributes its centroid once.
    c=np.floor(centers/.005).astype('i4')
    flags=np.left_shift(np.uint32(1),slots.astype('u4'))
    inv=None
    hits=[]
    for q in (5,10,20):
        c,idx,flags,n=vox(c,flags)
        inv=idx if inv is None else idx[inv]
        hits.append(n[inv])
        print('VOXEL',q,len(n),'2+ blocks',int((hits[-1]>=2).sum()),flush=True)
        if q!=20:c=c//2
    need(np.all((hits[0]<=hits[1])&(hits[1]<=hits[2])),'nested support')
    return hits,c,inv,n

def nearest(ref,q):
    from scipy.spatial import cKDTree
    tree=cKDTree(ref)
    return tree.query(q,k=1)[0]

def body(c,inv,n):
    import scipy.ndimage as nd
    # Diagnostic proxy only. This can include ground and other surfaces.
    pts=c[n>=3]
    need(len(pts)>0,'no cells shared by >=3 blocks')
    lo=pts.min(0)
    dims=pts.max(0)-lo+1
    need(np.prod(dims)<80000000,'unexpected display size')
    vol=np.zeros(tuple(dims),bool)
    vol[tuple((pts-lo).T)]=True
    cc,num=nd.label(vol,structure=np.ones((3,3,3),'u1'))
    tag=cc[tuple((pts-lo).T)]
    sizes=np.bincount(tag)
    core=pts[tag==sizes.argmax()]
    dist=nearest(core,c)*.02
    return dist[inv].astype('f4'),dict(size=len(core),all_supported_cells=len(pts),islands=int(num),
        center=((core.mean(0)+.5)*.02).tolist(),minimum=(core.min(0)*.02).tolist(),maximum=((core.max(0)+1)*.02).tolist())

def fractions(values):
    return {str(k):int((values==k).sum()) for k in range(1,21)}

def verify_centroids(centers,slots,groups,samples):
    # Independent of grid alignment, NOT an independent reconstruction.
    # Nearest triangle center in another source projection using all 20 blocks.
    from scipy.spatial import cKDTree
    rng=np.random.default_rng(189)
    queries=[]
    for name,m in groups.items():
        ids=np.flatnonzero(m) if m is not None else np.arange(len(slots),dtype='i4')
        queries.append(rng.choice(ids,min(samples,len(ids)),replace=False))
    loc=np.concatenate(queries)
    d=np.full(len(loc),np.inf)
    q=centers[loc]
    for s in range(20):
        j=slots[loc]!=s
        if not j.any():continue
        pts=centers[slots==s]
        if not len(pts):continue
        tree=cKDTree(pts)
        d[j]=np.minimum(d[j],tree.query(q[j],k=1,distance_upper_bound=.020000001)[0])
    out={}
    k=0
    for g,j in zip(groups,queries):
        v=d[k:k+len(j)]
        k+=len(j)
        out[g]=dict(sample=len(j),within005=int((v<=.005).sum()),within010=int((v<=.010).sum()),
                     within020=int((v<=.020).sum()))
    return out

def measurements(x,f):
    c=np.empty((len(f),3),'f8')
    area=np.empty(len(f),'f8')
    for i in range(0,len(f),250000):
        idx=slice(i,i+250000)
        a,b,d=x[f[idx]].transpose((1,0,2))
        c[idx]=(a+b+d)/3.
        area[idx]=np.linalg.norm(np.cross(b-a,d-a),axis=1)*.5
    return c,area

def compare(out,meta,x,f,n,groups):
    import cv2
    cv2.setNumThreads(2)
    a=SimpleNamespace(**meta['identity']['params'])
    w=560;h=round(w*a.height/a.width)
    aa=min(2,a.aa)
    focal=meta['focal_px']*w/a.width
    scale=meta['world_units_per_camera_distance']
    pivot=np.array(meta['pivot'])
    x=((x-pivot)/scale).astype('f4')
    ids=np.arange(0,4)*len(meta['world_to_camera'])//4
    poses=np.array(meta['world_to_camera'])[ids]
    coverage={};sheets=[]
    for key,mask in groups.items():
        chosen=f if mask is None else f[mask]
        need(len(chosen)>0,'empty mask')
        if meta['renderer']['renderer']=='cuda':
            ren=V.CudaRenderer(x,chosen,n,a)
        else:ren=V.CpuRenderer(x,chosen,n,a)
        panels=[];coverage[key]=[]
        for p in poses:
            t=(p[:,:3]@pivot+p[:,3])/scale
            need(abs(t[:2]).max()<1e-6 and t[2]>0,'camera center')
            im,frac=ren.render(p[:,:3].copy(),focal,float(t[2]),w,h,aa)
            coverage[key].append(frac)
            panels.append(im)
        sheets.append(np.hstack(panels))
        del ren
    V.jpeg(out/'compare.jpg',np.vstack(sheets))
    return dict(order=list(groups),camera_frames=ids.tolist(),coverage=coverage,
                comment='same framing, original normals, original, conservative, stricter display-only')
    
def run(a):
    root=Path(a.root)
    need(root.is_dir() and root==root.resolve() and any(root==v or v in root.parents for v in V.ALLOWED),'invalid R')
    preview=path(root,a.preview)
    meta=json.loads(preview.read_bytes())
    scene=meta['identity']['scene']
    src=meta['identity']['source']
    mesh=path(root,src['mesh'])
    need(sha(mesh)==src['mesh_sha256'],'source hash')
    need(sha(path(root,src['manifest']))==src['manifest_sha256'],'manifest hash')
    check=path(root,mesh.parent/'verification.json')
    seal=path(root,mesh.parents[1]/'complete.json')
    if check.exists():
        blocks=json.loads(check.read_bytes())['mesh']['sources']
    else:
        blocks=json.loads(seal.read_bytes())['proof']['mesh']['sources']
    need(len(blocks)==20,'expected twenty source projections')
    if seal.exists():
        files=json.loads(seal.read_bytes())['files']
        need(files['Pile/surface_world.ply']==src['mesh_sha256'],'completed world hash')
        if check.exists():need(files['Pile/verification.json']==sha(check),'source verification')
    out=path(root,a.output or preview.parent/'fragments189')
    need(out!=mesh.parent and not (out/'stats.json').exists(),'use --output for a new run')
    out.mkdir(exist_ok=True,parents=True)
    for key in ('TMPDIR','HOME','MPLCONFIGDIR','XDG_CACHE_HOME','IMAGEIO_USERDIR','TORCH_HOME'):
        os.environ[key]=str(out)
    os.environ['CUDA_CACHE_DISABLE']='1'
    import open3d as o
    m=o.io.read_triangle_mesh(str(mesh))
    xyz=np.asarray(m.vertices);f=np.asarray(m.triangles)
    need((len(xyz),len(f))==(meta['source_vertices'],meta['source_triangles']),'raw counts')
    scale=meta['world_units_per_camera_distance']
    center=np.array(meta['display_center'])
    up=np.array(meta['world_up'])
    lo,hi=meta['vertical_interval']
    vis=np.ones(len(f),bool) if meta['display_selection']=='all' else V.keep_faces(
        xyz,f,center,up,scale,meta['display_radius']/scale,lo/scale,hi/scale)
    need(int(vis.sum())==meta['display_triangles'],'display crop')
    print('INPUT',scene,mesh,len(xyz),len(f),int(vis.sum()),flush=True)
    lab,before,sizes,all_sizes,slots,rows=topology(xyz,f,vis,blocks,src['camera_names'])
    print('CC',len(all_sizes),len(sizes),counts(sizes),flush=True)
    tri=f[vis].copy()
    used=np.zeros(len(xyz),bool)
    used[tri]=True
    inds=(np.cumsum(used,dtype='i4')-1)[tri]
    need(hashlib.sha256(inds.tobytes()).hexdigest()==meta['display_face_ids_sha256'],'display identity')
    points=xyz[used].copy()
    normals=None
    if a.compare:
        m.compute_vertex_normals()
        normals=np.asarray(m.vertex_normals)[used].astype('f4')
    del m,xyz,f,tri,vis,used
    E=np.array(meta['world_to_camera'][0])[:,:3]
    az=meta['identity']['params']['azimuth'];el=meta['identity']['params']['elev']
    basis=V.pose(az,el).T@E
    need(np.abs(basis[1]-up).max()<1.e-6,'orbit basis')
    c,area=measurements(((points-center)@basis.T)/scale,inds)
    (small,med,large),grid,inv,bs=support(c,slots)
    d,core=body(grid,inv,bs)
    size=sizes[lab]
    # Conservative: suppress only whole originally small connected fragments
    # with <10% of faces supported at 1% and no part close to the core proxy.
    ratio=np.bincount(lab,weights=(med>=2),minlength=len(sizes))/sizes
    dist=np.full(len(sizes),np.inf)
    np.minimum.at(dist,lab,d)
    loose=(before>128)|(ratio[lab]>=.10)|(dist[lab]<=.04)
    # Alternative deliberately strict visibility test for inspection only.
    strict=loose & (med>=2) & (d<=.06)
    groups=dict(original=None,conservative=loose,strict=strict)
    tests=dict(all=None,small_raw=before<=16,small_crop=size<=16,
        small_only_after_crop=(size<=16)&(before>16),singleton=before==1,
        large_raw=before>2048,near=d<=.02,far=d>.06,very_far=d>.1,
        small_far=(before<=16)&(d>.06),unsupported020=large==1,
        coarse_only=(large>=2)&(small<2),supported005=small>=2,
        conservative_hidden=~loose,strict_hidden=~strict)
    def summarize(mask):
        j=mask if mask is not None else slice(None)
        return dict(faces=len(area[j]),area=float(area[j].sum()),supported005=int((small[j]>=2).sum()),
                    supported010=int((med[j]>=2).sum()),supported020=int((large[j]>=2).sum()),
                    beyond060=int((d[j]>.06).sum()),raw_size_le16=int((before[j]<=16).sum()))
    stats={key:summarize(m) for key,m in tests.items()}
    print('SUMMARY',json.dumps({k:stats[k] for k in ('all','small_raw','small_only_after_crop','far','conservative_hidden','strict_hidden')}),flush=True)
    print('CORE',core,flush=True)
    for r in rows:
        j=slots==r['slot']
        for k,arr in (('multi005',small>=2),('multi010',med>=2),('multi020',large>=2),
                      ('far060',d>.06),('keep_conservative',loose),('keep_strict',strict)):
            r[k]=int(arr[j].sum())
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    V.safe_write(path(root,out/'sources.csv'),buffer.getvalue().encode())
    for k,mx in groups.items():
        if mx is not None:V.safe_write(path(root,out/(k+'.bits')),np.packbits(mx).tobytes())
    verify=verify_centroids(c,slots,{k:tests[k] for k in ('all','small_raw','large_raw','far','conservative_hidden')},a.samples)
    print('VERIFY',verify,flush=True)
    result=dict(scene=scene,mesh=str(mesh),mesh_sha256=src['mesh_sha256'],preview=str(preview),
        preview_sha256=sha(preview),script_sha256=sha(Path(__file__)),renderer_sha256=sha(Path(V.__file__)),
        display_face_ids_sha256=meta['display_face_ids_sha256'],source_vertices=meta['source_vertices'],
        source_triangles=meta['source_triangles'],display_triangles=len(inds),display_vertices=len(points),
        scale_world=scale,units='median camera distance. Area is sum of triangle areas / scale^2 including duplicate surfaces.',
        components=dict(rule='shared edge, original vertex ids, never weld source blocks. Bins are [components, triangles].',
            raw=len(all_sizes),display=len(sizes),raw_histogram=counts(all_sizes),display_histogram=counts(sizes)),
        multiblock=dict(rule='Number of source mesh blocks in the same face-centroid cell. Blocks reproject a single field. No independent sensor verification.',
            hist005=fractions(small),hist010=fractions(med),hist020=fractions(large)),
        core=dict(rule='Largest 26-connected group of 0.02 cells containing >=3 blocks. Distances between cell centers. May include ground; not semantic segmentation.',**core),
        groups=stats,sample_seed=189,nearest_other_block_centroid=verify,
        visibility=dict(indexing='np.unpackbits(bytes array)[:display_triangles] cast to bool, in display face order',
            conservative='Hide a displayed component only if original size <=128 faces AND <10% of component faces are multi-block at 0.01 AND nearest core distance >0.04.',
            strict='Conservative mask AND support by >=2 source blocks at 0.01 AND distance <=0.06.',
            use='Display-only diagnostics. No retraining, no modification to PLY or official metrics.'))
    need(sha(mesh)==src['mesh_sha256'],'mesh changed')
    V.dump(path(root,out/'stats.json'),result)
    print('STATS',out/'stats.json',flush=True)
    if a.compare:
        report=compare(out,meta,points,inds,normals,groups)
        V.dump(path(root,out/'compare.json'),report)
        print('COMPARE',out/'compare.jpg',report,flush=True)

def test():
    tri=np.array([[0,1,2],[3,1,2],[3,9,8],[10,11,12]])
    i,j=edge_pairs(tri)
    need(len(i)==1 and {int(i[0]),int(j[0])}=={0,1},'edge')
    c=np.array([[.001,0,0],[.002,0,0],[.007,0,0],[.017,0,0],[-.007,0,0]])
    (s,m,l),_,_,_=support(c,np.array([0,19,1,2,4],dtype='u1'))
    need(s.tolist()==[2,2,1,1,1] and m.tolist()==[3,3,3,1,1] and l.tolist()==[4,4,4,4,1],'counts')
    _,area=measurements(np.eye(3),np.array([[0,1,2]]))
    need(abs(float(area[0])-np.sqrt(3)/2)<1.e-10,'area')
    print('PASS: shared edges, nested counts including slot 19 and negative indices, triangle area')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=os.environ.get('R'))
    p.add_argument('--preview',default='video189/v3/Caterpillar/preview.json')
    p.add_argument('--output')
    p.add_argument('--samples',type=int,default=12000)
    p.add_argument('--compare',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:test()
    else:
        need(args.root and 0<args.samples<=100000,'specify R and samples')
        run(args)
