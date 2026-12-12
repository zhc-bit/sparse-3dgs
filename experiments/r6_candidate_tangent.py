"""R6E-T. Registered cones only. Compare equal projected area and row count.
The extension arm must share a real open parent edge and supported depth.
"""
import argparse
import collections
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

from . import r6_candidate_volume as v

POLICY=dict(source='registered.json only plus the same A0 and original measurements',
            input_grid=256,slots=3,shots=['empty parent','same-layer extension','independent surface'],
            independent_footprint_px2=100,independent_rows=121,depth='lower middle registered sample',
            independent_layout=['10x10','5 normal by 20 tangent'],anchor_guard_m=.0002,
            min_existing_distance_m=.005,min_virtual_pixels=64,min_motion_px=4,min_triangulation_deg=1,
            max_open_edge_distance_px=4,max_extension_px=12,max_rows_fraction=.05,
            sensor_scale='work and native-resolution',seed=None,max_seconds_per_scene=1800)


def build_index(s):
    s.tree=cKDTree(s.verts)
    s.incidence=csr_matrix((np.ones(s.faces.size,np.uint8),(s.faces.ravel(),
           np.repeat(np.arange(len(s.faces),dtype=np.int32),3))),shape=(len(s.verts),len(s.faces)))


def probe(s,t,strip):
    view=s.views[t['camera']]
    z=t['depths'][(len(t['depths'])-1)//2]
    center=np.asarray(t['uv'])
    normal=np.asarray(t['axis'])
    tangent=np.array([-normal[1],normal[0]])
    steps=np.array([.5,2.]) if strip else np.ones(2)
    columns=np.stack([normal,tangent])
    pixels=center+(v.grid([0,0],5)*steps)@columns
    ray=v.surface.raw_rays(view,pixels).astype(float)
    xyz=ray[:,:3]+ray[:,3:]*z
    _,faces=v.square(view,center,z)
    edits=v.add_surfels(s.G,xyz,view,z)
    edits['_scaling']+=np.log(np.abs(steps@columns))
    return xyz,faces,edits,dict(z=z,projection_px2=100.,nrows=len(xyz),seam=None)


def area2(tri):
    a,b=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def edge_pool(s,t):
    # Find genuinely open mesh edges rather than splitting a silhouette or another sheet.
    c=t['camera']
    view=s.views[c]
    axis=np.asarray(t['axis'])
    edge=np.asarray(t['edge'])
    near=t['near']
    r=v.surface.raw_rays(view,edge[None])[0]
    loc=r[:3]+near*r[3:]
    point_ids=np.array(s.tree.query_ball_point(loc,.075),int)
    ids=np.unique(s.incidence[point_ids].indices)
    pairs=collections.defaultdict(list)
    for f in ids:
        tri=s.faces[f]
        for j in range(3):
            a,b,d=tri[j],tri[j-1],tri[j-2]
            pairs[(min(a,b),max(a,b))].append((f,a,b,d))
    open_rows=[x[0] for x in pairs.values() if len(x)==1]
    if not open_rows:
        return [],dict(open_edges=0)
    raw=np.asarray(open_rows)
    tri=s.verts[raw[:,1:]]
    uv,z=v.project(view['w2c'],view['K'],tri.reshape(-1,3))
    uv,z=uv.reshape(-1,3,2),z.reshape(-1,3)
    center=uv[:,:2].mean(1)
    gap=np.linalg.norm(center-edge,axis=1)
    # The original triangle must be on the near side of the extension half-space.
    toward=uv.copy()
    toward[:,2]=center+axis
    width=np.abs(area2(toward))
    ok=(gap<=4)&(np.ptp(z,axis=1)<.010)&(np.abs(z[:,:2]-near).max(1)<=.005)
    ok&=(width>.25)&(area2(uv)*area2(toward)<0)
    candidates=[]
    for idx in np.flatnonzero(ok):
        f,a,b,d=raw[idx]
        fa=s.incidence.indices[s.incidence.indptr[a]:s.incidence.indptr[a+1]]
        fb=s.incidence.indices[s.incidence.indptr[b]:s.incidence.indptr[b+1]]
        if len(np.intersect1d(fa,fb))!=1:
            continue
        sample=tri[idx].mean(0)[None]
        projected,depth=v.project(view['w2c'],view['K'],sample)
        front,face,_=v.surface.cast(s.scene,v.surface.raw_rays(view,projected),s.threads)
        if face[0]!=f or abs(front[0]-depth[0])>.0002:
            continue
        candidates.append((gap[idx],int(f),int(a),int(b),int(d),float(width[idx])))
    return sorted(candidates),dict(open_edges=len(open_rows),same_depth_facing=int(ok.sum()),eligible=len(candidates))


def extension(s,t):
    pool,meta=edge_pool(s,t)
    if not pool:
        return None,dict(meta,failed='no_verified_same_layer_open_edge')
    _,f,a,b,d,width=pool[0]
    view=s.views[t['camera']]
    tri=s.verts[[a,b,d]]
    uv,z=v.project(view['w2c'],view['K'],tri)
    normal=np.cross(tri[1]-tri[0],tri[2]-tri[0])
    normal/=np.linalg.norm(normal)
    reach=min(12,100/width)
    target=uv[:2]+reach*np.asarray(t['axis'])
    if not v.inside(target).all():
        return None,dict(meta,failed='extension_beyond_frame')
    rays=v.surface.raw_rays(view,target).astype(float)
    slope=rays[:,3:]@normal
    if np.any(abs(slope)<1e-6):
        return None,dict(meta,failed='grazing_parent_plane')
    depth=((tri[0]-rays[:,:3])@normal)/slope
    if not np.isfinite(depth).all() or np.max(abs(depth-t['near']))>.020:
        return None,dict(meta,failed='extension_leaves_parent_layer')
    end=rays[:,:3]+rays[:,3:]*depth[:,None]
    xyz=np.vstack((tri[:2],end))
    faces=np.array([[0,1,3],[0,3,2]])
    # Use the opposite winding on the shared edge. Vertex indices are conserved in full export.
    aa=s.faces[f].tolist()
    if aa[(aa.index(a)+1)%3]==b:
        faces=faces[:,[0,2,1]]
    du=tri[1]-tri[0]
    axis=du/np.linalg.norm(du)
    ortho=np.cross(normal,axis)
    quat=Rotation.from_matrix(np.stack([axis,ortho,normal],axis=1)).as_quat()[[3,0,1,2]]
    nx,ny=min(10,max(1,int(np.ceil(width)))),max(1,int(np.ceil(reach)))
    ij=np.indices((nx,ny)).reshape(2,-1).T
    u,w=((ij+.5)/[nx,ny]).T[:,:,None]
    base=tri[0]+u*du
    centers=base+w*(end[0]+u*(end[1]-end[0])-base)
    edits=v.add_surfels(s.G,centers,view,t['near'])
    span=np.mean(np.abs((end-tri[:2])@ortho))
    scale=[np.linalg.norm(du)/nx,span/ny]
    if min(scale)<1.e-6:
        return None,dict(meta,failed='zero_area_extension')
    edits['_scaling'][:]=np.log(.7*np.asarray(scale))
    edits['_rotation'][:]=quat
    return (xyz,faces,edits),dict(meta,seam=[a,b],face=f,nrows=len(centers),projection_px2=reach*width,
                                    reach_px=reach,near_m=t['near'],shared_vertices=2)


def input_replay(s,patch,xyz):
    rows={}
    for c in v.VIEWS:
        r,old,_=s.book[c]
        z=v.surface.cast(patch,r,s.threads)[0]
        conflict=np.isfinite(z)&(~np.isfinite(old)|(z<old-.0002))
        obs=s.obs[c]
        good=obs['status']==0
        new=v.surface.cast(patch,v.surface.raw_rays(s.views[c],obs['anchor_uv'][good]),s.threads)[0]
        bad=np.isfinite(new)&(new<obs['lower_z_m'][good]-.00005)
        _,samples,count=v.visibility(s,patch,s.views[c],xyz)
        rows[c]=dict(free=int(bad.sum()),pins=int(conflict.sum()),visible_pixels=count,
                     visible_samples=int(samples.sum()))
    return rows


def native_and_virtual(s,t,edits,xyz,routes):
    # Only candidates that passed the identical geometry screen reach this GPU test.
    records={}
    for name,path in v.route(s.views,t['camera']):
        best=routes[name]['best']
        if not best:
            continue
        pixels=[]
        for i in best['frames']:
            info=path[i-1]
            cam=v.camera.calibrated_camera(info,s.G.torch,256,256)
            s.G.reset()
            before=s.G.one(cam)['z']
            s.G.swap(edits)
            try:
                after=s.G.one(cam)['z']
            finally:
                s.G.reset()
            uv,z=v.project(info['w2c'],info['K'],xyz)
            xy=np.rint(uv).astype(int)
            live=v.inside(xy)
            x,y=xy[live].T
            same=np.isfinite(after[y,x])&(abs(after[y,x]-z[live])<=.005)
            earlier=~np.isfinite(before[y,x])|(before[y,x]-after[y,x]>.005)
            pixels.append(len(np.unique(y[same&earlier]*256+x[same&earlier])))
        records[name]=dict(frames=best['frames'],samples=pixels,success=min(pixels)>=3)
    return records


def evaluate(s,t,folder,name,geometry,meta,box):
    import open3d as o3d
    out=dict(meta,mode=name,query=False,commit=False,failures=[])
    if geometry is None:
        out['failures'].append(meta['failed'])
        return out
    xyz,faces,edits=geometry
    folder.mkdir(parents=True,exist_ok=False)
    file=folder/'surface.ply'
    patch=v.serialize_mesh(file,xyz,faces,s.threads)
    evidence=input_replay(s,patch,xyz)
    fail=out['failures']
    if any(r['free'] or r['pins'] for r in evidence.values()):
        fail.append('mesh_guard')
    if name!='extension':
        if np.any((xyz<box[0])|(xyz>box[1])):
            fail.append('exits_anchor_box')
        if any(r['visible_pixels'] or r['visible_samples'] for r in evidence.values()):
            fail.append('input_visibility_unresolved')
        d=s.scene.compute_distance(o3d.core.Tensor(xyz.astype(np.float32)),nthreads=s.threads).numpy()
        out['min_distance_m']=float(d.min())
        if d.min()<.005:
            fail.append('existing_layer_close')
    guard,_=s.G.replay(edits,folder/'gaussians.npz')
    if not guard['pass_work_prefix'] or not guard['native']['passes']:
        fail.append('G_guard')
    if len(edits['_xyz'])>.05*len(s.G.centers):
        fail.append('capacity')
    if name!='extension' and (guard['rgb_changed'] or guard['depth_changed']):
        fail.append('G_revealed_in_input')
    out.update(mesh_sha256=v.surface.sha(file),G=guard,M=evidence,isolated_guard_pass=not fail)
    if name=='extension':
        # A seam can exist geometrically and yet be inadmissible under input evidence.
        out['resolves_extension']=bool(fail)
        return out
    routes=v.cone_routes(s,t,patch,xyz)
    out.update(routes=routes,ideal=any(r['best'] for r in routes.values()))
    if not out['ideal']:
        fail.append('ideal_readout')
    if not fail:
        full=v.serialize_mesh(folder/'full.ply',np.vstack((s.verts,xyz)),np.vstack((s.faces,faces+len(s.verts))),s.threads)
        checks=b3_replay(full,s)
        out['full']=dict(sha256=v.surface.sha(folder/'full.ply'),checks=checks)
        if not checks['passes']:
            fail.append('whole_PLY_replay')
        read=native_and_virtual(s,t,edits,xyz,routes)
        out['G_virtual']=read
        if not any(r['success'] for r in read.values()):
            fail.append('G_virtual_invisible')
    return out


def b3_replay(scene,s):
    checks,ok=v.b3.anchor_depth_replay(scene,s.book,s.threads)
    return dict(passes=ok,by_view=checks)


def run(a,base,scan):
    start=time.monotonic()
    s=v.Source(a,scan)
    build_index(s)
    path=v.root(base/f'scan{scan}'/'registered.json')
    sealed=v.surface.read(path)
    tasks,stats=v.enumerate_cones(s)
    if v.clean(tasks)!=sealed['tasks'] or v.clean(stats)!=sealed['stats']:
        raise ValueError('Independent input-only re-registration mismatch')
    v.write(s.folder/'frozen.json',dict(policy=POLICY,registration=v.surface.sha(path),tasks=tasks))
    rows=[]
    counts=collections.Counter(registered=len(tasks))
    reasons={k:collections.Counter() for k in ('square','tangent','extension')}
    for t in tasks:
        if time.monotonic()-start>POLICY['max_seconds_per_scene']:
            raise TimeoutError('Scene budget reached')
        folder=s.folder/t['task_id']
        geom,metadata=extension(s,t)
        ext=evaluate(s,t,folder/'extension','extension',geom,metadata,stats['box'])
        reasons['extension'].update(ext['failures'])
        counts['extension_built']+=int(geom is not None)
        counts['extension_guard_pass']+=int(ext.get('isolated_guard_pass',False))
        row=dict(task=t,extension=ext,empty=dict(keep=True,change=0))
        for name in ('square','tangent'):
            xyz,faces,edit,meta=probe(s,t,name=='tangent')
            note=evaluate(s,t,folder/name,name,(xyz,faces,edit),meta,stats['box'])
            if not note['failures']:
                if not ext.get('resolves_extension',False):
                    note['failures'].append('extension_unresolved')
                else:
                    note['query']=True
            row[name]=note
            reasons[name].update(note['failures'])
            for k in ('isolated_guard_pass','ideal','query'):
                counts[name+'_'+k]+=int(note.get(k,False))
        rows.append(row)
        v.write(folder/'result.json',row)
        print(t['task_id'],*[row[n]['failures'] for n in ('square','tangent','extension')],flush=True)
    totals=dict(counts=counts,nonexclusive=reasons,seconds=time.monotonic()-start)
    v.write(s.folder/'results.json',dict(rows=rows,summary=totals))
    return totals


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--base',type=Path,required=True)
    known,rest=p.parse_known_args()
    base=v.root(known.base)
    a=v.begin(rest)
    if base in a.out.parents:
        raise ValueError('Keep registered cones read-only')
    result=dict(policy=POLICY,scans={},code=v.surface.sha(Path(__file__)),shared=v.surface.sha(Path(v.__file__)))
    v.write(a.out/'summary.json',result)
    for scan in a.scan:
        result['scans'][scan]=run(a,base,scan)
        v.write(a.out/'summary.json',result)
        print('6E-T',scan,result['scans'][scan],flush=True)


if __name__=='__main__':
    main()
