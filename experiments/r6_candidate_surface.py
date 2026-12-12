"""6D: replay R5's physical tasks on the sealed A0, never reuse its old face IDs.
M-only crop, linked cross-face chart or removal of one ambiguous layer. B4 replaces one slot.
"""
import collections
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix

from . import r6_candidate_volume as vol
from .r6_candidate_volume import VIEWS, surface, prior, b4, b3, write, root, project, inside
from . import r5_shared_chart as chart

POLICY=dict(parent='replay-optimizer/7000',max_endpoints=3,max_motion_m=.010,probe_m=.006,
            minimum_m=.005,minimum_deg=5,px_min=64,pin_m=.0002,assoc_m=.003,
            layer_m=.020,chart_radius_px=10,slots_fixed=True,
            minimum_virtual_separation_px=4,minimum_frames=2,
            scene_budget_s=1800,deterministic=True)


def sample_prior(bundle,c,uv):
    i=VIEWS.index(c)
    coords=np.r_[uv,1.]@bundle['work_to_processed'][i].T
    return prior.i2.bilinear_guarded(bundle['depth_z'][i],bundle['valid'][i],(coords[:2]/coords[2])[None])[0]


def intervals(z,lo,hi):
    return np.maximum(0,np.maximum(lo-z,z-hi))


def mesh_area(x):
    return .5*np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)


class Patch:
    """First hit on the exact union of retained A0 faces and the serialized replacement."""
    def __init__(self,s,folder,removed,ids=None,vertices=None):
        self.s=s
        self.removed=removed
        self.patch=None
        self.folder=folder
        surfaces=dict(removed=removed)
        if ids is not None:
            surfaces.update(vertex_ids=ids,vertices=vertices)
            self.patch=vol.serialize_mesh(folder/'patch.ply',vertices,np.searchsorted(ids,s.faces[removed]),s.threads)
        surface.npz_atomic(folder/'mesh-delta.npz',**surfaces)
        self.digest=surface.sha(folder/'mesh-delta.npz')

    def cast(self,rays,before=None):
        import open3d as o3d
        s=self.s
        if before is None:
            before=surface.cast(s.scene,rays,s.threads)[:2]
        z,f=before[0].copy(),before[1].copy()
        ix=np.flatnonzero(np.isin(f,self.removed))
        if len(ix):
            rows=s.scene.list_intersections(o3d.core.Tensor(np.ascontiguousarray(rays[ix],np.float32)),nthreads=s.threads)
            t=rows['t_hit'].numpy()
            ids=rows['ray_ids'].numpy().astype(int)
            face=rows['primitive_ids'].numpy().astype(np.int64)
            keep=(t>0)&np.isfinite(t)&~np.isin(face,self.removed)
            z[ix]=np.inf
            f[ix]=-1
            np.minimum.at(z,ix[ids[keep]],t[keep])
            hits=keep&(t==z[ix[ids]])
            f[ix[ids[hits]]]=face[hits]
            z[~np.isfinite(z)]=np.nan
        if self.patch is not None:
            t,f2,_=surface.cast(self.patch,rays,s.threads)
            replace=np.isfinite(t)&(~np.isfinite(z)|(t<z))
            z[replace]=t[replace]
            f[replace]=self.removed[f2[replace]]
        return z,f

    def guard(self,allow):
        metrics=collections.Counter()
        for c,(rays,z,f) in self.s.book.items():
            zn,_=self.cast(rays,(z,f))
            shifted=(np.isfinite(z)!=np.isfinite(zn))|(np.abs(z-zn)>.0002)
            banned=shifted.copy()
            if allow is not None and allow[0]==c:
                banned &= np.max(np.abs(rays-allow[1]),axis=1)>1.e-7
            metrics.update(dict(measured=len(z),anchor_motion=shifted.sum(),forbidden_motion=banned.sum()))
        for c,(rays,z,f,lo,hi) in self.s.measure.items():
            zn,_=self.cast(rays,(z,f))
            finite=np.isfinite(z)
            match=finite&np.isfinite(zn)
            old,new=intervals(z,lo,hi),intervals(zn,lo,hi)
            metrics.update(dict(lost=(finite&~np.isfinite(zn)).sum(),
                                worsened=(match&(new>old+.00005)).sum(),
                                repaired=(match&(new<old-.00005)).sum(),
                                new_front=((zn<lo-.00005)&(~finite|(zn<z-.00005))).sum()))
        ok=not any(metrics[k] for k in ('forbidden_motion','lost','worsened','new_front'))
        return dict(metrics,pass_M=ok)

    def materialize(self):
        s=self.s
        with np.load(self.folder/'mesh-delta.npz',allow_pickle=False) as a:
            verts=s.verts.copy()
            if 'vertex_ids' in a:
                verts[a['vertex_ids']]=a['vertices']
                faces=s.faces
            else:
                faces=np.delete(s.faces,a['removed'],axis=0)
        result=vol.serialize_mesh(self.folder/'full.ply',verts,faces,s.threads)
        mismatches=0
        for c,(rays,z,f) in s.book.items():
            check=surface.cast(result,rays,s.threads)[0]
            previous=self.cast(rays,(z,f))[0]
            mismatches+=int(((np.isfinite(check)!=np.isfinite(previous))|(abs(check-previous)>.00005)).sum())
        return dict(replay_mismatches=mismatches,sha256=surface.sha(self.folder/'full.ply'))


def point_on_parent(s,t):
    c=t['camera']
    x,y=t['uv']
    plan=dict(action='chart',camera=c,uv=[x,y])
    if t['stratum']=='real_conflict':
        obs=s.obs[c]
        rows=np.asarray(t['conflicting_anchor_rows'],dtype=int)
        uv=obs['anchor_uv'][rows]
        rays=surface.raw_rays(s.views[c],uv)
        z=surface.cast(s.scene,rays,s.threads)[0]
        lo,hi=obs['lower_z_m'][rows],obs['upper_z_m'][rows]
        d=intervals(z,lo,hi)
        hits=np.flatnonzero(np.isfinite(d)&(d>.005))
        if not len(hits):
            return dict(plan,abort='old_conflict_not_reproduced_on_A0')
        i=hits[d[hits].argmax()]
        x,y=np.rint(uv[i]).astype(int)
        if not (0<=x<256 and 0<=y<256 and np.max(np.abs(uv[i]-[x,y]))<1e-5):
            return dict(plan,abort='noninteger_input_evidence')
        xy,_,_=vol.interval_map(obs)
        j=np.flatnonzero((xy==[x,y]).all(1))
        if not len(j):
            return dict(plan,abort='ambiguous_pixel_interval')
        p=s.G.parent[c]
        ggood=p['front'][j[0]]<=.05 and p['band'][j[0]]>=.5
        plan.update(uv=[x,y],row=rows[i],G_pass=ggood,M_early=z[i]<lo[i],distance_m=d[i],
                    action='mesh_crop' if ggood and z[i]<lo[i] else 'joint_repair')
        if ggood and z[i]>hi[i]:
            return dict(plan,abort='G_supported_but_M_behind_need_reextraction')
    z=s.M[c]['z'][y,x]
    if not np.isfinite(z):
        return dict(plan,abort='missing_center_on_A0')
    face=int(s.M[c]['face'][y,x])
    ray=surface.raw_rays(s.views[c],np.array([[x,y]]))[0].astype(float)
    return dict(plan,face=face,z=z,xyz=ray[:3]+ray[3:]*z,ray=ray)


def faces_of(s,ids):
    return np.unique(s.incidence[ids].indices)


def neighborhood(s,plan,radius,clip=False):
    # Select an edge-connected component whose vertices remain on the same visible layer.
    c=plan['camera']
    v=s.views[c]
    center=plan['xyz']
    max_d=radius*plan['z']/min(v['K'][0,0],v['K'][1,1])+.025
    near=np.array(s.tree.query_ball_point(center,max_d),dtype=int)
    uv,z=project(v['w2c'],v['K'],s.verts[near])
    possible=near[inside(uv)&(np.linalg.norm(uv-plan['uv'],axis=1)<radius)&(abs(z-plan['z'])<=.020)]
    if not len(possible):
        return None
    seen=surface.cast(s.scene,surface.raw_rays(v,project(v['w2c'],v['K'],s.verts[possible])[0]),s.threads)[0]
    expected=project(v['w2c'],v['K'],s.verts[possible])[1]
    live=possible[abs(seen-expected)<.001]
    if not len(live):
        return None
    # Shared-edge connectivity disallows joining touching but topologically separate layers.
    ids=faces_of(s,live)
    tri=s.faces[ids]
    eligible=(np.isin(tri,live).sum(1)>=2)
    if plan['face'] not in ids[eligible]:
        return None
    edges=collections.defaultdict(list)
    for f,abc in zip(ids[eligible],tri[eligible]):
        for j in range(3):
            edges[tuple(sorted((abc[j],abc[j-1])))].append(f)
    active=set()
    pending=[plan['face']]
    while pending:
        f=pending.pop()
        if f in active:
            continue
        active.add(f)
        abc=s.faces[f]
        for j in range(3):
            pending.extend(edges[tuple(sorted((abc[j],abc[j-1])))])
    active=np.array(sorted(active))
    chosen=np.intersect1d(live,np.unique(s.faces[active]))
    if clip:
        return active
    # Exactly pin every unaffected measured first-hit face, including side observations.
    frozen=s.anchor_faces
    if plan['action']=='joint_repair':
        frozen=frozen[frozen!=plan['face']]
    chosen=np.setdiff1d(chosen,s.pin_vertices if plan['action']!='joint_repair' else np.unique(s.faces[frozen]))
    if not len(chosen):
        return None
    return chosen


def transport(s,plan,faces,ids,newverts):
    c=plan['camera']
    v=s.views[c]
    local=np.asarray(s.gtree.query_ball_point(plan['xyz'],.09),dtype=int)
    xyz=s.G.centers[local]
    uv,z=project(v['w2c'],v['K'],xyz)
    keep=inside(uv)&(np.linalg.norm(uv-plan['uv'],axis=1)<16)
    z0,first,_=surface.cast(s.scene,surface.raw_rays(v,uv[keep]),s.threads)
    ok=(np.abs(z[keep]-z0)<.003)&np.isin(first,faces)
    rows=local[keep][ok]
    if not len(rows):
        return None
    if ids is None:
        return dict(idx=rows,_opacity=np.full((len(rows),1),-35.))
    tri=s.faces[first[ok]]
    before=s.verts[tri]
    after=newverts[np.searchsorted(ids,tri)]
    ray=surface.raw_rays(v,uv[keep][ok])
    center=ray[:,:3]+z0[ok,None]*ray[:,3:]
    du,dv=before[:,1]-before[:,0],before[:,2]-before[:,0]
    au,av=after[:,1]-after[:,0],after[:,2]-after[:,0]
    normal=np.cross(du,dv)
    norm2=(normal**2).sum(1)
    delta=center-before[:,0]
    b1=(np.cross(delta,dv)*normal).sum(1)/norm2
    b2=(np.cross(du,delta)*normal).sum(1)/norm2
    dst=after[:,0]+b1[:,None]*au+b2[:,None]*av
    p=chart.SurfaceDifferential(center,du,dv)
    target=chart.SurfaceDifferential(dst,au,av)
    rotations=Rotation.from_quat(s.rotations[rows][:,[1,2,3,0]]).as_matrix()
    scale=np.exp(s.scales[rows])
    tied=chart.transport_surfels(p,target,s.G.centers[rows],rotations[:,:,:2].transpose(0,2,1),scale,max_parent_offset_m=.003)
    mask=tied.accepted&(np.linalg.norm(tied.centers-s.G.centers[rows],axis=1)>1.e-7)
    if not mask.any():
        return None
    a,b=tied.tangent_axes[mask,0],tied.tangent_axes[mask,1]
    rot=Rotation.from_matrix(np.stack((a,b,np.cross(a,b)),axis=2)).as_quat()[:,[3,0,1,2]]
    return dict(idx=rows[mask],_xyz=tied.centers[mask],_rotation=rot,_scaling=np.log(tied.scales[mask]))


def get_patch(s,plan,action,amount,folder):
    if action in ('mesh_crop','layer_removal'):
        removed=neighborhood(s,plan,float(amount),True)
        if removed is None:
            return None,None,'no_visible_edge_component'
        return Patch(s,folder,removed),None,None
    chosen=neighborhood(s,plan,10)
    if chosen is None:
        return None,None,'pins_or_layer_end_exclude_component'
    c=plan['camera']
    v=s.views[c]
    uv,z=project(v['w2c'],v['K'],s.verts[chosen])
    u=(uv-plan['uv'])/20+.5
    B=chart.compact_basis(u)[0]
    weight=B@np.ones(16)
    changed=chosen[weight>1e-4]
    if not len(changed):
        return None,None,'empty_compact_chart'
    removed=faces_of(s,changed)
    ids=np.unique(s.faces[removed])
    vertices=s.verts[ids].copy()
    direction=plan['ray'][3:]
    direction=direction/np.linalg.norm(direction)
    vertices[np.searchsorted(ids,changed)]+=amount*weight[weight>1e-4,None]*direction
    abc=s.faces[removed]
    before=s.verts[abc]
    after=vertices[np.searchsorted(ids,abc)]
    # Reject a collapsed or orientation-reversed face through the displacement.
    a=np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0])
    b=np.cross(after[:,1]-after[:,0],after[:,2]-after[:,0])
    if np.any((a*b).sum(1)<=0) or np.any(mesh_area(after)<1.e-13):
        return None,None,'face_flip_or_collapse'
    return Patch(s,folder,removed,ids,vertices),(ids,vertices),None
def virtual(s,plan,patch,changed,mask=False):
    c=plan['camera']
    result={}
    if mask:
        # A disappearing, originally visible layer must expose a finite rear surface.
        # Count at least 64 pixels with a >=4 px wide interior (distance to the old contour).
        import cv2
        for name,path in vol.route(s.views,c):
            footprints=[]
            for cam in path:
                uv,z=project(cam['w2c'],cam['K'],plan['xyz'][None])
                if not inside(uv)[0]:
                    footprints.append([0,0])
                    continue
                pix=vol.grid(np.rint(uv[0]).astype(int),18)
                rays=surface.raw_rays(cam,pix)
                z,f,_=surface.cast(s.scene,rays,s.threads)
                after=patch.cast(rays,(z,f))[0]
                hit=np.isin(f,patch.removed)&inside(pix)&(after>z+.005)
                width=cv2.distanceTransform(np.pad(hit.reshape(37,37).astype(np.uint8),1),cv2.DIST_L2,5)
                footprints.append([int(hit.sum()),float(width.max())])
            result[name]=dict(max_footprint=max(p[0] for p in footprints),
                              frames=[i+1 for i,(n,gap) in enumerate(footprints) if n>=64 and gap>=4])
        return result
    ids,new=changed
    tri=s.faces[patch.removed]
    points=s.verts[tri].mean(1)
    moves=new[np.searchsorted(ids,tri)].mean(1)
    selected=np.flatnonzero(np.linalg.norm(moves-points,axis=1)>.005)
    if not len(selected):
        return result
    a,b,faces=points[selected],moves[selected],patch.removed[selected]
    for name,path in vol.route(s.views,c):
        hits=np.zeros(len(a),int)
        frames=[]
        maximum=0.
        for i,cam in enumerate(path):
            uv,za=project(cam['w2c'],cam['K'],a)
            xy,zb=project(cam['w2c'],cam['K'],b)
            sep=np.linalg.norm(uv-xy,axis=1)
            live=inside(uv)&inside(xy)
            maximum=max(maximum,float(sep[live].max(initial=0.)))
            q=np.flatnonzero(live&(sep>=4))
            if not len(q):
                continue
            da,fa,_=surface.cast(s.scene,surface.raw_rays(cam,uv[q]),s.threads)
            db,fb=patch.cast(surface.raw_rays(cam,xy[q]))
            ok=(fa==faces[q])&(fb==faces[q])&(abs(da-za[q])<.0002)&(abs(db-zb[q])<.0002)
            hits[q[ok]]+=1
            if ok.any():
                frames.append(i+1)
        result[name]=dict(frames=frames,peak_gap_px=maximum,same_identity_frames=hits.max(initial=0))
    return result


def try_slot(s,plan,folder,action,value):
    folder.mkdir()
    result=dict(action=action,value=value,query=False,commit=False,
                exported=False,different=False,protected=False,ideal=False,rollback=False,failures=[])
    fail=result['failures']
    patch,changed,error=get_patch(s,plan,action,value,folder)
    if error:
        fail.append(error)
        return result
    allowed=(plan['camera'],plan['ray']) if plan['action'] in ('mesh_crop','joint_repair') else None
    m=patch.guard(allowed)
    x,y=plan['uv']
    c=plan['camera']
    local=vol.grid([x,y],12)
    local=local[inside(local)]
    rays=surface.raw_rays(s.views[c],local)
    z0,f0,_=surface.cast(s.scene,rays,s.threads)
    z1,f1=patch.cast(rays,(z0,f0))
    changed_depth=(np.abs(z1-z0)>.005)&np.isfinite(z1)&np.isfinite(z0)
    center=np.flatnonzero((local==[x,y]).all(1))[0]
    area=mesh_area(s.verts[s.faces[patch.removed]]).sum()*1.e6
    result.update(affected_faces=len(patch.removed),parent_area_mm2=area,mesh_change_sha=patch.digest,
                  mesh_guard=m,changed_depth_pixels=int(changed_depth.sum()),
                  lost_hit=int((np.isfinite(z0)&~np.isfinite(z1)).sum()),
                  center_before_m=z0[center],center_after_m=z1[center],first_before=f0[center],first_after=f1[center])
    if not m['pass_M']:
        fail.append('measured_mesh_replay')
    distinct=bool(changed_depth[center])
    if action=='layer_removal':
        distinct=bool(changed_depth.sum()>=64)
    elif action=='mesh_crop':
        distinct=bool(changed_depth[center] and m['repaired'])
    elif changed is not None:
        ids,vertices=changed
        faces=s.faces[patch.removed]
        old,new=s.verts[faces],vertices[np.searchsorted(ids,faces)]
        def normal(tri):
            n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            return n/np.linalg.norm(n,axis=1)[:,None]
        angle=np.degrees(np.arccos(np.clip((normal(old)*normal(new)).sum(1),-1,1)))
        pivot=(patch.removed==plan['face'])
        turn=float(angle[pivot].max(initial=0))
        result.update(pivot_turn_deg=turn,peak_turn_deg=angle.max(initial=0))
        if f1[center]!=plan['face']:
            fail.append('target_switched_face')
        distinct=distinct or (turn>5 and f1[center]==plan['face'])
    result['different']=distinct
    if not distinct:
        fail.append('no_replayed_physical_difference')
    if action=='mesh_crop':
        result.update(gaussian_guard='identical_parent',gaussian_rows=0,rollback=True,
                      exported=True,protected=m['pass_M'])
        fail.append('real_repair_not_a_competing_prior')
    else:
        try:
            edits=transport(s,plan,patch.removed,*(changed if changed is not None else (None,None)))
        except (ValueError,np.linalg.LinAlgError,FloatingPointError):
            fail.append('unstable_covariance_transport')
            edits=None
        if edits is None:
            fail.append('no_attached_gaussian')
        else:
            g,after=s.G.replay(edits,folder/'gaussian-delta.npz')
            changed_g=abs(after[c]['z'][local[:,1],local[:,0]]-
                          s.G.parent[c]['z'][local[:,1],local[:,0]])>.005
            result.update(gaussian_rows=len(edits['idx']),gaussian_guard=g,
                          shared_changed_pixels=int((changed_depth & changed_g).sum()),exported=True,
                          rollback=g['rollback_rows_shared'],protected=m['pass_M'] and g['pass_work_prefix'] and g['native']['passes'])
            if not g['native']['passes']:
                fail.append('native_appearance_or_prefix_violation')
            if not g['pass_work_prefix']:
                fail.append('measured_gaussian_replay')
            if not np.any(changed_depth&changed_g):
                fail.append('no_common_first_hit_response')
    # Readability is tested on surviving M geometry even if its linked G is not eligible.
    if m['pass_M'] and distinct and action not in ('mesh_crop','joint_repair'):
        result['trajectory']=virtual(s,plan,patch,changed,action=='layer_removal')
        result['ideal']=any(row.get('same_identity_frames',len(row['frames']))>=2
                            for row in result['trajectory'].values())
        if not result['ideal']:
            fail.append('no_two_frame_ideal_separation')
    if action=='joint_repair':
        fail.append('real_repair_not_a_competing_prior')
    if not fail:
        result['materialized']=patch.materialize()
        if result['materialized']['replay_mismatches']:
            fail.append('delta_full_ply_mismatch')
        else:
            fail.append('requires_native_G_and_layer_closure')
    return result


def prepare(a,s):
    path=root(a.da3/f'scan{s.scan}'/'primary.json')
    receipt=surface.read(path)
    with np.load(surface.verified(root(path.with_suffix('.npz')),receipt['npz_sha256']),allow_pickle=False) as data:
        s.model={k:data[k] for k in ('views','depth_z','valid','scale_multiplier','K_work_256','K_input',
                    'K_processed','w2c_input','w2c_returned','input_to_processed','work_to_processed')}
    b4.verify_native(a.r3,s.scan,receipt,s.model,s.views)
    s.identity.update(da3_sha256=receipt['npz_sha256'])
    write(s.folder/'identity.json',s.identity)
    s.measure={}
    s.tree=cKDTree(s.verts)
    s.gtree=cKDTree(s.G.centers)
    s.rotations=s.G.arrays['_rotation'].cpu().numpy().astype(float)
    s.scales=s.G.arrays['_scaling'].cpu().numpy().astype(float)
    s.incidence=csr_matrix((np.ones(s.faces.size,np.uint8),(s.faces.ravel(),np.repeat(
        np.arange(len(s.faces),dtype=np.int32),3))),shape=(len(s.verts),len(s.faces)))
    s.anchor_faces=np.unique(np.concatenate([f[f>=0] for _,_,f in s.book.values()]))
    s.pin_vertices=np.unique(s.faces[s.anchor_faces])
    s.b2guard=b3.b2.captured_guard(s.scene,s.obs,s.views,0,s.threads)
    for c in VIEWS:
        rays,z,lo,hi=s.b2guard[c]
        f=surface.cast(s.scene,rays,s.threads)[1]
        s.measure[c]=(rays,z,f,lo,hi)


def attempt(s,t):
    folder=s.folder/t['task_id']
    folder.mkdir()
    plan=point_on_parent(s,t)
    result=dict(task_id=t['task_id'],stratum=t['stratum'],plan=plan,slots={},B3=[],B4=[])
    if t['stratum']=='inter_anchor_shape':
        # R5 single triangle with the A0 re-intersection. Its two arms are also judged one-sided.
        if 'face' in plan:
            rebased=dict(t,center_mesh_face=plan['face'])
            ref=b3.attempt(rebased,s.mesh,s.scene,s.views,s.b2guard,s.book,folder/'single',s.threads)
            result['single']=ref
            result['one_sided']=sum(r['real_intervals_pass'] and r['anchor_replay_pass'] and r['reference_probe_pass']
                                    for r in ref.get('arms',{}).values())
    if 'abort' in plan:
        return result
    action=plan['action']
    if action=='mesh_crop':
        pair=[(action,3),(action,8)]
    elif action=='joint_repair':
        sign=1 if plan['M_early'] else -1
        pair=[(action,sign*.006),(action,sign*.010)]
    elif t['stratum']=='inter_anchor_shape':
        pair=[('chart',-.006),('chart',.006)]
    else:
        pair=[('layer_removal',10),('chart',-.006)]
    c=plan['camera']
    d=sample_prior(s.model,c,plan['uv'])
    result['DA3_depth_m']=d
    shift=(d-plan['z'])*np.linalg.norm(plan['ray'][3:])
    b4pair=list(pair)
    if action!='mesh_crop' and np.isfinite(d) and abs(shift)>.005:
        proposal=float(np.clip(shift,-.010,.010))
        if action!='joint_repair' or (proposal>0)==plan['M_early']:
            k=0 if t['stratum']=='inter_anchor_shape' and proposal<0 else 1
            b4pair[k]=(action,proposal)
    result['DA3_replaced']=b4pair!=pair
    alternatives=[]
    for name,items in [('B3',pair),('B4',b4pair)]:
        for entry in items:
            if entry not in alternatives:
                alternatives.append(entry)
            slot='trial'+str(alternatives.index(entry))
            result[name].append(slot)
            if slot not in result['slots']:
                data=try_slot(s,plan,folder/slot,*entry)
                write(folder/slot/'report.json',data)
                result['slots'][slot]=data
    return result


def summary(rows):
    counts=collections.Counter(registered=len(rows))
    failures=collections.Counter()
    for r in rows:
        counts[r['stratum']]+=1
        counts['one_side_M_pass']+=int(bool(r.get('one_sided')))
        counts['DA3_replaced']+=int(r.get('DA3_replaced',False))
        if 'abort' in r['plan']:
            failures[r['plan']['abort']]+=1
        for kind in ('B3','B4'):
            options=[r['slots'][k] for k in r[kind]]
            for field in ('different','protected','ideal','exported','rollback','query'):
                counts[kind+'_'+field]+=int(any(v[field] for v in options))
            counts[kind+'_protected_and_distinct']+=int(any(v['protected'] and v['different'] for v in options))
            counts[kind+'_joint_preliminary']+=int(any('requires_native_G_and_layer_closure' in v['failures'] for v in options))
            counts[kind+'_G_M_common']+=int(any(v.get('shared_changed_pixels',0)>0 for v in options))
            if kind=='B3':
                failures.update(set(f for v in options for f in v['failures']))
    return dict(counts=counts,B3_task_nonexclusive=failures)


def main():
    a=vol.begin()
    result=dict(code=surface.sha(Path(__file__)),shared_code=surface.sha(Path(vol.__file__)),
                policy=POLICY,scans={},scope='A0 rebind of measured tasks. All changes on copies. Input-only.')
    write(a.out/'summary.json',result)
    for scan in a.scan:
        start=time.monotonic()
        s=vol.Source(a,scan)
        prepare(a,s)
        rows=[]
        for task in s.tasks:
            if time.monotonic()-start>POLICY['scene_budget_s']:
                raise TimeoutError('Use checkpointed per-task reports, scene budget reached')
            row=attempt(s,task)
            rows.append(row)
            write(s.folder/task['task_id']/'result.json',row)
            print(task['task_id'],row['plan'].get('abort',row['plan']['action']),
                  [v['failures'] for v in row['slots'].values()],flush=True)
        totals=summary(rows)
        totals['seconds']=time.monotonic()-start
        write(s.folder/'results.json',dict(identity=s.identity,summary=totals,rows=rows))
        result['scans'][scan]=totals
        write(a.out/'summary.json',result)
        print('6D',scan,totals,flush=True)
        del s


if __name__=='__main__':
    main()
