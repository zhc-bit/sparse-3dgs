"""Real-input 6E. Register a bounded exploration volume even if its center has no surface.
All proposals are copies. Only cameras 22,25,28 are read. No photo/scan score enters the search.
"""
import argparse
import collections
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import r4_c5_prefix as prefix, r4_c6_gaussian_readout as camera
from . import r5_b4_da3_audit as b4
from . import r5_b3_weak_shape as b3
from . import r4_c4_local_mesh as local

surface, prior, census = b4.surface, b4.prior, b4.census
project, inside = prior.project, prior.inside
VIEWS = census.VIEWS
POLICY = dict(per_scene=8, independent_m=.03, edge_gap_m=.020,
              depth_samples=3, inside_anchor_box_quantiles=[.01,.99],
              cone_half_px=5, min_footprint_px=64, min_frames=2, min_shift_px=4,
              min_angle_deg=1., guard_m=.0002, prefix=.05, floor=.50, floor_drop=.05,
              trajectories=['left','right','up','down','arc-left','arc-right'], steps=16,
              max_camera_offset_m=.25, scale=1., seed=None, timeout_s_per_scene=1800)


def clean(x):
    if isinstance(x, dict):
        return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x,np.generic):
        x=x.item()
    return None if isinstance(x,float) and not np.isfinite(x) else x


def write(path, value):
    surface.put(path, clean(value))


def root(path):
    return census.verify_path(census.ROOT, path)


def begin(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('r3','r4','official','evidence','da3','census','out'):
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--scan',type=int,nargs='+',default=census.SCANS,choices=census.SCANS)
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(argv)
    a.out=census.verify_path(census.ROOT,a.out,strict=False)
    for field in ('r3','r4','official','evidence','da3','census'):
        value=root(getattr(a,field))
        if value==a.out or value in a.out.parents:
            p.error('Output must be independent from sealed inputs')
        setattr(a,field,value)
    if a.out.exists() or a.threads<1 or len(set(a.scan))!=len(a.scan):
        p.error('Use a fresh output, unique development scans and positive thread count')
    a.out.mkdir(parents=True)
    return a


def interval_map(obs):
    # A fractional measured correspondence cannot be pasted onto the nearest
    # renderer pixel. Recompute the optical interval on that pixel's own ray,
    # retaining all its original observations and their 1.5-pixel boxes.
    xy=np.rint(obs['anchor_uv']).astype(int)
    keep=(obs['status']==0)&inside(xy)
    side=obs['anchor_sides'].astype(bool)
    lo=np.zeros(65536)
    hi=np.full(65536,np.inf)
    R=obs['w2c'][:3,:3]
    origin=np.linalg.solve(R,-obs['w2c'][:3,3])
    for bits in ((True,False),(False,True),(True,True)):
        present=np.asarray(bits)
        rows=np.flatnonzero(keep&(side==present).all(1))
        if not len(rows):
            continue
        obsxy=np.concatenate((obs['anchor_uv'][rows,None],obs['anchor_side_uv'][rows][:,present]),axis=1)
        K=np.concatenate((obs['K'][None],obs['side_K'][present]))
        T=np.concatenate((obs['w2c'][None],obs['side_w2c'][present]))
        directions=np.c_[xy[rows],np.ones(len(rows))]@np.linalg.inv(obs['K']).T@np.linalg.inv(R).T
        low,high,good=prefix.base.rays_to_intervals(origin,directions,obsxy,K,T)
        keys=xy[rows[good],1]*256+xy[rows[good],0]
        np.maximum.at(lo,keys,low[good])
        np.minimum.at(hi,keys,high[good])
    valid=(lo>0)&np.isfinite(hi)&(hi>=lo)
    selected=np.flatnonzero(valid)
    return np.c_[selected%256,selected//256],lo[valid],hi[valid]


def guard_g(before,after):
    total=collections.Counter()
    for c in VIEWS:
        p,q=before[c],after[c]
        lo=p['front']
        band=p['band']
        legal=(lo<=.05)&(band>=.5)
        f,b=q['front'],q['band']
        eps=3.e-6
        total.update(dict(rays=len(lo),protected=legal.sum(),
                          new_front=((f>.05+eps)&(f>lo+eps)).sum(),
                          protected_lost=(legal & ((f>.05+eps)|(b+eps<np.maximum(.5,band-.05)))).sum(),
                          increased_band_deficit=((b+eps<np.minimum(.5,band)) & ~legal).sum(),
                          alpha_changed=(np.abs(p['alpha']-q['alpha'])>eps).sum(),
                          rgb_changed=(np.abs(p['rgb']-q['rgb']).max(0)>1/255).sum(),
                          depth_changed=((np.abs(p['z']-q['z'])>.0002) |
                                         (np.isfinite(p['z'])!=np.isfinite(q['z']))).sum()))
    ok=not any(total[x] for x in ('new_front','protected_lost','increased_band_deficit'))
    return dict(total,pass_work_prefix=ok)


class Gaussian:
    fields=('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity')

    def __init__(self,a,checkpoint,views,obs,scan):
        import torch
        runtime=root(a.r4/'c4-surface/prefix/runtime')
        rev=subprocess.check_output(['git','-C',str(a.official),'rev-parse','HEAD'],text=True).strip()
        if rev!=camera.PIN:
            raise ValueError('Unpinned official renderer')
        sys.path[:0]=[str(runtime),str(root(a.official/'2d-gaussian-splatting')),str(a.official)]
        from diff_surfel_rasterization import _C
        from gaussian_renderer import GaussianModel,render
        if runtime not in Path(_C.__file__).resolve().parents:
            raise ValueError('Require the archived exact-prefix build')
        self.library=surface.sha(Path(_C.__file__))
        self.render=prefix.prefix_renderer(render)
        self.torch=torch
        self.pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=1.,debug=False)
        self.bg=torch.zeros(3,dtype=torch.float32,device='cuda')
        state,it=torch.load(checkpoint,map_location='cuda')
        if int(it)!=7000 or len(state)!=12:
            raise ValueError('Expected a 7000-step MAtCha checkpoint')
        self.pc=GaussianModel(int(state[0]))
        self.pc.active_sh_degree=int(state[0])
        self.arrays={key:val.detach() for key,val in zip(self.fields,state[1:7])}
        self.centers=self.arrays['_xyz'].cpu().numpy().astype(float)
        self.mip=None
        self.reset()
        self.views=views
        self.build_native(a,scan)
        self.cal={c:camera.calibrated_camera(views[c],torch,256,256) for c in VIEWS}
        self.bounds={}
        for c in VIEWS:
            xy,lo,hi=interval_map(obs[c])
            self.bounds[c]=(xy,prefix.bounds_map(range(len(lo)),xy,lo,hi,256,256))
        self.parent=self.capture()
        z=guard_g(self.parent,self.capture())
        if not z['rays'] or z['depth_changed'] or z['alpha_changed'] or z['rgb_changed'] or not z['pass_work_prefix']:
            raise ValueError('Zero action failed at 256: '+str(z))
        self.zero=z

    def build_native(self,a,scan):
        # The official checkpoint tuple omits MIP. Recreate it just as a resumed trainer does.
        from scene.colmap_loader import read_extrinsics_binary,read_intrinsics_binary
        from scene.dataset_readers import readColmapCameras
        from utils.camera_utils import loadCam
        site=root(a.r3/'e2'/f'scan{scan}')
        cfg=camera.model_config(root(site/'models/shared_native/cfg_args'))
        native=root(site/'native')
        source=surface.read(root(native/'round2-sfm.json'))['artifacts']
        def checked(name):
            return str(surface.verified(root(native/name),source[name]))
        e=read_extrinsics_binary(checked('sparse/0/images.bin'))
        k=read_intrinsics_binary(checked('sparse/0/cameras.bin'))
        frames={}
        for c in VIEWS:
            selected={i:cam for i,cam in e.items() if int(Path(cam.name).stem)==c}
            checked(f'images/{c:06d}.png')
            info,=readColmapCameras(selected,k,str(root(native/cfg.images)))
            frames[c]=loadCam(cfg,c,info,1.)
        self.native=frames
        protocol=surface.read(root(a.r4/'replay-optimizer'/f'scan{scan}'/'protocol.json'))
        use='--use_mip_filter' in protocol['argv']
        if use:
            self.pc.set_mip_filter(True)
            with self.torch.no_grad():
                self.pc.compute_mip_filter(cameras=list(self.native.values()))
            self.mip=self.pc.mip_filter.detach().clone()
        track=prefix.base.Proxy(a.r3,a.evidence,scan,a.out,'measure')
        self.native_bounds={}
        self.native_parent={}
        baseline=root(a.r4/'c4-surface/c5-prefix'/f'scan{scan}'/'measure')
        receipt=surface.read(root(baseline/'complete.json'))
        fixed=surface.verified(root(baseline/'fixed-input-events.npz'),receipt['fixed_events_sha256'])
        replay=[]
        with np.load(fixed,allow_pickle=False) as archive:
            for c,cam in frames.items():
                rows,xy,lo,hi=prefix.guarded_rays(cam,track.data[c])
                self.native_bounds[c]=(xy,prefix.bounds_map(rows,xy,lo,hi,cam.image_width,cam.image_height))
                p=self.one(cam,self.native_bounds[c][1])
                for group in ('active_near','protected'):
                    key=f'{c}_{group}_'
                    x,y=archive[key+'xy'].T
                    if len(x):
                        replay.extend([abs(p['front'][y,x]-archive[key+'parent_lower_mass']).max(),
                                       abs(p['front'][y,x]+p['band'][y,x]-archive[key+'parent_upper_mass']).max()])
                self.native_parent[c]=self.compact(p,xy)
        self.native_audit=dict(use_mip=use,max_prefix_replay_error=max(replay,default=0.),
                               total=sum(len(xy) for xy,_ in self.native_bounds.values()))
        if self.native_audit['max_prefix_replay_error']>5.e-6:
            raise ValueError('Parent does not replay the A0 prefix mass: '+str(self.native_audit))

    def compact(self,pkg,xy):
        for key in ('front','band'):
            pkg[key]=pkg[key][xy[:,1],xy[:,0]]
        return pkg

    def native_guard(self):
        after={c:self.compact(self.one(self.native[c],bound),xy) for c,(xy,bound) in self.native_bounds.items()}
        result=guard_g(self.native_parent,after)
        result['pass_native_prefix']=result.pop('pass_work_prefix')
        result['max_rgb']=max(float(np.abs(after[c]['rgb']-self.native_parent[c]['rgb']).max()) for c in VIEWS)
        result['max_alpha']=max(float(np.abs(after[c]['alpha']-self.native_parent[c]['alpha']).max()) for c in VIEWS)
        result['passes']=result['pass_native_prefix'] and result['max_rgb']<=.15 and result['max_alpha']<=.10
        return result

    def reset(self):
        if self.mip is not None:
            self.pc.mip_filter=self.mip
        for key,value in self.arrays.items():
            setattr(self.pc,key,value)

    def swap(self,edits):
        self.reset()
        torch=self.torch
        idx=edits.get('idx')
        if idx is not None:
            rows=torch.as_tensor(idx,dtype=torch.long,device='cuda')
        for key in self.fields:
            if key not in edits:
                if idx is None:
                    raise ValueError('Incomplete new Gaussian record')
                continue
            raw=self.arrays[key]
            changed=torch.as_tensor(np.ascontiguousarray(edits[key]),device='cuda',dtype=raw.dtype)
            if changed.shape[1:]!=raw.shape[1:] or not torch.isfinite(changed).all():
                raise ValueError('Invalid changed Gaussian row')
            if idx is None:
                merged=torch.cat((raw,changed),dim=0)
            else:
                merged=raw.clone()
                merged[rows]=changed
            setattr(self.pc,key,merged)
        if idx is None and self.mip is not None:
            with torch.no_grad():
                self.pc.compute_mip_filter(cameras=list(self.native.values()))
            self.pc.mip_filter[:len(self.mip)]=self.mip

    def one(self,cam,bounds=None):
        with self.torch.no_grad():
            pkg=self.render(cam,self.pc,self.pipe,self.bg,prefix_bounds=bounds)
            alpha=pkg['rend_alpha'][0].cpu().numpy()
            z=pkg['surf_depth'][0].cpu().numpy()
            if not np.isfinite(z).all() or not np.isfinite(alpha).all():
                raise ValueError('Non-finite GPU readout')
            result=dict(alpha=alpha,z=np.where((z>0)&(alpha>=.5),z,np.nan),
                        rgb=pkg['render'].cpu().numpy())
            if bounds is not None:
                result.update(front=pkg['prefix_lower'].cpu().numpy(),
                              band=(pkg['prefix_upper']-pkg['prefix_lower']).cpu().numpy())
            return result

    def capture(self):
        captured={}
        for c in VIEWS:
            xy,bounds=self.bounds[c]
            pkg=self.one(self.cal[c],bounds)
            for key in ('front','band'):
                pkg[key]=pkg[key][xy[:,1],xy[:,0]]
            captured[c]=pkg
        return captured

    def replay(self,edits,path):
        surface.npz_atomic(path,**edits)
        with np.load(path,allow_pickle=False) as f:
            self.swap({k:f[k] for k in f.files})
        try:
            values=self.capture()
            guard=guard_g(self.parent,values)
            guard['native']=self.native_guard()
        finally:
            self.reset()
        guard.update(delta_sha256=surface.sha(path),
                     rollback_rows_shared=all(getattr(self.pc,k) is v for k,v in self.arrays.items()))
        return guard,values


def grid(center,r):
    return np.indices((2*r+1,2*r+1))[::-1].reshape(2,-1).T-r+np.asarray(center)


class Source:
    def __init__(self,a,scan):
        self.scan,self.threads,self.folder=scan,a.threads,a.out/f'scan{scan}'
        self.folder.mkdir()
        old,digest,views,obs,src,evidence=local.load_frozen(a.r3,a.evidence,scan,census.ROOT)
        self.views,self.obs=views,obs
        import cv2
        raw=b4.da3_pilot.load_scene(a.r3,scan)
        self.gray={cid:cv2.resize(cv2.imread(str(path),cv2.IMREAD_GRAYSCALE),(256,256),interpolation=cv2.INTER_AREA) for cid,path in zip(VIEWS,raw['images'])}
        row=surface.read(root(a.census/'summary.json'))['scans'][str(scan)]
        sealed=surface.read(surface.verified(root(a.census/row['path']),row['sha256']))
        if [sealed[k] for k in ('parent_ply_sha256','source_sha256','evidence_sha256')]!=[digest,src,evidence]:
            raise ValueError('R5 census evidence does not match')
        self.tasks=[t for name in census.CATEGORIES for t in sealed['strata'][name]['tasks']]
        if any(t['task_id']!=f"{scan}-{name}-{i:02}" for name in census.CATEGORIES
               for i,t in enumerate(sealed['strata'][name]['tasks'])):
            raise ValueError('Noncanonical R5 location IDs')
        tag=f'scan{scan}'
        audited=surface.read(root(a.census.parent/'A-baseline-audit/manifest.json'))['scans'][tag]['A0']
        self.ply=surface.verified(root(a.r4/'continuation-control'/tag/'parent7000/tetra_mesh_binary_search_7.ply'),
                                  audited['ply_parent_sha256'])
        self.checkpoint=surface.verified(root(a.r4/'replay-optimizer'/tag/'chkpnt7000.pth'),
                                         audited['optimizer_parent_sha256'])
        self.identity=dict(scan=scan,old_task_sha256=row['sha256'],old_ply_sha256=digest,
                           parent_ply_sha256=audited['ply_parent_sha256'],same_parent_mesh=digest==audited['ply_parent_sha256'],
                           checkpoint=str(self.checkpoint),parent_ply=str(self.ply),
                           checkpoint_sha256=audited['optimizer_parent_sha256'],evidence_sha256=evidence,inputs_sha256=src,
                           views=VIEWS,work_grid=256,source_only=True)
        write(self.folder/'identity.json',self.identity)
        self.mesh,self.scene=surface.mesh_scene(self.ply,a.threads)
        self.verts,self.faces=np.asarray(self.mesh.vertices),np.asarray(self.mesh.triangles)
        self.G=Gaussian(a,self.checkpoint,views,obs,scan)
        self.M={}
        self.recast={}
        for c in VIEWS:
            rays=surface.raw_rays(views[c],grid([128,128],128).reshape(257,257,2)[:256,:256].reshape(-1,2))
            z,face,_=surface.cast(self.scene,rays,a.threads)
            self.M[c]=dict(z=z.reshape(256,256),face=face.reshape(256,256))
        for task in self.tasks:
            c,uv=task['camera'],task['uv']
            x,y=uv
            z=self.M[c]['z'][y,x]
            ray=surface.raw_rays(views[c],np.array([uv]))[0]
            world=ray[:3]+ray[3:]*z
            self.recast[task['task_id']]=dict(camera=c,uv=uv,old_center=task['world_m'],world_m=world,
                                             new_face=int(self.M[c]['face'][y,x]),depth_m=z,
                                             shift_m=np.linalg.norm(world-task['world_m']))
        self.identity.update(working_prefix_library_sha=self.G.library,n_gaussians=len(self.G.centers),
                             zero_action=self.G.zero,native_audit=self.G.native_audit,registered=len(self.tasks))
        write(self.folder/'identity.json',self.identity)
        write(self.folder/'recast.json',self.recast)
        surface.npz_atomic(self.folder/'parent-work.npz',**{f'{c}_{key}':val for c in VIEWS
            for key,val in dict(m_depth=self.M[c]['z'],face=self.M[c]['face'],g_depth=self.G.parent[c]['z'],
                                alpha=self.G.parent[c]['alpha']).items()})
        self.book=b3.collect_anchors(self.scene,views,obs,a.threads)


def pose_center(v):
    p=v['w2c']
    return -p[:3,:3].T@p[:3,3]


def route(views,c):
    src=views[c]
    center=pose_center(src)
    baseline=min(.25,max(np.linalg.norm(pose_center(v)-center) for v in views.values())*.5)
    for j,name in enumerate(POLICY['trajectories']):
        dx,dy=[(-1,0),(1,0),(0,-1),(0,1),(-1,0),(1,0)][j]
        path=[]
        for i in range(1,16):
            t=i/15
            p=src['w2c'].copy()
            shift=np.array([dx*t,dy*t,0.])*baseline
            if j>=4:
                # Keep the median input-anchor depth near the center of a circular orbit.
                focus=max(.10,float(np.median(src['anchor_z_m'])))
                theta=np.arctan2(shift[0],focus)
                rot=Rotation.from_rotvec(np.array([0.,theta,0.])).as_matrix()
                shift=[focus*np.sin(theta),0.,focus*(1-np.cos(theta))]
                p[:3,:3]=rot@p[:3,:3]
            p[:3,3]=-p[:3,:3]@(center+src['w2c'][:3,:3].T@shift)
            path.append(dict(w2c=p,K=src['K']))
        yield name,path


def triangulate(v,w,uv,xy):
    a,b=surface.raw_rays(v,uv).astype(float),surface.raw_rays(w,xy).astype(float)
    da=a[:,3:]/np.linalg.norm(a[:,3:],axis=1)[:,None]
    db=b[:,3:]/np.linalg.norm(b[:,3:],axis=1)[:,None]
    dot=(da*db).sum(1)
    diff=b[:,:3]-a[:,:3]
    den=np.maximum(1-dot*dot,1.e-12)
    sa=((diff*da).sum(1)-dot*(diff*db).sum(1))/den
    sb=(dot*(diff*da).sum(1)-(diff*db).sum(1))/den
    pts=.5*(a[:,:3]+sa[:,None]*da+b[:,:3]+sb[:,None]*db)
    return pts,np.degrees(np.arccos(np.clip(dot,-1.,1.))), (sa>0)&(sb>0)


def serialize_mesh(path,xyz,faces,n):
    import open3d as o3d
    path.parent.mkdir(parents=True,exist_ok=True)
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.ascontiguousarray(xyz,dtype=float)),
                                   o3d.utility.Vector3iVector(np.ascontiguousarray(faces,dtype=np.int32)))
    part=path.with_suffix('.partial.ply')
    if not o3d.io.write_triangle_mesh(str(part),mesh):
        raise RuntimeError('Failed to serialize surface')
    m,scene=surface.mesh_scene(part,n)
    np.testing.assert_array_equal(np.asarray(m.vertices),xyz)
    np.testing.assert_array_equal(np.asarray(m.triangles),faces)
    part.replace(path)
    return scene


def add_surfels(G,xyz,view,z):
    # Constant gray is a hypothesis. No hidden texture is supplied to this test.
    n=len(xyz)
    f=view['K'][[0,1],[0,1]]
    scale=.7*z/f
    quat=Rotation.from_matrix(view['w2c'][:3,:3].T.copy()).as_quat()[[3,0,1,2]]
    return dict(_xyz=xyz,_rotation=np.tile(quat,(n,1)),_scaling=np.tile(np.log(scale),(n,1)),
                _features_dc=np.zeros((n,1,3)),_opacity=np.full((n,1),np.log(.95/.05)),
                _features_rest=np.zeros((n,*G.arrays['_features_rest'].shape[1:])))


def square(view,uv,z):
    # 11x11 grid with a common 10x10 pixel planar chart, triangulated in the source view.
    rays=surface.raw_rays(view,grid(uv,5)).astype(float)
    xyz=rays[:,:3]+z*rays[:,3:]
    ids=np.arange(121).reshape(11,11)[:-1,:-1].ravel()
    faces=np.vstack([np.c_[ids,ids+1,ids+12],np.c_[ids,ids+12,ids+11]])
    return xyz,faces


def depth_bounds(origin,direction,box):
    if np.any((np.abs(direction)<1.e-12)&((origin<box[0])|(origin>box[1]))):
        return None
    live=np.abs(direction)>=1.e-12
    intersections=(box[:,live]-origin[live])/direction[live]
    lo=max(.01,intersections.min(0).max())
    hi=intersections.max(0).min()
    return (lo,hi) if hi>lo else None


def enumerate_cones(s):
    import cv2
    anchors=np.concatenate([v['anchor_xyz_world_m'][v['status']==0] for v in s.obs.values()])
    if not len(anchors):
        return [],dict(reason='no_measured_metric_box')
    box=np.quantile(anchors,[.01,.99],axis=0)
    old=[np.asarray(t['world_m']) for t in s.tasks]
    old.extend(row['world_m'] for row in s.recast.values() if np.isfinite(row['depth_m']))
    pools={True:[],False:[]}
    audit=collections.Counter()
    for c in VIEWS:
        obs=s.obs[c]
        valid=np.flatnonzero((obs['status']==0)&obs['anchor_sides'].any(1))
        if len(valid)<4:
            continue
        tree=cKDTree(obs['anchor_uv'][valid])
        z=s.M[c]['z']
        g=s.G.parent[c]['z']
        rgb=s.gray[c]
        boundary=cv2.Canny(rgb,35,90)>0
        # Prioritize an observed near side, then look along the empty or occluded side.
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            shifted=np.roll(z,(-dy,-dx),axis=(0,1))
            discontinuity=np.isfinite(z)&(~np.isfinite(shifted)|(shifted-z>.020))
            y,x=np.where(discontinuity&boundary)
            for px,py in sorted(zip(x,y))[::2]:
                if not (13<=px<243 and 13<=py<243):
                    continue
                edge=np.asarray([px,py])
                dist,indices=tree.query(edge,k=4)
                if dist[0]>6 or dist[-1]>24:
                    continue
                witnesses=valid[indices]
                near=z[py,px]
                support=(obs['lower_z_m'][witnesses]-.005<=near)&(obs['upper_z_m'][witnesses]+.005>=near)
                if not support.any():
                    continue
                for sign in (1,-1):
                    uv=edge+sign*6*np.asarray([dx,dy])
                    u,v=uv
                    empty=bool(not np.isfinite(z[v,u]) and not np.isfinite(g[v,u]))
                    if sign>0 and not empty:
                        continue
                    if sign<0 and (empty or not np.isfinite(z[v,u]) or abs(z[v,u]-near)>.02):
                        continue
                    ray=surface.raw_rays(s.views[c],uv[None])[0].astype(float)
                    bounds=depth_bounds(ray[:3],ray[3:],box)
                    if not bounds:
                        continue
                    lo,hi=bounds
                    lo=max(lo,near+.020)
                    if hi-lo<.010:
                        continue
                    # Sample interior, keep only planes whose four corners fit the metric volume.
                    depths=lo+(hi-lo)*np.array([.20,.50,.80])
                    r=surface.raw_rays(s.views[c],uv[None]+np.array([[-5,-5],[5,-5],[-5,5],[5,5]])).astype(float)
                    corners=r[None,:,:3]+depths[:,None,None]*r[None,:,3:]
                    fits=((corners>=box[0])&(corners<=box[1])).all((1,2))
                    if not fits.any():
                        continue
                    depths=depths[fits]
                    mid=ray[:3]+ray[3:]*np.median(depths)
                    audit['qualified_before_dedup']+=1
                    if min((np.linalg.norm(p-mid) for p in old),default=np.inf)<.03:
                        audit['overlap_old']+=1
                        continue
                    pools[empty].append(dict(camera=c,uv=uv,edge=edge,near=near,witness=witnesses,
                                             empty=empty,xyz=mid,depths=depths,axis=[dx,dy],score=float(dist.mean())))
    # Half quota for no-parent-center cases. Return spare slots to the other stratum.
    selected=[]
    for empty,n in ((True,4),(False,8),(True,8)):
        for t in sorted(pools[empty],key=lambda r:(r['score'],r['camera'],*r['uv'])):
            if len(selected)>=n:
                break
            if any(np.linalg.norm(t['xyz']-x['xyz'])<.03 for x in selected):
                continue
            selected.append(t)
    for i,t in enumerate(selected):
        t['task_id']=f'{s.scan}-cone-{i:02}'
    return selected,dict(audit,box=box,selected=len(selected),empty_candidates=len(pools[True]),
                         missing_center_selected=sum(t['empty'] for t in selected))
def visibility(s,scene,cam,xyz):
    uv,z=project(cam['w2c'],cam['K'],xyz)
    ids=np.flatnonzero(inside(uv))
    yes=np.zeros(len(xyz),bool)
    rays=surface.raw_rays(cam,uv[ids])
    old=surface.cast(s.scene,rays,s.threads)[0]
    patch=surface.cast(scene,rays,s.threads)[0]
    yes[ids]=np.isfinite(patch)&(np.abs(patch-z[ids])<.0002)&(~np.isfinite(old)|(old>patch+.005))
    # Count actual working pixels, not projected vertices.
    if not len(ids):
        return uv,yes,0
    low,high=np.maximum(np.floor(uv[ids].min(0)).astype(int)-1,0),np.minimum(np.ceil(uv[ids].max(0)).astype(int)+1,255)
    if not inside(uv).all():
        low,high=np.array([0,0]),np.array([255,255])
    coords=np.indices(tuple((high-low+1)[::-1]))[::-1].reshape(2,-1).T+low
    rays=surface.raw_rays(cam,coords)
    old=surface.cast(s.scene,rays,s.threads)[0]
    patch=surface.cast(scene,rays,s.threads)[0]
    footprint=np.isfinite(patch)&(~np.isfinite(old)|(old>patch+.005))
    return uv,yes,int(footprint.sum())


def cone_routes(s,t,scene,xyz):
    values={}
    for name,path in route(s.views,t['camera']):
        masks=[]
        for i,cam in enumerate(path):
            uv,bits,n=visibility(s,scene,cam,xyz)
            masks.append((uv,bits,n))
        winners=[]
        for i,(uv,vis,n) in enumerate(masks):
            if n<64:
                continue
            for j in range(i+1,len(path)):
                uv2,vis2,n2=masks[j]
                if n2<64:
                    continue
                common=np.flatnonzero(vis&vis2&(np.linalg.norm(uv-uv2,axis=1)>=4))
                if len(common)<3:
                    continue
                pts,ang,positive=triangulate(path[i],path[j],uv[common],uv2[common])
                error=np.linalg.norm(pts-xyz[common],axis=1)
                keep=positive&(ang>=1)&(error<.005)
                if keep.sum()<3 or np.linalg.matrix_rank(pts[keep]-pts[keep].mean(0),tol=.0005)<2:
                    continue
                winners.append(dict(frames=[i+1,j+1],n_located=int(keep.sum()),min_angle_deg=ang[keep].min(),
                                    max_err_mm=error[keep].max()*1000,footprint=[n,n2]))
        values[name]=dict(visible_px=[n for _,_,n in masks],visible_samples=[int(m.sum()) for _,m,_ in masks],
                          best=max(winners,key=lambda r:r['n_located']) if winners else None)
    return values


def check_cone(s,t):
    folder=s.folder/t['task_id']
    folder.mkdir()
    ref=s.views[t['camera']]
    # Registration uses only edge/ray constraints. Probe depth samples against every real ray.
    rows=[]
    candidates=[]
    for index,z in enumerate(t['depths']):
        xyz,faces=square(ref,t['uv'],z)
        path=folder/f'probe{index}.ply'
        patch=serialize_mesh(path,xyz,faces,s.threads)
        ray_violations=0
        visible=0
        measured={}
        for c in VIEWS:
            rays,before,_=s.book[c]
            after=surface.cast(patch,rays,s.threads)[0]
            invaded=np.isfinite(after)&(~np.isfinite(before)|(after<before-.0002))
            obs=s.obs[c]
            use=obs['status']==0
            znew=surface.cast(patch,surface.raw_rays(s.views[c],obs['anchor_uv'][use]),s.threads)[0]
            free=np.isfinite(znew)&(znew<obs['lower_z_m'][use]-.00005)
            _,v,pixels=visibility(s,patch,s.views[c],xyz)
            measured[c]=dict(invaded=int(invaded.sum()),free=int(free.sum()),visible_pixels=pixels,
                             visible_samples=int(v.sum()))
            ray_violations+=int(invaded.sum()+free.sum())
            visible+=pixels+int(v.sum())
        row=dict(slot=index,depth_m=z,probe_sha256=surface.sha(path),measured=measured,
                 legal=ray_violations==0,hidden_in_parent=visible==0)
        rows.append(row)
        if not ray_violations:
            candidates.append((visible>0,abs(z-np.median(t['depths'])),index))
    output=dict(task=t,depth_screen=rows,slot_count=3,
                alternatives=['empty','same_layer_extension','independent_layer'],
                extension='unresolved_no_verified_same_layer_seam',empty='unchanged_A0',
                evidence='ideal presence and absence only, no generated or measured hidden truth',
                query=False,commit=False)
    if not candidates:
        return dict(output,failures=['all_depths_invade_real_free_segment_or_measured_first_hit'])
    index=min(candidates)[-1]
    z=rows[index]['depth_m']
    xyz,faces=square(ref,t['uv'],z)
    _,patch=surface.mesh_scene(folder/f'probe{index}.ply',s.threads)
    change=add_surfels(s.G,xyz,ref,z)
    gcheck,_=s.G.replay(change,folder/'gaussian-delta.npz')
    routes=cone_routes(s,t,patch,xyz)
    viable=[name for name,note in routes.items() if note['best'] is not None]
    # Off-surface false positives cannot be inferred from absence of measured conflict.
    # The ideal empty counterpart is an empty observation, never an actual video result.
    nearest=s.scene.compute_distance
    import open3d as o3d
    dist=nearest(o3d.core.Tensor(np.asarray(xyz,dtype=np.float32)),nthreads=s.threads).numpy()
    failures=[]
    if not rows[index]['hidden_in_parent']:
        failures.append('unresolved_existing_input_visibility')
    if not gcheck['pass_work_prefix']:
        failures.append('work_prefix_violation')
    if not gcheck['native']['passes']:
        failures.append('native_appearance_or_prefix_violation')
    if gcheck['depth_changed'] or gcheck['rgb_changed']:
        failures.append('input_render_changed')
    if dist.min()<.005:
        failures.append('existing_surface_within_5mm')
    if not viable:
        failures.append('no_ideal_two_frame_metric_reveal')
    if len(xyz)>.05*len(s.G.centers):
        failures.append('gaussian_capacity')
    output.update(plane_index=index,guard=gcheck,added_gaussians=len(xyz),min_parent_distance_m=dist.min(),
                  routes=routes,ideal_routes=viable,ideal_empty_measurements=0,
                  area_mm2=np.linalg.norm(np.cross(xyz[10]-xyz[0],xyz[-11]-xyz[0]))*1.e6,
                  candidate_readable=bool(viable),preliminary_pass=not failures)
    if not failures:
        # This is a bounded G/M patch, but the seam/extension counterfactual is not certified here.
        failures.append('requires_extension_and_native_replay_check')
    output['failures']=failures
    return output


def run(a,scan):
    start=time.monotonic()
    s=Source(a,scan)
    tasks,stats=enumerate_cones(s)
    write(s.folder/'registered.json',dict(stats=stats,tasks=tasks,policy=POLICY))
    rows=[]
    for t in tasks:
        if time.monotonic()-start>POLICY['timeout_s_per_scene']:
            raise TimeoutError('Scene budget reached after completed tasks')
        result=check_cone(s,t)
        write(s.folder/t['task_id']/'result.json',result)
        rows.append(result)
        print(t['task_id'],result['failures'],result.get('ideal_routes',[]),flush=True)
    summary=dict(registered=len(tasks),center_without_M_or_G=sum(t['empty'] for t in tasks),
                 free_space_pass=sum('plane_index' in x for x in rows),
                 work_G_guard_pass=sum(x.get('guard',{}).get('pass_work_prefix',False) for x in rows),
                 ideal_two_frame=sum(x.get('candidate_readable',False) for x in rows),
                 joint_preliminary=sum(x.get('preliminary_pass',False) for x in rows),
                 query=sum(x['query'] for x in rows),failures=collections.Counter(f for row in rows for f in row['failures']),
                 scene_seconds=time.monotonic()-start)
    write(s.folder/'results.json',dict(stats=stats,rows=rows,summary=summary,identity=s.identity))
    return summary


def main():
    a=begin()
    summary=dict(scope='6E copies on R4-A0, three real cameras, working-resolution G/M and ideal geometry only.',
                 code=surface.sha(Path(__file__)),policy=POLICY,scans={})
    write(a.out/'summary.json',summary)
    for scan in a.scan:
        summary['scans'][scan]=run(a,scan)
        write(a.out/'summary.json',summary)
        print('6E',scan,clean(summary['scans'][scan]),flush=True)


if __name__=='__main__':
    main()

