"""Replay frozen native MAtCha with paired real-interval opacity supervision.

`measure` exports the exact sparse prefix masses without updating the parent.
`prefix` and `vanilla` match the archived optimizer replay. This runner changes
the Gaussian model only; the matched mesh exporter is a separate experiment.
"""

import argparse
import hashlib
import inspect
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import r4_c5_proxy as base


POLICY = dict(base.POLICY, front_limit=.05, activate_front=.10, min_existing_band=.10,
              target_band=.50, allowed_band_drop=.05, transition_m=.005, min_interval_m=.001,
              weight=.02, residual_scale=.1)
VIEWS = base.VIEWS


def guarded_rays(camera, arrays):
    """Return valid measured intervals on the actual integer 2DGS ray grid."""
    w, h = camera.image_width, camera.image_height
    if list(arrays['native_render_wh']) != [w,h]:
        raise ValueError('Native raster dimensions differ from sealed replay')
    ref = np.round(arrays['anchor_uv']).astype(int)
    valid = ((ref >= 0) & (ref < 256)).all(1) & arrays['anchor_sides'].all(1)
    valid &= np.isfinite(arrays['lower_z_m']) & np.isfinite(arrays['upper_z_m'])
    rows = np.flatnonzero(valid)
    x, y = ref[rows].T
    xy = arrays['raster_xy'][y,x]
    if xy.dtype.kind not in 'iu' or xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError('Predicted native coordinates must use integer pixels')
    keep = arrays['mapped_valid'][y,x] & (xy >= 0).all(1) & (xy < [w,h]).all(1)
    ax, ay = ref[rows[keep]].T
    rows, xy = rows[keep], xy[keep].astype(np.int64)
    pose = camera.world_view_transform.detach().cpu().numpy().T.astype(float)
    rotation = pose[:3,:3]
    origin = np.linalg.solve(rotation,-pose[:3,3])
    cam_dirs = np.c_[(xy[:,0]-(w-1)*.5)/float(camera.focal_x),
                     (xy[:,1]-(h-1)*.5)/float(camera.focal_y),np.ones(len(rows))]
    world_dirs = np.linalg.solve(rotation,cam_dirs.T).T
    archived = arrays['raster_rays'][ay,ax]
    if len(rows) and (np.max(np.abs(archived[:,:3]-origin)) > 5.e-6
                      or np.max(np.abs(archived[:,3:]-world_dirs)) > 5.e-6):
        raise ValueError('Official camera rays do not replay the sealed R3 rays')
    obs = np.concatenate((arrays['anchor_uv'][rows,None],arrays['anchor_side_uv'][rows]),axis=1)
    lo, hi, keep = base.rays_to_intervals(origin,world_dirs,obs,
        np.concatenate((arrays['K'][None],arrays['side_K'])),
        np.concatenate((arrays['w2c'][None],arrays['side_w2c'])))
    rows,xy,lo,hi = rows[keep],xy[keep],lo[keep],hi[keep]
    keep = base.join_native_pixels(xy[:,1]*w+xy[:,0],lo,hi) & ((hi-lo) >= POLICY['min_interval_m'])
    return rows[keep],xy[keep],lo[keep],hi[keep]


def bounds_map(rows, xy, lo, hi, w, h):
    import torch

    data = np.zeros((2,h,w),dtype=np.float32)
    if len(rows):
        data[:,xy[:,1],xy[:,0]] = np.stack((lo,hi))
    return torch.as_tensor(data,device='cuda')


def prefix_renderer(render):
    """Expose the optional auxiliary channels, retaining the stock render body."""
    text = inspect.getsource(render)
    before = 'scaling_modifier = 1.0, override_color = None):'
    after = 'scaling_modifier = 1.0, override_color = None, prefix_bounds=None, prefix_half_width=0.):'
    anchors = ((before,after),('        bg=bg_color,','        bg=bg_color,\n        prefix_bounds=prefix_bounds,\n        prefix_half_width=prefix_half_width,'),
               ('    return rets','    if prefix_bounds is not None:\n        if allmap.shape[0] != 9:\n            raise RuntimeError("Expected two optional native prefix channels")\n        rets.update(prefix_lower=allmap[7],prefix_upper=allmap[8])\n    return rets'))
    for current,replacement in anchors:
        if text.count(current) != 1:
            raise ValueError(f'Unexpected official render implementation near {current!r}')
        text = text.replace(current,replacement,1)
    namespace = render.__globals__.copy()
    exec(compile(text,inspect.getsourcefile(render),'exec'),namespace)
    return namespace['render']


def masses(pkg, xy):
    import torch

    y,x = (torch.as_tensor(a,device=pkg['prefix_lower'].device,dtype=torch.long) for a in xy.T[::-1])
    lo = pkg['prefix_lower'][y,x].detach().cpu().numpy()
    hi = pkg['prefix_upper'][y,x].detach().cpu().numpy()
    alpha = pkg['rend_alpha'][0,y,x].detach().cpu().numpy()
    band = hi-lo
    if (not np.isfinite(lo).all() or not np.isfinite(hi).all() or not np.isfinite(alpha).all()
            or np.any(lo < -2.e-6) or np.any(band < -2.e-6) or np.any(hi > alpha+2.e-6)):
        raise ValueError('Native invariant violated: 0 ≤ F_lower ≤ F_upper ≤ accumulated opacity')
    return lo,hi,alpha


def summary(lo,hi,alpha=None):
    band = hi-lo
    result = dict(count=len(lo),front_ok=int((lo <= POLICY['front_limit']).sum()),
                  band_ok=int((band >= POLICY['target_band']).sum()),
                  both_ok=int(((lo <= POLICY['front_limit']) & (band >= POLICY['target_band'])).sum()),
                  avg_front=float(lo.mean()) if len(lo) else None,
                  avg_band=float(band.mean()) if len(lo) else None)
    if alpha is not None:
        result['avg_alpha'] = float(alpha.mean()) if len(alpha) else None
    return result


class PrefixRun(base.Proxy):
    def bind(self, render):
        self.raw_render = prefix_renderer(render)
        self.layouts = {}
        self.cached = {}
        return self.render_with_prefix

    def render_with_prefix(self, camera, gaussians, pipe, bg, *args, **kwargs):
        bounds = self.cached.get(base.key(camera))
        return self.raw_render(camera,gaussians,pipe,bg,*args,prefix_bounds=bounds,
            prefix_half_width=POLICY['transition_m'] if bounds is not None else 0.,**kwargs)

    def prepare(self,cameras,render,gaussians,pipe,bg):
        import torch

        if sorted(map(base.key,cameras)) != list(VIEWS):
            raise ValueError('Only the three frozen real input cameras may supervise the update')
        self.cameras,self.gaussians,self.pipe,self.bg=cameras,gaussians,pipe,bg
        all_rays,seen,records,initial = set(),set(),{},{}
        report = {}
        for cam in sorted(cameras,key=base.key):
            camera,w,h = base.key(cam),cam.image_width,cam.image_height
            data=self.data[camera]
            rows,xy,lo,hi = guarded_rays(cam,data)
            with torch.no_grad():
                pkg = self.raw_render(cam,gaussians,pipe,bg,
                    prefix_bounds=bounds_map(rows,xy,lo,hi,w,h),prefix_half_width=0.)
            near,far,alpha = masses(pkg,xy)
            band = far-near
            # Real evidence may protect an existing plausible layer. The pilot
            # abstains where the renderer has no compatible in-band splat yet.
            active = (near >= POLICY['activate_front']) & (band >= POLICY['min_existing_band'])
            protected = (near <= POLICY['front_limit']) & (band >= POLICY['target_band'])
            report[str(camera)] = {**summary(near,far,alpha), 'candidate_front_with_band':int(active.sum()),
                                    'abstain_other':int((~(active|protected)).sum())}
            pieces=[]
            for valid,name in ((active,'active_near'),(protected,'protected')):
                ix = np.flatnonzero(valid)
                ranking = np.argsort((xy[ix,0]*73856093) ^ (xy[ix,1]*19349663),kind='stable')
                picked = []
                for j in ix[ranking]:
                    loc = (camera,int(xy[j,0]),int(xy[j,1]))
                    track = tuple(np.floor(data['anchor_xyz_world_m'][rows[j]]/POLICY['track_bin_m']).astype(int))
                    if track in seen or loc in all_rays:
                        continue
                    seen.add(track)
                    all_rays.add(loc)
                    picked.append(j)
                    if len(picked) == POLICY['max_kind_per_view']:
                        break
                picked=np.asarray(picked,dtype=int)
                pieces.append(picked)
                label=f'{camera}/{name}'
                self.layouts[label] = dict(xy=xy[picked], lower=lo[picked],upper=hi[picked],
                    floor=np.maximum(POLICY['target_band'],band[picked]-POLICY['allowed_band_drop']))
                initial[label] = summary(near[picked],far[picked],alpha[picked])
                records.update({f'{camera}_{name}_{k}':v for k,v in dict(rows=rows[picked],xy=xy[picked],
                    lower=lo[picked],upper=hi[picked],parent_lower_mass=near[picked],parent_upper_mass=far[picked],
                    parent_alpha=alpha[picked],band_floor=self.layouts[label]['floor']).items()})
            pick=np.concatenate(pieces)
            self.cached[camera] = bounds_map(rows[pick],xy[pick],lo[pick],hi[pick],w,h) if len(pick) else None
        self.before = initial
        self.any_active = any(v['count'] for k,v in initial.items() if k.endswith('active_near'))
        self.applied = self.arm == 'prefix' and self.any_active
        self.stage.npz_atomic(self.out/'fixed-input-events.npz',**records)
        self.stage.put(self.out/'initial-events.json',dict(all_certified_native_rays=report,selected=initial,
            note='hard measured prefix; identical fixed selection in both arms'))

    def loss(self, cam, maps, loss):
        import torch

        camera=base.key(cam)
        self.schedule.append(camera)
        if not self.applied or self.cached.get(camera) is None:
            return loss
        for group in ('active_near','protected'):
            layout=self.layouts[f'{camera}/{group}']
            if not len(layout['xy']):
                continue
            if 'device_indices' not in layout:
                layout['device_indices'] = tuple(torch.as_tensor(a,device='cuda',dtype=torch.long) for a in layout['xy'].T[::-1])
                layout['device_floor'] = torch.as_tensor(layout['floor'],device='cuda',dtype=torch.float32)
            pos = layout['device_indices']
            lo,hi=maps['prefix_lower'][pos],maps['prefix_upper'][pos]
            band=hi-lo
            scale=POLICY['residual_scale']
            loss=loss+POLICY['weight']*(base.robust_mean(torch.relu(lo-POLICY['front_limit']),scale)
                                    +base.robust_mean(torch.relu(layout['device_floor']-band),scale))
        return loss

    def finish(self):
        import torch

        after,stored = {},{}
        for cam in self.cameras:
            camera=base.key(cam)
            bounds=self.cached[camera]
            pkg=None
            if bounds is not None:
                with torch.no_grad():
                    pkg=self.raw_render(cam,self.gaussians,self.pipe,self.bg,prefix_bounds=bounds,prefix_half_width=0.)
            for group in ('active_near','protected'):
                name=f'{camera}/{group}'
                xy=self.layouts[name]['xy']
                lo,hi,alpha=masses(pkg,xy) if pkg is not None else (np.empty(0),)*3
                after[name]=summary(lo,hi,alpha)
                for field,values in (('lower_mass',lo),('upper_mass',hi),('alpha',alpha)):
                    stored[f'{camera}_{group}_{field}']=values
        self.stage.npz_atomic(self.out/'final-input-events.npz',**stored)
        self.stage.put(self.out/'events-result.json',dict(before=self.before,after=after,
                 arm=self.arm,loss_applied=self.applied,n_render_iterations=len(self.schedule),
                 n_optimizer_steps=max(0,len(self.schedule)-1),render_schedule=self.schedule))


def main():
    from experiments import real_anchor_surface as stage

    parser=argparse.ArgumentParser(description=__doc__)
    for item in ('official','source','evidence','parent','out','runtime','build-receipt'):
        parser.add_argument('--'+item,required=True,type=Path)
    parser.add_argument('--scan',required=True,choices=base.SCANS,type=int)
    parser.add_argument('--arm',required=True,choices=('vanilla','prefix','measure'))
    args=parser.parse_args()
    root=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
    for field in ('official','source','evidence','parent','out','runtime','build_receipt'):
        path=getattr(args,field).resolve()
        if root not in path.parents:
            parser.error('Use only paths inside the authorized VRLab directory')
        setattr(args,field,path)
    revision=subprocess.check_output(['git','-C',str(args.official),'rev-parse','HEAD'],text=True).strip()
    receipt=stage.read(args.build_receipt)
    if revision != base.PIN or receipt['official_git_sha'] != revision:
        raise ValueError('Native checkout or isolated prefix build differs from the pin')
    protocol=stage.read(args.parent/'protocol.json')
    argv=protocol['argv'].copy()
    cwd=Path(protocol['source_cwd']).resolve(strict=True)
    trainer=(cwd/argv[1]).resolve(strict=True)
    checkpoint=(args.parent/'chkpnt7000.pth').resolve(strict=True)
    if any(root not in p.parents for p in (trainer,cwd,checkpoint)) or int(protocol['scan']) != args.scan:
        raise ValueError('Unexpected parent, trainer or scene')
    stage.verified(trainer,protocol['trainer_sha256'])
    expected_scene=(args.source/'e2'/f'scan{args.scan}'/'native').resolve()
    if Path(argv[argv.index('-s')+1]).resolve() != expected_scene:
        raise ValueError('Archived command does not use the same frozen native scene')
    for flag,value in (('-m',args.out),('--iterations',7500),('--start_checkpoint',checkpoint)):
        argv[argv.index(flag)+1]=str(value)
    argv=argv[:argv.index('--checkpoint_iterations')]+['--checkpoint_iterations','7250','7500']
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Use a fresh output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    runner=PrefixRun(args.source,args.evidence,args.scan,args.out,args.arm)
    os.chdir(cwd)
    sys.argv=[str(trainer),*argv[2:]]
    sys.path[:0]=[str(args.runtime),str(trainer.parent),str(args.official)]
    import diff_surfel_rasterization as package
    from diff_surfel_rasterization import _C

    if (args.runtime not in Path(package.__file__).resolve().parents
            or args.runtime not in Path(_C.__file__).resolve().parents
            or 'prefix_bounds' not in package.GaussianRasterizationSettings._fields):
        raise ValueError('Must load Python and C++ from the isolated prefix runtime')
    source=trainer.read_text()
    anchors=(('from gaussian_renderer import render, network_gui','from gaussian_renderer import render, network_gui\nrender = _r4_prefix.bind(render)'),
             ('    charts_priors = build_priors_from_charts_data(charts_data, viewpoint_cams)',
              '    charts_priors = build_priors_from_charts_data(charts_data, viewpoint_cams)\n'
              '    _r4_prefix.prepare(viewpoint_cams,render,gaussians,pipe,background)\n'
              '    if _r4_prefix.arm == "measure":\n        _r4_prefix.finish()\n        return'),
             ('        total_loss = total_loss + total_regularization_loss',
              '        total_loss = _r4_prefix.loss(viewpoint_cam,render_pkg,total_loss + total_regularization_loss)'),
             ('            if (iteration in saving_iterations):',
              '            if iteration == opt.iterations:\n                _r4_prefix.finish()\n            if (iteration in saving_iterations):'))
    for old,new in anchors:
        if source.count(old) != 1:
            raise ValueError(f'Pinned trainer implementation changed near {old!r}')
        source=source.replace(old,new,1)
    stage.put(args.out/'protocol.json',dict(scan=args.scan,arm=args.arm,policy=POLICY,argv=argv,
        parent_checkpoint_sha256=stage.sha(checkpoint),parent_protocol_sha256=stage.sha(args.parent/'protocol.json'),
        trainer_sha256=stage.sha(trainer),patched_trainer_sha256=hashlib.sha256(source.encode()).hexdigest(),
        overlay_runner_sha256=stage.sha(Path(__file__)),official_sha=revision,
        prefix_build_receipt_sha256=stage.sha(args.build_receipt),prefix_library_sha256=stage.sha(Path(_C.__file__)),
        evidence_sha256=runner.ev_sha,r3_inputs_sha256=runner.r3sha,
        scope='Exact hard cumulative compositing of native ordered contributions; smooth gate only for training. Input views only.'))
    exec(compile(source,str(trainer),'exec'),dict(__name__='__main__',__file__=str(trainer),_r4_prefix=runner))
    results=stage.read(args.out/'events-result.json')
    deliver=dict(fixed_events_sha256=stage.sha(args.out/'fixed-input-events.npz'),
                 results_sha256=stage.sha(args.out/'events-result.json'))
    if args.arm != 'measure':
        if results['n_render_iterations'] != 500 or results['n_optimizer_steps'] != 499:
            raise ValueError('The expected paired 7000-to-7500 update sequence was not reached')
        deliver.update(point_cloud_sha256=stage.sha(args.out/'point_cloud/iteration_7500/point_cloud.ply'),
                       final_checkpoint_sha256=stage.sha(args.out/'chkpnt7500.pth'))
    stage.put(args.out/'complete.json',deliver)


if __name__=='__main__':
    main()

