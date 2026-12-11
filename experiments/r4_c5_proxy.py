"""Train the R4 median-depth and coverage proxy or its paired vanilla replay.

This experiment does not measure pre-anchor opacity, insert surfels, or use held-out views.
The ordinary MAtCha loss, initialization, optimizer and update schedule are preserved.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


PIN = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
SCANS = (24, 37, 40, 106)
VIEWS = (22, 25, 28)
POLICY = dict(residual_box_px=1.5, near_m=.001, activate_margin_m=.020, alpha_min=.5,
              max_alpha_drop=.05, depth_scale_m=.020, alpha_scale=.1,
              loss_weight=.02, track_bin_m=.004, max_kind_per_view=512)


def rays_to_intervals(origin, directions, observed, Ks, poses):
    """Intersect actual native optical-z rays with all measured image boxes."""
    count = len(directions)
    lo = np.full(count, POLICY['near_m'])
    hi = np.full(count, np.inf)
    feasible = np.ones(count, dtype=bool)

    def constrain(a, b):
        # a*z + b >= 0, where native camera z is unnormalized ray distance.
        a, b = np.broadcast_to(a, (count,)), np.broadcast_to(b, (count,))
        pos, neg = a > 1.e-12, a < -1.e-12
        lo[pos] = np.maximum(lo[pos], -b[pos] / a[pos])
        hi[neg] = np.minimum(hi[neg], -b[neg] / a[neg])
        feasible[~(pos | neg)] &= b[~(pos | neg)] >= -1.e-12

    for col, (k, pose) in enumerate(zip(Ks, poses)):
        start = pose[:3, :3] @ origin + pose[:3, 3]
        slope = directions @ pose[:3, :3].T
        constrain(slope[:, 2], start[2] - POLICY['near_m'])
        q, c = slope @ k.T, k @ start
        for dim in (0, 1):
            left = observed[:, col, dim] - POLICY['residual_box_px']
            right = observed[:, col, dim] + POLICY['residual_box_px']
            constrain(q[:, dim] - left * q[:, 2], c[dim] - left * c[2])
            constrain(right * q[:, 2] - q[:, dim], right * c[2] - c[dim])
    feasible &= np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
    return lo, hi, feasible


def join_native_pixels(cells, lo, hi):
    """Conservative agreement check before applying a single loss term per pixel."""
    keep = np.ones(len(cells), dtype=bool)
    for i in np.flatnonzero(keep):
        if not keep[i]:
            continue
        duplicates = np.flatnonzero(cells == cells[i])
        if len(duplicates) <= 1:
            continue
        lo[i] = lo[duplicates].max()
        hi[i] = hi[duplicates].min()
        keep[duplicates[1:]] = False
        if lo[i] > hi[i]:
            keep[i] = False
    return keep


def key(cam):
    return int(Path(cam.image_name).stem)


def robust_mean(x, scale):
    # Mean over all pre-selected rows, including rows whose depth later vanishes.
    import torch

    return torch.nn.functional.smooth_l1_loss(x / scale, torch.zeros_like(x), beta=1.)


def summarize(z, alpha, lo, hi):
    good = np.isfinite(z) & (z > 0) & np.isfinite(alpha) & (alpha >= POLICY['alpha_min'])
    inside = good & (z >= lo) & (z <= hi)
    return dict(total=len(z), covered=int(good.sum()), within_interval=int(inside.sum()),
                nearer=int((good & (z < lo)).sum()), deeper=int((good & (z > hi)).sum()))


class Proxy:
    def __init__(self, source, evidence, scan, out, arm):
        from experiments import real_anchor_surface as stage

        self.source, self.scan, self.out, self.arm = source, scan, out, arm
        self.events, self.schedule, self.before = {}, [], {}
        self.data = {}
        self.folder = source / 'inputs' / f'scan{scan}'
        self.stage = stage
        self.receipt = stage.read(self.folder / 'inputs.json')
        self.r3sha = stage.sha(self.folder / 'inputs.json')
        self.ev_dir = evidence / f'scan{scan}'
        self.ev_sha = stage.sha(self.ev_dir / 'evidence.json')
        audited = stage.read(self.ev_dir / 'evidence.json')
        if audited['identity']['manifest_sha256'] != self.r3sha:
            raise ValueError('I1 evidence does not come from sealed R3 inputs')
        for camera in VIEWS:
            row = audited['views'][str(camera)]
            prior = self.receipt['views'][str(camera)]
            if audited['identity']['R3_view_hashes'][str(camera)] != prior['sha256']:
                raise ValueError('R3 source mismatch')
            raw = stage.verified(stage.source_path(self.folder, prior['file']), prior['sha256'])
            ev = stage.verified(self.ev_dir / row['file'], row['sha256'])
            with np.load(raw, allow_pickle=False) as native, np.load(ev, allow_pickle=False) as vals:
                self.data[camera] = {k: vals[k] for k in ('K','w2c','anchor_uv','anchor_sides',
                    'anchor_side_uv','anchor_xyz_world_m','side_K','side_w2c','lower_z_m','upper_z_m')}
                self.data[camera].update({k: native[k] for k in ('raster_xy','raster_rays','mapped_valid','native_render_wh')})

    def prepare(self, cams, render, gaussians, pipe, bg):
        import torch

        if sorted(map(key, cams)) != list(VIEWS) or not 0. < pipe.depth_ratio <= 1.:
            raise ValueError('Proxy requires the three native input cameras and a positive median mixture weight')
        seen_tracks, reports, archived = set(), {}, {}
        self.cams, self.render, self.gaussians, self.pipe, self.bg = cams, render, gaussians, pipe, bg
        for cam in sorted(cams, key=key):
            camera, w, h = key(cam), cam.image_width, cam.image_height
            d = self.data[camera]
            if list(d['native_render_wh']) != [w,h]:
                raise ValueError('Native raster dimensions differ from sealed replay')
            refs = np.round(d['anchor_uv']).astype(int)
            valid = ((refs >= 0) & (refs < 256)).all(1) & d['anchor_sides'].all(1)
            valid &= np.isfinite(d['lower_z_m']) & np.isfinite(d['upper_z_m'])
            ii = np.flatnonzero(valid)
            x, y = refs[ii].T
            xy = d['raster_xy'][y,x]
            take = d['mapped_valid'][y,x] & (xy >= 0).all(1) & (xy < [w,h]).all(1)
            assert xy.dtype.kind in 'iu'
            ax, ay = refs[ii[take]].T
            ii, xy = ii[take], xy[take]
            # Live renderer coordinates are sampled at integer pixel centers.
            pose = cam.world_view_transform.detach().cpu().numpy().T.astype(float)
            rot = pose[:3,:3]
            origin = np.linalg.solve(rot, -pose[:3,3])
            native_dirs = np.c_[(xy[:,0] - (w-1)*.5)/float(cam.focal_x),
                                (xy[:,1] - (h-1)*.5)/float(cam.focal_y), np.ones(len(ii))]
            world_dirs = np.linalg.solve(rot, native_dirs.T).T
            archived_rays = d['raster_rays'][ay,ax]
            if len(ii) and (np.max(np.abs(archived_rays[:,:3] - origin)) > 5.e-6
                               or np.max(np.abs(archived_rays[:,3:] - world_dirs)) > 5.e-6):
                raise ValueError('Live raster rays do not replay archived calibrated rays')
            obs = np.concatenate((d['anchor_uv'][ii,None], d['anchor_side_uv'][ii]),axis=1)
            lo, hi, good = rays_to_intervals(origin, world_dirs, obs,
                    np.concatenate((d['K'][None], d['side_K'])), np.concatenate((d['w2c'][None], d['side_w2c'])))
            ii, xy, lo, hi = ii[good], xy[good], lo[good], hi[good]
            keep = join_native_pixels(xy[:,1] * w + xy[:,0],lo,hi)
            ii, xy, lo, hi = ii[keep], xy[keep], lo[keep], hi[keep]
            x, y = xy.T
            with torch.no_grad():
                pkg = render(cam, gaussians, pipe, bg)
                z = self.median_depth(pkg, pipe.depth_ratio)[0,y,x].detach().cpu().numpy()
                alpha = pkg['rend_alpha'][0,y,x].detach().cpu().numpy()
            hit = np.isfinite(z) & (z > 0) & np.isfinite(alpha) & (alpha >= POLICY['alpha_min'])
            kinds = np.full(len(ii), -1)
            kinds[hit & (z < lo - POLICY['activate_margin_m'])] = 1
            kinds[hit & (z >= lo) & (z <= hi)] = 0
            reports[str(camera)] = dict(all_eligible_native_rows=len(ii), **summarize(z,alpha,lo,hi))
            for kind, label in ((1,'active_near'),(0,'protected')):
                take = []
                # Deterministic spatial subsampling, independent of held-out scores.
                candidates = np.flatnonzero(kinds == kind)
                order = np.argsort((xy[candidates,0] * 73856093) ^ (xy[candidates,1] * 19349663), kind='stable')
                for j in candidates[order]:
                    ident = tuple(np.floor(d['anchor_xyz_world_m'][ii[j]] / POLICY['track_bin_m']).astype(int))
                    if ident in seen_tracks:
                        continue
                    take.append(j)
                    seen_tracks.add(ident)
                    if len(take) == POLICY['max_kind_per_view']:
                        break
                take = np.asarray(take,dtype=int)
                rows = dict(x=x[take],y=y[take],lo=lo[take],hi=hi[take],
                            alpha_floor=np.maximum(POLICY['alpha_min'],alpha[take]-POLICY['max_alpha_drop']),
                            rows=ii[take],z_parent=z[take],alpha_parent=alpha[take])
                archived.update({f'view{camera}_{label}_{name}':v for name,v in rows.items()})
                self.events[(camera,label)] = {name:torch.as_tensor(v,device='cuda',
                    dtype=torch.long if name in ('x','y') else torch.float32) for name,v in rows.items()}
                self.before[f'{camera}/{label}'] = summarize(z[take],alpha[take],lo[take],hi[take])
        self.stage.npz_atomic(self.out/'fixed-input-events.npz',**archived)
        self.stage.put(self.out/'initial-events.json',dict(all_tracks=reports,selected=self.before))
        self.apply = self.arm == 'proxy' and any(rows['total'] for name,rows in self.before.items() if name.endswith('active_near'))

    @staticmethod
    def median_depth(maps, ratio):
        # The upstream ordinary loss sees its unchanged mixed depth. Recover
        # the median only for these separately audited real-ray terms.
        return (maps['surf_depth'] - (1. - ratio) * maps['rend_depth']) / ratio

    def loss(self, cam, maps, loss):
        import torch

        camera = key(cam)
        self.schedule.append(camera)
        if not self.apply:
            return loss
        for label in ('active_near','protected'):
            ev = self.events[camera,label]
            if not len(ev['x']):
                continue
            z = self.median_depth(maps, self.pipe.depth_ratio)[0,ev['y'],ev['x']]
            alpha = maps['rend_alpha'][0,ev['y'],ev['x']]
            hit = torch.isfinite(z) & (z > 0)
            known_z = torch.where(hit,z,ev['lo'])
            error = torch.relu(ev['lo']-known_z) + torch.relu(known_z-ev['hi'])
            # At absent depth only the opacity term has a usable gradient.
            error = torch.where(hit,error,torch.full_like(error,POLICY['depth_scale_m']))
            loss = loss + POLICY['loss_weight'] * (robust_mean(error,POLICY['depth_scale_m'])
                + robust_mean(torch.relu(ev['alpha_floor']-alpha),POLICY['alpha_scale']))
        return loss

    def finish(self):
        import torch

        after, stored = {}, {}
        for cam in self.cams:
            camera = key(cam)
            with torch.no_grad():
                pkg = self.render(cam,self.gaussians,self.pipe,self.bg)
            for label in ('active_near','protected'):
                ev = self.events[camera,label]
                z = self.median_depth(pkg, self.pipe.depth_ratio)[0,ev['y'],ev['x']].cpu().numpy()
                alpha = pkg['rend_alpha'][0,ev['y'],ev['x']].cpu().numpy()
                lo, hi = ev['lo'].cpu().numpy(),ev['hi'].cpu().numpy()
                after[f'{camera}/{label}'] = summarize(z,alpha,lo,hi)
                stored[f'view{camera}_{label}_z'] = z
                stored[f'view{camera}_{label}_alpha'] = alpha
        self.stage.npz_atomic(self.out/'final-input-events.npz',**stored)
        self.stage.put(self.out/'events-result.json',dict(before=self.before,after=after,
                        proxy_applied=self.apply,render_schedule=self.schedule,
                        n_render_iterations=len(self.schedule),n_optimizer_steps=len(self.schedule)-1))


def main():
    from experiments import real_anchor_surface as stage

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('official','source','evidence','parent','out'):
        p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--scan',required=True,type=int,choices=SCANS)
    p.add_argument('--arm',required=True,choices=('proxy','vanilla'))
    args = p.parse_args()
    root = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
    for k in ('official','source','evidence','parent','out'):
        dest = getattr(args,k).resolve()
        if root not in dest.parents:
            p.error('Everything must stay beneath the permitted VRLab root')
        setattr(args,k,dest)
    official_rev = subprocess.check_output(['git','-C',str(args.official),'rev-parse','HEAD'],text=True).strip()
    if official_rev != PIN:
        raise ValueError('Unexpected official MAtCha commit')
    protocol = stage.read(args.parent/'protocol.json')
    argv = protocol['argv'].copy()
    cwd = Path(protocol['source_cwd']).resolve(strict=True)
    trainer = (cwd/argv[1]).resolve(strict=True)
    if root not in cwd.parents or root not in trainer.parents or args.scan != protocol['scan']:
        raise ValueError('Unexpected parent scan or trainer paths')
    stage.verified(trainer,protocol['trainer_sha256'])
    expected_scene = (args.source/'e2'/f'scan{args.scan}'/'native').resolve()
    if Path(argv[argv.index('-s')+1]).resolve() != expected_scene:
        raise ValueError('Archived trainer does not use the expected native scene')
    checkpoint = (args.parent/'chkpnt7000.pth').resolve(strict=True)
    if root not in checkpoint.parents:
        raise ValueError('Checkpoint is outside the allowed root')
    for flag, value in (('-m',args.out),('--iterations',7500),('--start_checkpoint',checkpoint)):
        argv[argv.index(flag)+1] = str(value)
    argv = argv[:argv.index('--checkpoint_iterations')]+['--checkpoint_iterations','7250','7500']
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Use a fresh output directory')
    args.out.mkdir(parents=True,exist_ok=True)
    proxy = Proxy(args.source,args.evidence,args.scan,args.out,args.arm)
    source = trainer.read_text()
    blocks = (
        ('    charts_priors = build_priors_from_charts_data(charts_data, viewpoint_cams)',
         '    _r4_proxy.prepare(viewpoint_cams,render,gaussians,pipe,background)'),
        ('        total_loss = total_loss + total_regularization_loss',
         '        total_loss = _r4_proxy.loss(viewpoint_cam,render_pkg,total_loss)'),
        ('            if (iteration in saving_iterations):', None),
    )
    for needle, added in blocks:
        if source.count(needle) != 1:
            raise ValueError(f'Official trainer hook has changed: {needle!r}')
        if added:
            source = source.replace(needle,needle+'\n'+added,1)
        else:
            source = source.replace(needle,'            if iteration == opt.iterations:\n                _r4_proxy.finish()\n'+needle,1)
    stage.put(args.out/'protocol.json',dict(scan=args.scan,arm=args.arm,policy=POLICY,argv=argv,
                    checkpoint_sha256=stage.sha(checkpoint),parent_protocol_sha256=stage.sha(args.parent/'protocol.json'),
                    trainer_sha256=stage.sha(trainer),patched_trainer_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    overlay_runner_sha256=stage.sha(Path(__file__)),official_sha=official_rev,
                    evidence_sha256=proxy.ev_sha,r3_inputs_sha256=proxy.r3sha,
                    scope='median-depth and opacity proxy, no prefix opacity certification; input views only'))
    os.chdir(cwd)
    sys.argv = [str(trainer),*argv[2:]]
    sys.path[:0] = [str(trainer.parent),str(args.official)]
    exec(compile(source,str(trainer),'exec'),dict(__name__='__main__',__file__=str(trainer),_r4_proxy=proxy))
    mesh_input=stage.sha(args.out/'point_cloud/iteration_7500/point_cloud.ply')
    receipt=stage.read(args.out/'events-result.json')
    if receipt['n_render_iterations'] != 500:
        raise ValueError('Replay schedule did not cover 500 render steps')
    stage.put(args.out/'complete.json',dict(point_cloud_sha256=mesh_input,
        fixed_events_sha256=stage.sha(args.out/'fixed-input-events.npz'),
        final_checkpoint_sha256=stage.sha(args.out/'chkpnt7500.pth'),
        results_sha256=stage.sha(args.out/'events-result.json')))


if __name__=='__main__':
    main()

