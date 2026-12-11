"""R4 C5 ablation: keep real-selected native rays but fit parent mesh first hits.

The saved real interval is used only for fixed-footprint provenance and hard
evaluation. Training targets use a uniform ±5 mm around the parent mesh hit.
An invalid/missing parent hit gives zero auxiliary loss and is counted.
"""

import argparse
from pathlib import Path
from shutil import copyfile
import sys
from unittest.mock import patch

import numpy as np

from . import r4_c5_prefix as exact


ROOT = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
HALF_WIDTH_M = .005
NATIVE_NEAR_M = .20
GROUPS = ('active_near','protected')
PAIR_KEYS = ('parent_checkpoint_sha256','parent_protocol_sha256','trainer_sha256',
             'patched_trainer_sha256','official_sha','prefix_build_receipt_sha256',
             'prefix_library_sha256','evidence_sha256','r3_inputs_sha256')


def mesh_intervals(z):
    usable = np.isfinite(z) & (z > NATIVE_NEAR_M + HALF_WIDTH_M)
    return np.where(usable,z-HALF_WIDTH_M,np.nan), np.where(usable,z+HALF_WIDTH_M,np.nan), usable


def allowed(path):
    path = path.resolve(strict=True)
    if ROOT not in path.parents:
        raise ValueError('Frozen ablation inputs must stay in VRLab')
    return path


class MeshAgreement(exact.PrefixRun):
    def __init__(self, *args, reference, parent_mesh, expected_sha, **kwargs):
        super().__init__(*args,**kwargs)
        self.reference=allowed(reference)
        self.parent_mesh=self.stage.verified(allowed(parent_mesh),expected_sha)
        self.mesh_sha=self.stage.sha(self.parent_mesh)
        bundle=self.stage.read(self.reference/'complete.json')
        self.reference_fixed=self.stage.verified(self.reference/'fixed-input-events.npz',bundle['fixed_events_sha256'])
        reference_results=self.stage.verified(self.reference/'events-result.json',bundle['results_sha256'])
        self.baseline_result=self.stage.read(reference_results)
        self.baseline_protocol=self.stage.read(self.reference/'protocol.json')
        if (int(self.baseline_protocol['scan']) != self.scan or self.baseline_result['n_render_iterations'] != 500
                or self.baseline_result['n_optimizer_steps'] != 499):
            raise ValueError('Reference must be a completed exact-prefix pair arm for this scene')
        with np.load(self.reference_fixed,allow_pickle=False) as src:
            self.frozen={k:src[k] for k in src.files}

    def prepare(self,cameras,render,gaussians,pipe,bg):
        import torch

        current=self.stage.read(self.out/'protocol.json')
        mismatch=[k for k in PAIR_KEYS if current[k]!=self.baseline_protocol[k]]
        if mismatch or sorted(map(exact.base.key,cameras)) != list(exact.VIEWS):
            raise ValueError(f'Incomparable replay or cameras: {mismatch}')
        _,scene=self.stage.mesh_scene(self.parent_mesh,2)
        self.cameras,self.gaussians,self.pipe,self.bg=cameras,gaussians,pipe,bg
        self.real_cache,self.real_xy,self.mesh_before,self.mesh_denominator={},{},{},{}
        self.before,targets={},{}
        for cam in sorted(cameras,key=exact.base.key):
            camera,w,h=exact.base.key(cam),cam.image_width,cam.image_height
            keys=(f'{camera}_{g}_' for g in GROUPS)
            camera_rows,camera_xy,real_l,real_u,blocks=[],[],[],[],[]
            i0=0
            for group,stem in zip(GROUPS,keys):
                rows,xy,lo,hi=(self.frozen[stem+k] for k in ('rows','xy','lower','upper'))
                n=len(rows)
                if len(xy)!=n or lo.shape!=(n,) or hi.shape!=(n,):
                    raise ValueError('Corrupted frozen row arrays')
                camera_rows.append(rows)
                camera_xy.append(xy)
                real_l.append(lo)
                real_u.append(hi)
                blocks.append(slice(i0,i0+n))
                self.real_xy[f'{camera}/{group}']=xy
                i0+=n
            rows,xy,lo,hi=map(np.concatenate,(camera_rows,camera_xy,real_l,real_u))
            d=self.data[camera]
            permitted,px,ml,mh=exact.guarded_rays(cam,d)
            rev={int(row):j for j,row in enumerate(permitted)}
            select=np.asarray([rev[int(row)] for row in rows],dtype=int)
            if not (np.array_equal(xy,px[select]) and np.array_equal(lo,ml[select]) and np.array_equal(hi,mh[select])):
                raise ValueError('Frozen footprints or held-in interval audit differs')
            grid=np.rint(d['anchor_uv'][rows]).astype(int)
            rays=d['raster_rays'][grid[:,1],grid[:,0]]
            z,faces,_=self.stage.cast(scene,rays,2)
            mlo,mhi,keep=mesh_intervals(z)
            mesh_idx=np.flatnonzero(keep)
            self.cached[camera]=exact.bounds_map(rows[keep],xy[keep],mlo[keep],mhi[keep],w,h) if len(mesh_idx) else None
            self.real_cache[camera]=exact.bounds_map(rows,xy,lo,hi,w,h) if len(rows) else None
            with torch.no_grad():
                measured_pkg=self.raw_render(cam,gaussians,pipe,bg,prefix_bounds=self.real_cache[camera],prefix_half_width=0.) if len(rows) else None
                mesh_pkg=self.raw_render(cam,gaussians,pipe,bg,prefix_bounds=self.cached[camera],prefix_half_width=0.) if len(mesh_idx) else None
            f0,f1,fa=exact.masses(measured_pkg,xy) if len(rows) else (np.empty(0),)*3
            g0,g1,ga=(np.full(len(rows),np.nan,dtype=np.float32) for _ in range(3))
            if len(mesh_idx):
                g0[keep],g1[keep],ga[keep]=exact.masses(mesh_pkg,xy[keep])
            for group,slice_ in zip(GROUPS,blocks):
                name=f'{camera}/{group}'
                stem=f'{camera}_{group}_'
                cut=keep[slice_]
                sf0,sf1,sa=f0[slice_],f1[slice_],fa[slice_]
                self.before[name]=exact.summary(sf0,sf1,sa)
                prior=self.baseline_result['before'][name]
                same=all(self.before[name][k]==prior[k] for k in ('count','front_ok','band_ok','both_ok'))
                close=all(np.allclose(x,self.frozen[stem+k],rtol=0,atol=3.e-6) for x,k in (
                            (sf0,'parent_lower_mass'),(sf1,'parent_upper_mass'),(sa,'parent_alpha')))
                if not same or not close:
                    raise ValueError(f'The declared parent forward does not replay {name}')
                p0,p1,pa=g0[slice_][cut],g1[slice_][cut],ga[slice_][cut]
                floor=np.maximum(exact.POLICY['target_band'],p1-p0-exact.POLICY['allowed_band_drop'])
                self.layouts[name]=dict(xy=xy[slice_][cut],lower=mlo[slice_][cut],upper=mhi[slice_][cut],floor=floor)
                agree=keep[slice_] & (z[slice_]>=lo[slice_]) & (z[slice_]<=hi[slice_])
                self.mesh_denominator[name]=dict(frozen_count=len(cut),targeted=int(cut.sum()),
                    abstained=int((~cut).sum()),mesh_center_in_measured=int(agree.sum()),
                    mesh_interval_overlaps_measured=int((cut & (mhi[slice_]>=lo[slice_]) & (mlo[slice_]<=hi[slice_])).sum()))
                self.mesh_before[name]=exact.summary(p0,p1,pa)
                aligned_floor=np.full(len(cut),np.nan); aligned_floor[cut]=floor
                fields=dict(usable=cut,mesh_face=faces[slice_],mesh_z=z[slice_],mesh_lower=mlo[slice_],mesh_upper=mhi[slice_],
                    mesh_band_floor=aligned_floor,parent_mesh_target_lower_mass=g0[slice_],parent_mesh_target_upper_mass=g1[slice_])
                targets.update({stem+k:v for k,v in fields.items()})
        self.applied=any(v['targeted'] for k,v in self.mesh_denominator.items() if k.endswith('active_near'))
        copyfile(self.reference_fixed,self.out/'fixed-input-events.npz')
        self.stage.npz_atomic(self.out/'mesh-target-input-events.npz',**targets)
        self.stage.put(self.out/'ablation-target-protocol.json',dict(
            ablation='parent mesh first-hit targets at identical real-selected footprints',scan=self.scan,
            mesh=str(self.parent_mesh),mesh_sha256=self.mesh_sha,reference=str(self.reference),
            reference_fixed_events_sha256=self.stage.sha(self.reference_fixed),target_half_width_m=HALF_WIDTH_M,
            native_near_m=NATIVE_NEAR_M,script_sha256=self.stage.sha(Path(__file__)),
            target_scope='Measured depth bounds and measured widths are never used in gradient computation.'))
        current.update(arm='mesh_agreement',ablation_target_protocol_sha256=self.stage.sha(self.out/'ablation-target-protocol.json'))
        self.stage.put(self.out/'protocol.json',current)
        self.stage.put(self.out/'initial-events.json',dict(selected=self.before,mesh_target_selected=self.mesh_before,
                       mesh_target_denominator=self.mesh_denominator))

    def finish(self):
        import torch

        if self.schedule != self.baseline_result['render_schedule']:
            raise ValueError('Camera replay schedule differs from the sealed exact arm')
        after,mesh_after,store={}, {}, {}
        for cam in self.cameras:
            camera=exact.base.key(cam)
            with torch.no_grad():
                real=self.raw_render(cam,self.gaussians,self.pipe,self.bg,prefix_bounds=self.real_cache[camera],prefix_half_width=0.) if self.real_cache[camera] is not None else None
                mesh=self.raw_render(cam,self.gaussians,self.pipe,self.bg,prefix_bounds=self.cached[camera],prefix_half_width=0.) if self.cached[camera] is not None else None
            for group in GROUPS:
                key=f'{camera}/{group}'
                for source,xy,label,report in ((real,self.real_xy[key],'',after),
                    (mesh,self.layouts[key]['xy'],'mesh_target_',mesh_after)):
                    lo,hi,alpha=exact.masses(source,xy) if len(xy) else (np.empty(0),)*3
                    report[key]=exact.summary(lo,hi,alpha)
                    for field,value in (('lower_mass',lo),('upper_mass',hi),('alpha',alpha)):
                        store[f'{camera}_{group}_{label}{field}']=value
        self.stage.npz_atomic(self.out/'final-input-events.npz',**store)
        self.stage.put(self.out/'events-result.json',dict(before=self.before,after=after,
            mesh_target_before=self.mesh_before,mesh_target_after=mesh_after,mesh_target_denominator=self.mesh_denominator,
            arm='mesh_agreement',loss_applied=self.applied,n_render_iterations=len(self.schedule),
            n_optimizer_steps=len(self.schedule)-1,render_schedule=self.schedule))


def main():
    parser=argparse.ArgumentParser(description=__doc__,add_help=False, allow_abbrev=False)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--parent-mesh',type=Path,required=True)
    parser.add_argument('--parent-mesh-sha256',required=True)
    args,remaining=parser.parse_known_args()
    if any(x=='--arm' or x.startswith('--arm=') for x in remaining):
        parser.error('Mesh-agreement is the only arm of this entry point')

    def construct(*a,**k):
        return MeshAgreement(*a,**k,reference=args.reference_run,parent_mesh=args.parent_mesh,
                             expected_sha=args.parent_mesh_sha256)

    with patch.object(exact,'PrefixRun',construct), patch.object(sys,'argv',[sys.argv[0],*remaining,'--arm','prefix']):
        exact.main()


if __name__=='__main__':
    main()
