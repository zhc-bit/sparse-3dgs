"""R6 paired native continuation on a copy. No held-out views are opened.

A4 projects native Adam to all admitted input rows. A5 transports the admitted
surfel centres and tangent frames using a shared parent-mesh chart. The native
exporter must be run separately and guarded before any scientific promotion.
"""
from __future__ import annotations

import argparse
import builtins
import copy
import hashlib
import inspect
import os
from pathlib import Path
import random
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import r4_c5_prefix as native
from . import r5_a3_all_views as a3
from . import r5_a4_opacity_diagnostic as boxes
from . import r5_a4_xyz_diagnostic as sweep
from .r5_a4_projected_adam import ProjectedAdamRows, require_fixed_topology
from . import real_anchor_surface as io


CFG = dict(centre_m=.002, max_logit=.75, max_native_radius_px=24,
           first_coverage_update=251, max_rgb=.15, max_alpha=.10, tol=2e-6,
           min_front_grad=1e-8, max_mesh_pin_shift_m=.0002,
           scales=[1., .5, .25, .125, .0625, .03125])
K = native.base.key


def seed_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def reset_seed(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state(state[3])


def compare_state(a, b):
    """All native Gaussian fields and optimizer groups, hyperparameters and steps."""
    report = dict(exact=True, tensors=0, different=0, max_abs_delta=0., finite=True, changed=[])
    def visit(x,y,key):
        if torch.is_tensor(x):
            if (x.shape,x.dtype,x.device) != (y.shape,y.dtype,y.device):
                raise RuntimeError("State layout drift at "+key)
            report["tensors"] += 1
            eq = torch.equal(x.contiguous().reshape(-1).view(torch.uint8),
                             y.contiguous().reshape(-1).view(torch.uint8))
            if not eq:
                report["different"] += 1
                report["exact"] = False
                report["changed"].append(key)
                d = (x.detach().double()-y.detach().double()).abs()
                if not torch.isfinite(d).all():
                    report["finite"] = False
                else:
                    report["max_abs_delta"] = max(report["max_abs_delta"], float(d.max()))
        elif isinstance(x, np.ndarray):
            if not np.array_equal(x,y):
                raise RuntimeError("NumPy state drift at "+key)
        elif isinstance(x, dict):
            if set(x)!=set(y):
                raise RuntimeError("Unexpected optimizer keys at "+key)
            for name in x:
                visit(x[name],y[name],key+"/"+str(name))
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):
                raise RuntimeError("State length drift at "+key)
            for i,(l,r) in enumerate(zip(x,y)):
                visit(l,r,key+"/"+str(i))
        elif x!=y:
            raise RuntimeError("Scalar state drift at "+key)
    visit(a,b,"state")
    return report


def captured(g):
    return (g.capture(), g.mip_filter if g.use_mip_filter else None,
            g.use_mip_filter, g.percent_dense, g.max_sh_degree)


def restore(g, snapshot, opt):
    # The native capture omits the MIP filter. Restore it together with all
    # Gaussian row buffers, including the pre-split optimizer registration.
    c, mip, use, fraction, degree = copy.deepcopy(snapshot)
    g.restore(c, opt)
    g.use_mip_filter = use
    if use:
        g.mip_filter = mip
    g.percent_dense, g.max_sh_degree = fraction, degree
    g.optimizer.zero_grad(set_to_none=True)
    report = compare_state(snapshot, captured(g))
    if not report["exact"]:
        raise RuntimeError("Non-exact rollback: "+str(report))
    return report


def save_state(path, g, iteration, extras=None):
    tmp = path.with_suffix(".partial")
    torch.save(dict(native=captured(g), iteration=iteration, random_state=seed_state(), extras=extras), tmp)
    os.replace(tmp, path)


class Overlay:
    """Use the existing isolated trainer and compile a first-step reference
    directly from the same native loss body, including depth-order RNG draws.
    """
    def __init__(self):
        self.sha = None

    def __call__(self, source, filename, mode, *args, **kwargs):
        key = "_r4_prefix.prepare(viewpoint_cams,render,gaussians,pipe,background)"
        if isinstance(source, str) and key in source:
            a = source.index("        gaussians.update_learning_rate(iteration)")
            b = source.index("        total_loss.backward()",a)+len("        total_loss.backward()")
            step = source[a:b].replace(
                "total_loss = _r4_prefix.loss(viewpoint_cam,render_pkg,total_loss + total_regularization_loss)",
                "total_loss = total_loss + total_regularization_loss")
            if "_r4_prefix.loss" in step:
                raise ValueError("Unexpected native loss insertion")
            probe = """
    def _r6_probe(gaussians, use_chart_view_every_n_iter=use_chart_view_every_n_iter):
        iteration = 7001
        viewpoint_idx_stack = None
        dense_viewpoint_idx_stack = None
""" + step + """
        gaussians.optimizer.step()
        gaussians.optimizer.zero_grad(set_to_none=True)
        return viewpoint_cam.image_name, float(total_loss.detach())
    _r4_prefix.arm_transaction(opt, first_iter + 1, _r6_probe)
"""
            for old,new,n in (
                ("gaussians.optimizer.step()", "_r4_prefix.projected_step(gaussians)",1),
                ("gaussians.compute_mip_filter(cameras=", "_r4_prefix.native_mip_filter(gaussians, cameras=",3),
                ("    first_iter += 1",probe+"    first_iter += 1",1)):
                if source.count(old)!=n:
                    raise ValueError("Trainer interface changed near "+old)
                source=source.replace(old,new)
            self.sha = hashlib.sha256(source.encode()).hexdigest()
        return builtins.compile(source, filename, mode, *args, **kwargs)


def mass_change(old, new):
    low, high, floor = old
    front, upper = new
    oldband, band = high-low, upper-front
    eps = CFG["tol"]
    ok = (low <= .05+eps)&(oldband >= floor-eps)
    violation = (front > .05+eps)|(band < floor-eps)
    err = lambda f,b: np.maximum(0.,f-.05)+np.maximum(0.,floor-b)
    return dict(protected_initial=int(ok.sum()), newly_broken=int((ok&violation).sum()),
                rescued=int((~ok&~violation).sum()), samples=len(low),
                violation_drop=float((err(low,oldband)-err(front,band)).sum()))


def channel_maps(pkg):
    return {k:pkg[k].detach().clone() for k in ("render","rend_alpha","surf_depth")}


class Surface(native.PrefixRun):
    def __init__(self, *args, cfg, overlay, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg, self.overlay = cfg,overlay
        self.mode=cfg.mode
        self.frontend=cfg.frontend
        self.shared=self.mode not in ("a4","vanilla")
        self.updates=0
        self.charts=None
        self.split=None

    @torch.no_grad()
    def prepare(self, cameras, render, gaussians, pipe, bg):
        self.cameras, self.gaussians, self.pipe, self.bg=cameras,gaussians,pipe,bg
        self.old_maps, self.old_mass, self.natives = {}, {}, {}
        ref = self.cfg.reference_a3_run
        done = io.read(ref/"complete.json")
        p = io.verified(ref/"fixed-input-events.npz",done["fixed_events_sha256"])
        expected = io.read(io.verified(ref/"events-result.json",done["results_sha256"]))
        self.schedule_ref = expected["render_schedule"]
        rev, now = io.read(ref/"protocol.json"), io.read(self.out/"protocol.json")
        required = set(a3.PAIR_KEYS)-{"patched_trainer_sha256"}
        if self.frontend=="i3":
            required -= {"parent_protocol_sha256","parent_checkpoint_sha256"}
        mismatch = [k for k in required if rev[k]!=now[k]]
        if (mismatch or int(rev["scan"])!=self.scan or sorted(map(K,cameras))!=list(native.VIEWS)
                or len(self.schedule_ref)!=500 or expected["n_optimizer_steps"]!=499):
            raise ValueError("A3 reference identity mismatch: "+str(mismatch))
        with np.load(p,allow_pickle=False) as f:
            arrays={k:f[k] for k in f.files}
        self.before={}
        for cam in cameras:
            cid=K(cam)
            w,h=cam.image_width,cam.image_height
            if [w,h]!=list(self.data[cid]["native_render_wh"]):
                raise ValueError("Mismatched native resolution")
            # Verify actual physical ray field via exact A2 reconstruction.
            native.guarded_rays(cam,self.data[cid])
            parts=[f"{cid}_{kind}_" for kind in a3.GROUPS]
            xy,lo,hi=[np.concatenate([arrays[prefix+key] for prefix in parts])
                      for key in ("xy","lower","upper")]
            self.cached[cid]=native.bounds_map(range(len(xy)),xy,lo,hi,w,h)
            pkg=self.raw_render(cam,gaussians,pipe,bg,prefix_bounds=self.cached[cid],prefix_half_width=0.)
            self.old_maps[cid]=channel_maps(pkg)
            self.natives[cid]=pkg["radii"].detach().clone()
            for prefix,group in zip(parts,a3.GROUPS):
                name=f"{cid}/{group}"
                xy=arrays[prefix+"xy"]
                low,high,alpha=native.masses(pkg,xy)
                for key,v in zip(("parent_lower_mass","parent_upper_mass","parent_alpha"),(low,high,alpha)):
                    if self.frontend=="i1":
                        np.testing.assert_allclose(arrays[prefix+key],v,atol=3e-6,rtol=0)
                    else:
                        arrays[prefix+key]=v
                if self.frontend=="i3":
                    arrays[prefix+"band_floor"]=np.maximum(.5,high-low-.05)
                floor=arrays[prefix+"band_floor"]
                self.layouts[name]=dict(xy=xy,lower=arrays[prefix+"lower"],upper=arrays[prefix+"upper"],floor=floor)
                self.old_mass[name]=(low,high,floor)
                self.before[name]=native.summary(low,high,alpha)
        self.applied=self.mode!="vanilla"
        if self.frontend=="i1":
            shutil.copyfile(p,self.out/"fixed-input-events.npz")
        else:
            io.npz_atomic(self.out/"fixed-input-events.npz",**arrays)
        now.update(arm=self.mode,frontend=self.frontend,r6_policy=CFG,overlay_sha256=self.overlay.sha,
                   executor_sha256=io.sha(Path(__file__)),reference_A3_file_sha256=io.sha(p),
                   parent_mesh=str(self.cfg.parent_mesh),parent_mesh_sha256=io.sha(self.cfg.parent_mesh),
                   scope="Input-only copy. Thresholds recomputed on I3, physical slots and weights unchanged.")
        io.put(self.out/"protocol.json",now)
        io.put(self.out/"initial-events.json",dict(selected=self.before))

    def native_mip_filter(self,g,**kwargs):
        if self.mode=="vanilla" or not hasattr(self,"parent"):
            g.compute_mip_filter(**kwargs)
        # Shape trials freeze the parent MIP for every row to avoid implicit
        # changes of opacity and footprint in nominally fixed rows.

    def effects(self):
        g=self.gaussians
        score,protect=(g.get_xyz.new_zeros(len(g.get_xyz)) for _ in range(2))
        by_camera={}
        for cam in self.cameras:
            cid=K(cam)
            with torch.enable_grad():
                pkt=self.raw_render(cam,g,self.pipe,self.bg,prefix_bounds=self.cached[cid],prefix_half_width=0.)
                for kind in a3.GROUPS:
                    tag=f"{cid}/{kind}"
                    xy=self.layouts[tag]["xy"]
                    low,high,floor=self.old_mass[tag]
                    ok=(low<=.05+CFG["tol"])&((high-low)>=floor-CFG["tol"])
                    for repair,which,dest in ((True,~ok,score),(False,ok,protect)):
                        if not which.any():
                            continue
                        x,y=torch.as_tensor(xy[which].T,dtype=torch.long,device=g._xyz.device)
                        scalar=pkt["prefix_lower" if repair else "prefix_upper"][y,x].sum()
                        grad=torch.autograd.grad(scalar,g._opacity,retain_graph=True)[0].detach().flatten()
                        if not torch.isfinite(grad).all():
                            raise ValueError("Non-finite native sensitivity")
                        dest.add_(grad.clamp_min(0))
                        by_camera[tag+("/repair" if repair else "/protect")]=int((grad>CFG["min_front_grad"]).sum())
            del pkt
        return score,protect,by_camera

    @torch.no_grad()
    def scope(self):
        g=self.gaussians
        score,protect,by_cam=self.effects()
        ids=torch.where(score>CFG["min_front_grad"])[0]
        keep=torch.ones_like(ids,dtype=torch.bool)
        cap=CFG["centre_m"]
        splat=g.get_covariance(1.)[ids]
        cand={}
        for cam in self.cameras:
            cid=K(cam)
            w,h=cam.image_width,cam.image_height
            centre,r,valid,zmin,norms=sweep.native_centres(splat,cam.full_proj_transform,w,h)
            nr=self.natives[cid][ids]
            ok=(nr==0)|((nr-r).abs()<=1.)
            # Preselect from ray gradients, not a truncation of event centres.
            # A conservative disk envelope accommodates arbitrary changes of
            # tangent orientation with bounded support across all three views.
            reach=cap+3*1.25*g.get_scaling[ids].double().norm(dim=1)
            denom=zmin-reach*norms[2]
            move=reach[:,None]*(norms[:2]+(centre.abs()+r[:,None])*norms[2])/denom[:,None].clamp_min(.001)
            finite=(denom>.001)&torch.isfinite(move).all(1)
            radius=torch.maximum(nr.double(),r)+2*move.max(1).values.ceil()+18.
            lo,hi,visible=sweep.projected_rect(centre,radius,w,h)
            keep &= valid&finite&ok&(nr<=CFG["max_native_radius_px"])
            cand[cid]=(lo,hi,visible)
        rows=ids[keep]
        conflict=protect[rows]>CFG["min_front_grad"]
        self.records=dict(positive_rows=ids.cpu().numpy(),approved_rows=rows.cpu().numpy(),
                          repair_grad=score[rows].cpu().numpy(),protect_grad=protect[rows].cpu().numpy(),
                          conflict_rows=rows[conflict].cpu().numpy())
        self.masks={}
        for cam in self.cameras:
            cid=K(cam)
            lo,hi,vis=cand[cid]
            mask=np.zeros((cam.image_height,cam.image_width),bool)
            take=keep&vis
            ll=lo[take].long().cpu().numpy()
            hh=hi[take].long().cpu().numpy()
            for (x,y),(u,v) in zip(ll,hh):
                mask[y:v+1,x:u+1]=True
            self.masks[cid]=torch.as_tensor(mask,device=rows.device)
            self.records[f"{cid}_sweep"]=mask
            self.records[f"{cid}_bounds"]=np.column_stack([ids[take].cpu().numpy(),ll,hh])
        self.scopestats=dict(native_grad_positive=len(ids),approved_rows=len(rows),
                             shared_conflict_rows=int(conflict.sum()),by_camera=by_cam,
                             swept_pixels={str(k):int(v.sum()) for k,v in self.masks.items()})
        return rows


    def probe(self,g):
        reset_seed(self.rng)
        with torch.enable_grad():
            cam,loss=self.probe_fn(g)
        return dict(camera=cam,loss=loss,state=copy.deepcopy(captured(g)),rng=seed_state())

    def arm_transaction(self,opt,first_iteration,probe):
        require_fixed_topology(opt,first_iteration,opt.iterations)
        if first_iteration!=7001 or opt.iterations!=7500:
            raise ValueError("Only paired 7000 to 7500 replay is supported")
        self.opt=opt
        g=self.gaussians
        self.probe_fn=probe
        self.rng=seed_state()
        self.parent=copy.deepcopy(captured(g))
        if self.mode=="vanilla":
            return
        baseline=copy.copy(g)
        restore(baseline,self.parent,opt)
        self.baseline=self.probe(baseline)
        del baseline
        reset_seed(self.rng)
        ids=self.scope()
        if self.shared:
            from .r6_chart import Chart
            self.charts=Chart(self, ids)
            ids=self.charts.rows
        self.ids=ids
        self.xyz=g._xyz.detach()[ids].clone()
        self.logit=g._opacity.detach()[ids].clone()
        self.projected=ProjectedAdamRows(g.optimizer,ids,groups=("opacity","xyz","scaling","rotation")
                                  if self.shared else ("xyz","opacity"),mip_filter=g.mip_filter if g.use_mip_filter else None)
        self.records["optimizable_rows"]=ids.cpu().numpy()
        self.scopestats.update(optimizable_rows=len(ids),cloud_rows=len(g._xyz),
                               support_policy="All A3 slots. Pre-anchor opacity gradients with finite source bounds.")
        io.npz_atomic(self.out/"source-influence.npz",**self.records)
        io.put(self.out/"localization-initial.json",self.scopestats)
        if self.split is None and not compare_state(self.parent,captured(g))["exact"]:
            raise RuntimeError("Zero action drift")
        reset_seed(self.rng)
        print("R6 paired scope",self.mode,len(ids),"of",self.scopestats["native_grad_positive"],flush=True)

    @torch.no_grad()
    def projected_step(self,g):
        if self.mode=="vanilla":
            g.optimizer.step()
            self.updates+=1
            return
        if len(self.ids)==0:
            return
        if self.shared:
            self.charts.step(g)
            g._xyz.grad=g._rotation.grad=g._scaling.grad=None
        if self.updates+1<CFG["first_coverage_update"]:
            g._opacity.grad=None
        self.projected.step(g.optimizer)
        if not self.shared:
            d=g._xyz[self.ids]-self.xyz
            g._xyz[self.ids]=self.xyz+d*(CFG["centre_m"]/d.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp_max(1.)
        g._opacity[self.ids]=self.logit+(g._opacity[self.ids]-self.logit).clamp(-CFG["max_logit"],CFG["max_logit"])
        self.updates+=1
        if self.updates==250:
            save_state(self.out/"shape-state.pth",g,7250,self.charts.state() if self.shared else None)
            io.put(self.out/"shape-guards.json",self.guard())
            if self.shared:
                self.charts.export("shape-mesh.ply",1.)

    @torch.no_grad()
    def guard(self):
        g=self.gaussians
        checks={}
        for cam in self.cameras:
            cid=K(cam)
            pkt=self.raw_render(cam,g,self.pipe,self.bg,prefix_bounds=self.cached[cid],prefix_half_width=0.)
            region=self.masks[cid]
            diffs={}
            changed=torch.zeros_like(region)
            for key,val in self.old_maps[cid].items():
                dist=(val-pkt[key]).abs().max(0).values
                if not torch.isfinite(dist).all():
                    raise RuntimeError("Non-finite native maps")
                changed|=dist>CFG["tol"]
                diffs[key]=[float(dist.masked_fill(region,0).max()),float(dist.masked_fill(~region,0).max())]
            event={}
            for kind in a3.GROUPS:
                name=f"{cid}/{kind}"
                lo,hi,_=native.masses(pkt,self.layouts[name]["xy"])
                event[kind]=mass_change(self.old_mass[name],(lo,hi))
            checks[str(cid)]=dict(events=event,max_change_out_in=diffs,changed_pixels=int(changed.sum()),
                                  leaked_pixels=int((changed&~region).sum()))
        broken=sum(y["newly_broken"] for x in checks.values() for y in x["events"].values())
        rescue=sum(y["rescued"] for x in checks.values() for y in x["events"].values())
        drop=sum(y["violation_drop"] for x in checks.values() for y in x["events"].values())
        ok=broken==0 and all(x["leaked_pixels"]==0 and x["max_change_out_in"]["render"][1]<=CFG["max_rgb"]+CFG["tol"]
                  and x["max_change_out_in"]["rend_alpha"][1]<=CFG["max_alpha"]+CFG["tol"] for x in checks.values())
        d=(g._xyz[self.ids]-self.xyz).norm(dim=1)
        largest=float(d.max()) if len(d) else 0.
        return dict(by_camera=checks,broken=broken,rescued=rescue,violation_drop=drop,
                    max_displacement_m=largest,passes_guards=ok and largest<=CFG["centre_m"]+1.e-6,
                    moved_rows=int((d>1.e-7).sum()))

    def undo_and_probe(self):
        g=self.gaussians
        rollback=restore(g,self.parent,self.opt)
        reset_seed(self.rng)
        rng_restore=compare_state(self.rng,seed_state())
        step=self.probe(g)
        numerical=compare_state(self.baseline["state"],step["state"])
        rng=compare_state(self.baseline["rng"],step["rng"])
        same_cam=self.baseline["camera"]==step["camera"]
        loss_delta=abs(self.baseline["loss"]-step["loss"])
        restore(g,self.parent,self.opt)
        reset_seed(self.rng)
        return dict(rollback=rollback,initial_rng=rng_restore,step_comparison=numerical,
                    native_loss_abs_delta=loss_delta,post_step_rng=rng,probe_camera=step["camera"],same_camera=same_cam,
                    exact=bool(rollback["exact"] and rng_restore["exact"] and numerical["exact"]
                               and rng["exact"] and same_cam and loss_delta==0.))

    def finish(self):
        if self.schedule!=self.schedule_ref:
            raise RuntimeError("Unexpected camera order")
        if self.mode=="vanilla":
            super().finish()
            io.put(self.out/"localization-final.json",dict(mode=self.mode,actual_attempted_updates=self.updates))
            return
        g=self.gaussians
        audit=self.projected.verify(g.optimizer,mip_filter=g.mip_filter if g.use_mip_filter else None)
        trial=self.guard()
        if self.shared:
            self.charts.export("trial-mesh.ply",1.)
        g.save_ply(str(self.out/"trial-cloud.ply"))
        save_state(self.out/"trial-state.pth",g,7500,self.charts.state() if self.shared else None)
        full_op=g._opacity.detach()[self.ids].clone()
        full_xyz=g._xyz.detach()[self.ids].clone()
        steps=[]
        accepted=0.
        with torch.no_grad():
            for scale in CFG["scales"] if self.updates else []:
                if self.shared:
                    self.charts.apply(g,scale)
                else:
                    g._xyz[self.ids]=self.xyz+scale*(full_xyz-self.xyz)
                g._opacity[self.ids]=self.logit+scale*(full_op-self.logit)
                review=self.guard()
                review.update(scale=scale)
                steps.append(review)
                if review["passes_guards"] and review["violation_drop"]>1.e-5:
                    if self.shared:
                        verdict=self.charts.export("pending-mesh.ply",scale,guard=True)
                        review.update(mesh=verdict)
                        if not verdict["passes_guards"]:
                            continue
                    accepted=scale
                    break
        chosen=copy.deepcopy(captured(g)) if accepted else None
        rng=seed_state()
        p0=self.undo_and_probe()
        if accepted:
            restore(g,chosen,self.opt)
            reset_seed(rng)
            if self.shared:
                os.replace(self.out/"pending-mesh.ply",self.out/"shared-mesh.ply")
        elif self.shared:
            shutil.copyfile(self.cfg.parent_mesh,self.out/"shared-mesh.ply")
        final=self.guard() if accepted or self.split is None else None
        if not accepted and self.split is None and any(x["changed_pixels"] for x in final["by_camera"].values()):
            raise RuntimeError("Rollback changed replayed input maps")
        super().finish()
        io.put(self.out/"localization-final.json",dict(mode=self.mode,frontend=self.frontend,
               actual_attempted_updates=self.updates,projection_audit=audit,parent_rollback=p0,
               raw_trial=trial,backtracking=steps,accepted_scale=accepted,accepted_source_trial=bool(accepted),
               returned_parent=not bool(accepted),final=final,would_commit=False,
               note="Copy only. A standard remesh and safety replay are required separately. "
                    "Probe runs native 7001 from the full restored parent and an independent parent copy."))
        print("R6 trial",self.mode,"updates",self.updates,"initial broken",trial["broken"],
              "rescued",trial["rescued"],"scale",accepted,"probe",p0["exact"],flush=True)


def main():
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--mode",required=True,choices=("vanilla","a4","a5","split","area","conflict"))
    parser.add_argument("--frontend",default="i1",choices=("i1","i3"))
    parser.add_argument("--reference-a3-run",type=Path,required=True)
    parser.add_argument("--parent-mesh",type=Path,required=True)
    parser.add_argument("--scene",type=Path)
    cfg,remaining=parser.parse_known_args()
    if cfg.frontend=="i3" and cfg.scene is None:
        parser.error("Supply the I3-matched physical scene")
    for name in ("reference_a3_run","parent_mesh","scene"):
        path=getattr(cfg,name)
        if path is not None:
            path=path.resolve(strict=True)
            if a3.ROOT not in path.parents:
                parser.error("Experiment paths must stay inside VRLab")
            setattr(cfg,name,path)
    if any(a=="--arm" or a.startswith("--arm=") for a in remaining):
        parser.error("Use --mode")
    overlay=Overlay()
    job={}
    def create(*args,**kwargs):
        job["run"]=Surface(*args,**kwargs,cfg=cfg,overlay=overlay)
        return job["run"]
    entry=inspect.getsource(native.main)
    if cfg.scene is not None:
        old="expected_scene=(args.source/'e2'/f'scan{args.scan}'/'native').resolve()"
        if entry.count(old)!=1:
            raise RuntimeError("Native scene check changed")
        entry=entry.replace(old,"expected_scene=_r6_scene")
    env=dict(native.__dict__,compile=overlay,PrefixRun=create,_r6_scene=cfg.scene)
    exec(compile(entry,str(Path(__file__))+"-runner","exec"),env)
    with patch.object(sys,"argv",[sys.argv[0],*remaining,"--arm","vanilla" if cfg.mode=="vanilla" else "prefix"]):
        env["main"]()
    run=job["run"]
    result=io.read(run.out/"events-result.json")
    result.update(arm=cfg.mode,frontend=cfg.frontend,n_nominal_steps=result["n_optimizer_steps"],
                  n_optimizer_steps=run.updates)
    io.put(run.out/"events-result.json",result)
    receipt=io.read(run.out/"complete.json")
    receipt.update(results_sha256=io.sha(run.out/"events-result.json"),
                   localization_final_sha256=io.sha(run.out/"localization-final.json"),
                   actual_optimizer_steps=run.updates)
    if run.shared:
        receipt["shared_mesh_sha256"]=io.sha(run.out/"shared-mesh.ply")
    io.put(run.out/"complete.json",receipt)


if __name__=="__main__":
    main()

