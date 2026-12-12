"""R6 counterfactual rollback by chart and coverage row, from sealed A5.

This is an offline source-only projection of the original 499-update proposal.
It never calls an optimizer or reads a held-out or scan-derived measurement.
All selectors replay the same topology. Every accepted tentative endpoint
must pass a fresh global source replay on the serialized PLY.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import r6_surface as core
from . import r6_chart as chart
from . import real_anchor_surface as io


MODES={"global32":(1/32,1/32,False),"local32":(1/32,1/32,True),
       "local1":(1.,1.,True),"shape1":(1.,0.,True),"opacity1":(0.,1.,True)}
MAX_ROUNDS=8
TOL=.0002
THREADS=2


class Done(Exception):
    pass


def mark_overlaps(bad_mask,rect):
    """Return admitted rows whose inclusive footprint intersects an offending pixel."""
    if not bad_mask.any():
        return np.zeros(len(rect),bool)
    ii=np.pad(np.cumsum(np.cumsum(bad_mask.astype(np.int32),axis=1),axis=0),((1,0),(1,0)))
    x,y,r,b=rect.T
    return (ii[b+1,r+1]-ii[y,r+1]-ii[b+1,x]+ii[y,x])>0


def conflicting_faces(tri,owner,face_ids):
    valid=np.unique(face_ids[face_ids>=0])
    involved=np.unique(owner[tri[valid]])
    return involved[involved>=0]


def native_rect(g,ids,cam,radii):
    """Tile-independent inner estimate for attribution. Verification uses the
    complete unmasked render and separately checks the predeclared swept ROI.
    """
    splats=g.get_covariance(1.)[ids]
    w,h=cam.image_width,cam.image_height
    centre,radius,ok=core.boxes.project_disk_aabb(splats,cam.full_proj_transform,w,h)
    radius=torch.maximum(radii[ids].double(),radius)+2.
    lo,hi,on=core.sweep.projected_rect(centre,radius,w,h)
    admit=ok&on&(radii[ids]>0)
    rect=torch.cat((lo,hi),1)
    rect[~admit]=0.
    return rect.long().cpu().numpy(),admit.cpu().numpy()


def packet_ranges(run):
    return {core.K(cam):native_rect(run.gaussians,run.ids,cam,run.natives[core.K(cam)])
            for cam in run.cameras}


def offender_rows(run,old_boxes):
    rows=np.zeros(len(run.ids),bool)
    count={}
    for cam in run.cameras:
        cid=core.K(cam)
        g=run.gaussians
        pkg=run.raw_render(cam,g,run.pipe,run.bg,prefix_bounds=run.cached[cid],prefix_half_width=0.)
        old=run.old_maps[cid]
        bad=((pkg["render"]-old["render"]).abs().max(0).values>core.CFG["max_rgb"]+core.CFG["tol"])
        bad|=(pkg["rend_alpha"][0]-old["rend_alpha"][0]).abs()>core.CFG["max_alpha"]+core.CFG["tol"]
        for key in old:
            bad|=(~run.masks[cid])&((pkg[key]-old[key]).abs().max(0).values>core.CFG["tol"])
        bad=bad.cpu().numpy()
        for group in core.a3.GROUPS:
            label=f"{cid}/{group}"
            xy=run.layouts[label]["xy"]
            low,high,floor=run.old_mass[label]
            lo,hi,_=core.native.masses(pkg,xy)
            prior=(low<=.050002)&(high-low>=floor-2.e-6)
            failed=prior&((lo>.050002)|(hi-lo<floor-2.e-6))
            x,y=xy[failed].T
            bad[y,x]=True
        count[str(cid)]=int(bad.sum())
        if not bad.any():
            continue
        for rect,seen in (old_boxes[cid],native_rect(g,run.ids,cam,pkg["radii"])):
            rows|=mark_overlaps(bad,rect)&seen
    return rows,count


def crosses(verts,faces):
    p=verts[faces]
    return np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])


def guards(mesh,owner,incident,normal,vertices,book,scene=None):
    import open3d as o3d
    tri=np.asarray(mesh.triangles)
    current=np.asarray(mesh.vertices)
    touched=tri[incident]
    alt=crosses(current,touched)
    flip=((normal*alt).sum(1)<=0)&(np.linalg.norm(normal,axis=1)>0.)
    moved=(np.abs(current[touched]-vertices[touched])>1e-9).any(axis=(1,2))
    bad_faces=[incident[flip]]
    if scene is None:
        scene=o3d.t.geometry.RaycastingScene(nthreads=THREADS)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    stats={}
    bad=0
    for cid,(rays,before,face) in book.items():
        now,new_face,_=io.cast(scene,rays,THREADS)
        lost=np.isfinite(now)!=np.isfinite(before)
        err=np.where(np.isfinite(now)&np.isfinite(before),np.abs(now-before),0.)
        moved_pin=err>TOL
        failed=lost|moved_pin
        bad+=int(failed.sum())
        bad_faces.extend([face[failed],new_face[failed]])
        stats[str(cid)]=dict(anchors=len(rays),changed_hit=int(lost.sum()),
                             moved=int(moved_pin.sum()),max_motion_mm=float(err.max(initial=0)*1000))
    which=conflicting_faces(tri,owner,np.concatenate(bad_faces))
    area=np.linalg.norm(normal[moved],axis=1).sum()*.5e6
    return which,dict(bad_pins=bad,flips=int(flip.sum()),bad_charts=len(which),
                      changed_faces=int(moved.sum()),area_mm2=float(area),
                      views=stats,passes_guards=bool(not bad and not flip.any()))


class Frozen(chart.Chart):
    @torch.no_grad()
    def __init__(self,run,folder):
        from utils.general_utils import build_rotation
        self.folder=folder
        self.run=run
        self.base_out=run.out
        self.g=g=run.gaussians
        self.parent=run.cfg.parent_mesh
        self.mesh,scene=io.mesh_scene(self.parent,THREADS)
        self.tri=np.asarray(self.mesh.triangles)
        self.vertices=np.asarray(self.mesh.vertices).copy()
        self.book={}
        for cid,view in run.data.items():
            uv=view["anchor_uv"]
            rays=io.raw_rays(view,uv[np.isfinite(uv).all(1)])
            z,face,_=io.cast(scene,rays,THREADS)
            self.book[cid]=(rays,z,face)
        del scene
        self.front=io.read(folder/"protocol.json")
        current=io.read(run.out/"protocol.json")
        if self.front["arm"]!="a5" or self.front["frontend"]!="i1" or any(
                self.front[k]!=current[k] for k in ("scan","parent_checkpoint_sha256","parent_mesh_sha256",
                       "r3_inputs_sha256","evidence_sha256","reference_A3_file_sha256","r6_policy")):
            raise ValueError("A5 trial and replay parent must agree")
        if io.sha(folder/"fixed-input-events.npz")!=io.sha(run.out/"fixed-input-events.npz"):
            raise ValueError("Paired events changed")
        if io.read(folder/"localization-final.json")["actual_attempted_updates"]!=499:
            raise ValueError("Only complete A5 trials can be replayed")
        packet=torch.load(folder/"trial-state.pth",map_location=None)
        self.full=packet["native"]
        self.extras=packet["extras"]
        self.data=stored=np.load(folder/"source-influence.npz",allow_pickle=False)
        self.rows=run.ids=torch.as_tensor(stored["chart_rows"],device=g._xyz.device,dtype=torch.long)
        self.idx=stored["chart_id"].astype(int)
        self.assigned=torch.as_tensor(self.idx,device=g._xyz.device,dtype=torch.long)
        self.q=packet["extras"]["control"].detach().clone()
        self.full_q=self.q.clone()
        self.vid=stored["chart_vertex"]
        self.labels=stored["chart_vertex_id"]
        self.direction=stored["chart_vertex_direction"]
        self.owner=np.full(len(self.vertices),-1,np.int64)
        self.owner[self.vid]=self.labels
        self.incident=np.flatnonzero((self.owner[self.tri]>=0).any(1))
        self.normal=crosses(self.vertices,self.tri[self.incident])
        self.xyz=run.xyz=g._xyz[self.rows].clone()
        self.quat=g._rotation[self.rows].clone()
        self.scale=g._scaling[self.rows].clone()
        self.logit=g._opacity[self.rows].clone()
        self.full_op=self.full[0][6][self.rows]
        self.axes=build_rotation(self.quat).transpose(1,2)
        self.refq,self.refs=chart.transport(self.quat,self.axes,self.axes[:,:2])
        tensor=lambda a: torch.as_tensor(a,dtype=self.xyz.dtype,device=self.xyz.device)
        self.axis=tensor(stored["chart_axis"][self.idx])
        self.phi=tensor(stored["chart_phi"][:,None])
        self.slope=(self.axes[:,:2]*tensor(stored["chart_grad"])[:,None,:]).sum(2,keepdim=True)
        run.masks={cid:torch.as_tensor(stored[f"{cid}_sweep"],device=self.xyz.device) for cid in self.book}
        self.old_boxes=packet_ranges(run)
        self.op_factor=torch.zeros_like(self.logit)
        for value,idx in zip(self.values(1.),(1,5,4)):
            if not torch.allclose(value,self.full[0][idx][self.rows],atol=2.e-6,rtol=0.):
                raise RuntimeError("A5 orphaned chart or inconsistent Gaussian association")
        self.old_state=copy.deepcopy(core.captured(g))
        self.current=current
        io.put(run.out/"lineage.json",dict(trial=str(folder),
            trial_sha256=io.sha(folder/"trial-state.pth"),correspondence_sha256=io.sha(folder/"source-influence.npz"),
            script_sha256=io.sha(Path(__file__)),input_protocol=io.sha(run.out/"protocol.json"),
            max_passes=MAX_ROUNDS,simultaneous_strategies=MODES,
            mesh_tolerance_m=TOL,stages="Frozen A5 trial, then local veto, independently replayed endpoints."))
        print("A5 frozen chart replay verified",len(self.rows),"rows and",len(np.unique(self.idx)),"charts",flush=True)

    @torch.no_grad()
    def set_state(self,shape,coverage):
        self.q.copy_(self.full_q*torch.as_tensor(shape,device=self.q.device,dtype=self.q.dtype))
        self.apply(self.g,1.)
        fixed=(self.q[self.assigned]==0.)
        for field,parent in ((self.g._xyz,self.xyz),(self.g._rotation,self.quat),(self.g._scaling,self.scale)):
            field[self.rows[fixed]]=parent[fixed]
        self.op_factor.copy_(torch.as_tensor(coverage[:,None],device=self.logit.device,dtype=self.logit.dtype))
        self.g._opacity[self.rows]=torch.where(self.op_factor==0.,self.logit,self.logit+self.op_factor*(self.full_op-self.logit))
        np.asarray(self.mesh.vertices)[self.vid]=self.vertices[self.vid]+self.direction*self.q.cpu().numpy()[self.labels,None]

    def evaluate_mesh(self):
        return guards(self.mesh,self.owner,self.incident,self.normal,self.vertices,self.book)

    @torch.no_grad()
    def one(self,name):
        import open3d as o3d
        initial_q,initial_a,local=MODES[name]
        shape=np.full(len(self.q),initial_q)
        opacity=np.full(len(self.rows),initial_a)
        folder=self.base_out/name
        folder.mkdir()
        history=[]
        accepted=False
        for trial in range(MAX_ROUNDS if local else 1):
            self.set_state(shape,opacity)
            gaussian=self.run.guard()
            bad_charts,mesh=self.evaluate_mesh()
            banned=np.unique(bad_charts)
            reports=dict(round=trial,G=gaussian,M=mesh,retained_rows=int((opacity>0).sum()),
                    retained_charts=int((shape[np.unique(self.idx)]>0).sum()),veto_charts=banned.tolist())
            history.append(reports)
            if gaussian["passes_guards"] and mesh["passes_guards"]:
                accepted=gaussian["violation_drop"]>1.e-5
                break
            if not local or trial+1==MAX_ROUNDS:
                break
            if len(banned):
                shape[banned]=0.
            if not gaussian["passes_guards"]:
                bad,offenders=offender_rows(self.run,self.old_boxes)
                reports.update(veto_pixels=offenders,veto_rows=int(bad.sum()))
                # Test independent coverage first. A second violation in the
                # same footprint can then withdraw the remaining shape.
                if np.any(opacity[bad]>0):
                    opacity[bad]=0.
                else:
                    shape[self.idx[bad]]=0.
            io.put(folder/"history.json",history)
        if accepted:
            dest=folder/"shared-mesh.ply"
            if not mesh["changed_faces"]:
                shutil.copyfile(self.parent,dest)
            elif not o3d.io.write_triangle_mesh(str(dest),self.mesh,write_vertex_normals=False):
                raise IOError("Shared export failed")
            reread,scene=io.mesh_scene(dest,THREADS)
            if not np.array_equal(self.tri,np.asarray(reread.triangles)):
                raise RuntimeError("Serialization changed topology")
            _,post=guards(reread,self.owner,self.incident,self.normal,self.vertices,self.book,scene)
            reports["reread"]=post
            accepted=post["passes_guards"]
            del reread,scene
        io.npz_atomic(folder/"proposal.npz",chart_factor=shape,coverage_factor=opacity)
        if not accepted:
            if (folder/"shared-mesh.ply").is_file():
                os.replace(folder/"shared-mesh.ply",folder/"rejected-mesh.ply")
            shutil.copyfile(self.parent,folder/"shared-mesh.ply")
            shape.fill(0.)
            opacity.fill(0.)
            self.set_state(shape,opacity)
        result=self.persist(folder,name,accepted,shape,opacity,history)
        print("local",self.run.scan,name,result,flush=True)
        return result


    @torch.no_grad()
    def persist(self,folder,name,accepted,shape,opacity,history):
        g=self.g
        run=self.run
        run.out=folder
        result=run.guard()
        if not result["passes_guards"] or (not accepted and any(x["changed_pixels"] for x in result["by_camera"].values())):
            raise RuntimeError("Retained endpoint fails the source replay")
        for item in ("cfg_args","fixed-input-events.npz","initial-events.json"):
            shutil.copyfile(self.base_out/item,folder/item)
        proto=dict(self.current,arm="local_"+name,trial_source=str(self.folder),retrained=False,
                   intervention="Local input-only rollback of a frozen 499-update proposal")
        io.put(folder/"protocol.json",proto)
        core.native.PrefixRun.finish(run)
        events=io.read(folder/"events-result.json")
        events.update(arm=proto["arm"],inherited_optimizer_steps=499,n_optimizer_steps=0)
        io.put(folder/"events-result.json",events)
        details=history[-1]
        mesh=details["M"]
        io.put(folder/"history.json",history)
        io.put(folder/"localization-final.json",dict(mode=name,accepted_source_trial=bool(accepted),
               inherited_updates=499,new_optimizer_updates=0,returned_parent=not accepted,
               actual=result,post_exported=details.get("reread"),would_commit=False,
               note="Source-only projection of a frozen optimizer trajectory. Standard exporter and independent scoring separate."))
        # No mutation of the next arm's optimizer. Only transfer opacity moments
        # on retained rows to an emitted checkpoint. All control state is kept
        # in the sidecar, with withdrawn moments explicitly zeroed.
        native=copy.deepcopy(g.capture())
        trialopt=self.full[0][10]
        if accepted and np.any(opacity>0):
            moved=self.rows[self.op_factor[:,0]>0]
            for current,old in zip(native[10]["param_groups"],trialopt["param_groups"]):
                if current["name"]!="opacity":
                    continue
                slot=native[10]["state"][current["params"][0]]
                saved=trialopt["state"][old["params"][0]]
                for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
                    if key in slot:
                        slot[key][moved]=saved[key][moved]
                slot["step"]=copy.deepcopy(saved["step"])
        extra=copy.deepcopy(self.extras)
        extra["control"]=self.q.clone()
        withdrawn=torch.as_tensor(shape==0.,device=self.q.device)
        for state in extra["optimizer"]["state"].values():
            for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
                if key in state:
                    state[key][withdrawn]=0.
        if not accepted and not core.compare_state(self.old_state,core.captured(g))["exact"]:
            raise RuntimeError("Rejected proposal differs from restored parent bytes")
        iter_id=7500 if accepted else 7000
        torch.save((native,iter_id),folder/"replay-checkpoint.pth")
        torch.save(dict(chart=extra,mip_filter=g.mip_filter if g.use_mip_filter else None,
                        rng=core.seed_state(),source_influence=str(self.folder/"source-influence.npz"),
                        note="Shared scalar clocks follow the admitted tensor. "
                             "The 7500 export label is retained for the evaluator. Checkpoint carries actual iteration."),
                   folder/"surface-state.pth")
        cloud=folder/"point_cloud/iteration_7500/point_cloud.ply"
        g.save_ply(str(cloud))
        io.put(folder/"complete.json",dict(actual_iteration=iter_id,actual_optimizer_steps=0,
             inherited_optimizer_steps=499,fixed_events_sha256=io.sha(folder/"fixed-input-events.npz"),
             results_sha256=io.sha(folder/"events-result.json"),
             localization_final_sha256=io.sha(folder/"localization-final.json"),
             final_checkpoint_sha256=io.sha(folder/"replay-checkpoint.pth"),
             surface_state_sha256=io.sha(folder/"surface-state.pth"),
             point_cloud_sha256=io.sha(cloud),shared_mesh_sha256=io.sha(folder/"shared-mesh.ply")))
        run.out=self.base_out
        return dict(scan=self.run.scan,arm=name,accepted=bool(accepted),passes=len(history),
               first_G_broken=history[0]["G"]["broken"],first_M_bad=history[0]["M"]["bad_pins"],
               first_flips=history[0]["M"]["flips"],last_G_broken=details["G"]["broken"],
               last_M_bad=mesh["bad_pins"],last_flips=mesh["flips"],kept_charts=int((shape[np.unique(self.idx)]>0).sum()),
               moved_G=result["moved_rows"],kept_coverage=int((opacity>0.).sum()),rescued=result["rescued"],
               residual_drop=result["violation_drop"],final_broken=result["broken"],
               faces=mesh["changed_faces"] if accepted else 0,area_mm2=mesh["area_mm2"] if accepted else 0.,
               max_motion_mm=1000.*result["max_displacement_m"])


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--trial",type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=tuple(MODES),default=list(MODES))
    args,rest=p.parse_known_args()
    folder=args.trial.resolve(strict=True)
    if core.a3.ROOT not in folder.parents or len(set(args.arms))!=len(args.arms):
        p.error("Use a sealed A5 input in VRLab and unique arm labels")
    if "--mode" not in rest:
        rest+=["--mode","a5"]

    @torch.no_grad()
    def prepare(run,opt,iteration,probe):
        if iteration!=7001 or run.mode!="a5" or run.frontend!="i1":
            raise ValueError("Only I1 A5 replay is defined")
        frozen=Frozen(run,folder)
        rows=[]
        for label in args.arms:
            rows.append(frozen.one(label))
            io.put(run.out/"summary.json",rows)
        with (run.out/"summary.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        io.put(run.out/"replay-complete.json",dict(summary_sha256=io.sha(run.out/"summary.csv"),
               lineage_sha256=io.sha(run.out/"lineage.json"),
               receipts={label:io.sha(run.out/label/"complete.json") for label in args.arms}))
        raise Done()
    with patch.object(core.Surface,"arm_transaction",prepare),patch.object(sys,"argv",[sys.argv[0],*rest]):
        try:
            core.main()
        except Done:
            return
    raise RuntimeError("No replay endpoint was captured")


if __name__=="__main__":
    main()

