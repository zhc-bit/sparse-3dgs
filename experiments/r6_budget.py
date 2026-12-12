"""Independent R6 fixed-count and capped CUDA-stream-time controls.

Use --allocation fixed or --allocation paired for a matched subset of
conflict splits. --seconds caps the training stream including synchronization,
checkpointing and any host delays after the input-only admission stage.
A guard rejection has zero updates and is never padded with idle work.
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from . import r6_surface as base
from . import r6_split as split


class StopBudget(Exception):
    """Leave the stock trainer before its fixed 7500-step completion checks."""


@torch.no_grad()
def donors(run,ids,scene,proposed):
    """Reserve a distinct, weak, unprotected row on the same native mesh face.
    Both child centres remain within the same 2 mm trust region around the
    two replaced rows. No inactive row or unrelated layer can be reassigned.
    """
    if not proposed:
        return [],[]
    import open3d as o3d
    from scipy.spatial import cKDTree
    from utils.general_utils import build_rotation
    g=run.gaussians
    xyz=g._xyz[ids].cpu().numpy()
    scales=g.get_scaling[ids].cpu().numpy()
    rot=build_rotation(g._rotation[ids]).transpose(1,2).cpu().numpy()
    strength=(g.get_opacity[ids].flatten()*g.get_scaling[ids].prod(1)).cpu().numpy()
    layer=scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(xyz,np.float32)),nthreads=2)
    face=layer["primitive_ids"].numpy()
    norm=layer["primitive_normals"].numpy()
    parent_ok=(np.abs((norm*rot[:,2]).sum(1))>=.8)&(np.linalg.norm(layer["points"].numpy()-xyz,axis=1)<=.002)
    free=(run.records["protect_grad"]<=1.e-8)&parent_ok
    tree=cKDTree(xyz)
    used={x[0] for x in proposed}
    chosen,donor=[],[]
    for event in proposed:
        i,axis,sign,_=event
        target=xyz[i]-sign*rot[i,axis]*scales[i,axis]*split.SPLIT_POLICY["split_offset_sigma"]
        allowed=[j for j in tree.query_ball_point(target,r=.002) if j not in used and free[j]
                 and face[i]==face[j] and strength[j]<=strength[i] and abs(rot[i,2]@rot[j,2])>=.8]
        if not allowed:
            continue
        j=min(allowed,key=lambda j:(strength[j],j))
        used.add(j)
        chosen.append(event)
        donor.append(j)
    return chosen,donor


@torch.no_grad()
def reassign(run,g,rows,axis,sign,donor_rows,original):
    # Build the same numerical two-child proposal in a temporary copy. The
    # live fixed-count model never changes its number of rows or identities.
    shadow=copy.copy(g)
    base.restore(shadow,run.parent,run.opt)
    info=original(shadow,rows,axis,sign)
    n=len(g._xyz)
    paired=torch.cat((rows,donor_rows))
    source=torch.cat((rows,torch.arange(n,n+len(rows),device=rows.device)))
    for live,other in zip(g.optimizer.param_groups,shadow.optimizer.param_groups):
        if live["name"]!=other["name"]:
            raise RuntimeError("Unexpected Adam group layout")
        a,b=live["params"][0],other["params"][0]
        a[paired]=b[source]
        for field in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
            if field in g.optimizer.state.get(a,{}):
                g.optimizer.state[a][field][paired]=shadow.optimizer.state[b][field][source]
    for field in ["max_radii2D","xyz_gradient_accum","denom"]+(["mip_filter"] if g.use_mip_filter else []):
        getattr(g,field)[paired]=getattr(shadow,field)[source]
    info.update(added=0,reassigned=len(donor_rows),live_rows=len(g._xyz),
                proposed_children_in_temporary_copy=len(rows))
    return info


def match_split(run,ids,scene,original,allocation):
    original_proposal=split.proposals
    original_birth=split.replace_and_append
    selected,ordinary,stats=original_proposal(run,ids,scene)
    matched,reserve=donors(run,ids,scene,selected)
    donor=ids[torch.as_tensor(reserve,dtype=torch.long,device=ids.device)]
    stats.update(all_conflict_count=len(selected),same_face_donor_count=len(reserve),allocation=allocation)
    def propose(*args):
        return matched,ordinary,stats
    def birth(g,rows,axes,sign):
        if allocation=="fixed":
            return reassign(run,g,rows,axes,sign,donor,original_birth)
        return original_birth(g,rows,axes,sign)
    with patch.object(split,"proposals",propose),patch.object(split,"replace_and_append",birth):
        result=original(run,ids,scene)
    run.records["reserved_neighbours"]=donor.cpu().numpy()
    if allocation=="fixed":
        run.records["locked_children"]=donor.cpu().numpy()
        if len(run.gaussians._xyz)!=len(run.parent[0][1]):
            raise RuntimeError("Fixed-count trial changed cardinality")
    if len(result):
        mask=np.ones(len(ids),bool)
        mask[np.asarray(reserve,dtype=np.int64)]=False
        run.records["unfiltered_repair_grad"]=run.records["repair_grad"]
        run.records["unfiltered_protect_grad"]=run.records["protect_grad"]
        run.records["repair_grad"]=run.records["repair_grad"][mask]
        run.records["protect_grad"]=run.records["protect_grad"][mask]
        run.records["prebound_rows"]=ids.cpu().numpy()[mask]
        result=result[torch.as_tensor(mask,device=ids.device)]
    return result


def checkpoint(run,reason):
    # An intentionally truncated comparison is recorded under its actual
    # step count. It cannot be mistaken for a 499-step replay.
    run.schedule_ref=run.schedule_ref[:len(run.schedule)]
    with torch.no_grad():
        run.finish()
        final=base.io.read(run.out/"localization-final.json")
        resumed=7000 if final["returned_parent"] else 7000+run.updates
        g=run.gaussians
        g.save_ply(str(run.out/"budget-final.ply"))
        torch.save((g.capture(),resumed),run.out/"budget-final.pth")
    result=base.io.read(run.out/"events-result.json")
    result.update(n_optimizer_steps=run.updates,arm=run.mode,frontend=run.frontend,reason=reason,
                  paired_full_schedule=False,actual_resume_step=resumed)
    base.io.put(run.out/"events-result.json",result)
    receipt=dict(results_sha256=base.io.sha(run.out/"events-result.json"),
                 fixed_events_sha256=base.io.sha(run.out/"fixed-input-events.npz"),
                 localization_final_sha256=base.io.sha(run.out/"localization-final.json"),
                 point_cloud_sha256=base.io.sha(run.out/"budget-final.ply"),
                 final_checkpoint_sha256=base.io.sha(run.out/"budget-final.pth"),
                 paired_full_schedule=False,reason=reason,actual_optimizer_steps=run.updates)
    if run.shared:
        receipt.update(shared_mesh_sha256=base.io.sha(run.out/"shared-mesh.ply"))
    base.io.put(run.out/"complete.json",receipt)
    raise StopBudget()


def main():
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument("--seconds",type=float,default=None)
    p.add_argument("--allocation",choices=("native","fixed","paired"),default="native")
    args,rest=p.parse_known_args()
    if args.seconds is not None and not 0.<args.seconds<=7200:
        p.error("Choose a positive stream cap below 2 hours")
    p2=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p2.add_argument("--mode",required=True)
    mode=p2.parse_known_args(rest)[0].mode
    if mode=="vanilla" or (args.allocation!="native" and mode!="conflict"):
        p.error("Use --mode conflict for the paired fixed-count comparison")
    original=base.Surface.arm_transaction
    step=base.Surface.projected_step
    splitter=split.split_rows
    book=dict(allocation=args.allocation,training_time_cap_s=args.seconds,mode=mode,
              executor_sha256=base.io.sha(Path(__file__)),time_sample_s=[],
              clock="CUDA events on current stream, includes host delays and staged checkpoints, excludes admission and export.")
    holder={}
    def intercept(run,ids,scene):
        if args.allocation=="native":
            return splitter(run,ids,scene)
        return match_split(run,ids,scene,splitter,args.allocation)
    def prepare(run,*values):
        t0=time.perf_counter()
        holder["run"]=run
        original(run,*values)
        torch.cuda.synchronize()
        book.update(admission_wall_s=time.perf_counter()-t0,scan=run.scan,admitted_rows=len(run.ids))
        base.io.put(run.out/"budget.json",book)
        if not len(run.ids):
            book.update(reason="no_admitted_shape_rows",training_stream_s=0.)
            checkpoint(run,book["reason"])
        holder["start"]=torch.cuda.Event(enable_timing=True)
        holder["end"]=torch.cuda.Event(enable_timing=True)
        holder["start"].record()
    def timed(run,g):
        start,end=holder["start"],holder["end"]
        end.record()
        end.synchronize()
        elapsed=float(start.elapsed_time(end))/1000
        if args.seconds is not None and elapsed>=args.seconds:
            book.update(reason="cap_before_next_optimizer_step",training_stream_s=elapsed,
                        overshoot_s=elapsed-args.seconds)
            checkpoint(run,book["reason"])
        step(run,g)
        end.record()
        end.synchronize()
        elapsed=float(start.elapsed_time(end))/1000
        book["time_sample_s"].append(elapsed)
        book.update(training_stream_s=elapsed)
        if run.updates%100==0:
            base.io.put(run.out/"budget.json",book)
    with patch.object(split,"split_rows",intercept),patch.object(base.Surface,"arm_transaction",prepare),\
         patch.object(base.Surface,"projected_step",timed),patch.object(sys,"argv",[sys.argv[0],*rest]):
        try:
            base.main()
            book.update(reason="full_schedule")
        except StopBudget:
            pass
    run=holder["run"]
    book.update(updates=run.updates,render_iterations=len(run.schedule),
                receipt_sha256=base.io.sha(run.out/"complete.json"))
    base.io.put(run.out/"budget.json",book)
    print("R6 budget",book["reason"],"steps",run.updates,"seconds",book["training_stream_s"],flush=True)


if __name__=="__main__":
    main()
