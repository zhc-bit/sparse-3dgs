"""R6 source-only counterfactual splitting before native shape optimization.

An area control has the same number of new Gaussian rows. The conflict rule
requires two nonempty, separable sets of input footprints on the actual disk.
No row is split unless an input-side same-layer witness is available.
"""
from __future__ import annotations

import numpy as np
import torch

from . import real_anchor_surface as io
from .r4_c5_proxy import key


SPLIT_POLICY=dict(axis_margin=.05,max_birth=.05,max_delta_m=.002,split_offset_sigma=.45,
                  samples=19,opacity_tol=2e-6,min_alignment=.80,max_layer_gap_m=.002,
                  edge_jump_m=.020,max_pinned_motion_m=.0002)


def rays(run):
    """Use native raster pixels, including all expanded, fixed A3 observations."""
    entries=[]
    for c in run.cameras:
        cid=key(c)
        ext=c.world_view_transform.detach().cpu().numpy().T.astype(float)
        r=ext[:3,:3]
        centre=np.linalg.solve(r,-ext[:3,3])
        for group in ("active_near","protected"):
            label=f"{cid}/{group}"
            f,b,floor=run.old_mass[label]
            held=(f<=.05+2e-6)&(b-f>=floor-2e-6)
            spec=run.layouts[label]
            p=spec["xy"]
            d=np.c_[(p[:,0]-(c.image_width-1)*.5)/float(c.focal_x),
                    (p[:,1]-(c.image_height-1)*.5)/float(c.focal_y),np.ones(len(p))]
            entries.append(np.column_stack([np.tile(centre,(len(p),1)),np.linalg.solve(r,d.T).T,
                        held,spec["lower"],spec["upper"],np.full(len(p),cid),p]))
    return np.concatenate(entries)


def classify(uv,repair,protect):
    if not repair.any() or not protect.any():
        return None
    # Require a cut through the centre in one of the two native axes.
    a,b=uv[repair],uv[protect]
    margins=np.array([np.minimum(a.min(0),-b.max(0)),np.minimum(-a.max(0),b.min(0))])
    sign,axis=np.unravel_index(margins.argmax(),margins.shape)
    if margins[sign,axis]<=SPLIT_POLICY["axis_margin"]:
        return None
    return int(axis),float(1.-2*sign),float(margins[sign,axis])


def proposals(run,ids,scene):
    import open3d as o3d
    from utils.general_utils import build_rotation
    if not len(ids):
        return [],[],{}
    g=run.gaussians
    xyz=g._xyz[ids].cpu().numpy().astype(float)
    scales=g.get_scaling[ids].cpu().numpy()
    axes=build_rotation(g._rotation[ids]).transpose(1,2).cpu().numpy()
    samples=scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(xyz,np.float32)),nthreads=2)
    delta=np.linalg.norm(samples["points"].numpy()-xyz,axis=1)
    normals=samples["primitive_normals"].numpy()
    align=np.abs((normals*axes[:,2]).sum(1))
    supported=(delta<=SPLIT_POLICY["max_layer_gap_m"])&(align>=SPLIT_POLICY["min_alignment"])
    supported&=scales.max(1)*SPLIT_POLICY["split_offset_sigma"]<=SPLIT_POLICY["max_delta_m"]
    pool=np.flatnonzero(supported)
    repair_score=run.records["repair_grad"]
    locked=run.records["protect_grad"]>1.e-8
    idarray=ids.cpu().numpy()
    area=scales.prod(1)
    candidates=[]
    ordinary=[]
    rr=rays(run)
    apparent=0
    for i in pool:
        axis=int(np.argmax(scales[i]))
        ordinary.append((int(i),axis,1.,float(area[i])))
        if not locked[i]:
            continue
        # Intersect measured rays with the parent disk, then classify by
        # interval side. The aggregated renderer gradient is a prerequisite.
        n=axes[i,2]
        dz=rr[:,3:6]@n
        z=((xyz[i]-rr[:,:3])@n)/np.where(np.abs(dz)<1.e-6,1.,dz)
        loc=rr[:,:3]+rr[:,3:6]*z[:,None]-xyz[i]
        uv=(loc@axes[i,:2].T)/scales[i]
        inside=(np.abs(dz)>1e-6)&(z>.2)&((uv**2).sum(1)<=9)
        repair=inside&(rr[:,6]==0)&(z<rr[:,7])
        protect=inside&(rr[:,6]==1)&(z<=rr[:,8])
        if repair.any() and protect.any():
            apparent+=1
        choice=classify(uv,repair,protect)
        if choice is not None:
            axis,sign,margin=choice
            candidates.append((int(i),axis,sign,float(margin*repair_score[i])))
    budget=min(int(np.floor(len(g._xyz)*SPLIT_POLICY["max_birth"])),len(candidates))
    order=lambda a: sorted(a,key=lambda row:(-row[3],int(idarray[row[0]])))[:budget]
    return order(candidates),order(ordinary),dict(same_layer_rows=len(pool),mixed_on_disk=apparent,
                separable=len(candidates),budget=budget)


def fit_transmission(alpha,scale_ratio,offset=.45):
    """Unweighted least-squares equivalent child opacity on the parent plane.
    A scalar per parent is optimized against alpha compositing at 19x19 points.
    """
    n=SPLIT_POLICY["samples"]
    line=torch.linspace(-3.,3.,n,device=alpha.device,dtype=alpha.dtype)
    u,v=line[:,None].expand(n,n).reshape(1,-1),line[None,:].expand(n,n).reshape(1,-1)
    target=alpha*torch.exp(-.5*(u*u+v*v))
    a=torch.exp(-.5*(((u-offset)/scale_ratio)**2+v*v))
    b=torch.exp(-.5*(((u+offset)/scale_ratio)**2+v*v))
    x=(alpha*.55).clamp(1e-5,.995)
    for _ in range(8):
        pred=x*(a+b)-x*x*a*b
        grad=(a+b)-2*x*a*b
        dx=((target-pred)*grad).sum(1,keepdim=True)/grad.square().sum(1,keepdim=True).clamp_min(1e-8)
        x=(x+dx).clamp(1e-5,.995)
    err=(x*(a+b)-x*x*a*b-target).abs()
    return x,float(err.max()),float(err.mean())


@torch.no_grad()
def replace_and_append(g,rows,axes,sign):
    """Split registered parent rows while preserving every untouched Adam row."""
    from utils.general_utils import build_rotation
    n=len(g._xyz)
    i=torch.arange(len(rows),device=rows.device)
    rot=build_rotation(g._rotation[rows]).transpose(1,2)
    scales=g.get_scaling[rows].clone()
    offset=SPLIT_POLICY["split_offset_sigma"]
    direction=sign[:,None]*rot[i,axes]
    shift=direction*(offset*scales[i,axes,None])
    sigma=(1.-offset**2)**.5
    scales[i,axes]*=sigma
    effective=g.get_opacity[rows]
    rawvar=(scales**2-(g.mip_filter[rows]**2 if g.use_mip_filter else 0.)).clamp_min(1.e-14)
    rawvar=torch.maximum(rawvar,.1*torch.exp(2*g._scaling[rows]))
    actual=(rawvar+(g.mip_filter[rows]**2 if g.use_mip_filter else 0.)).sqrt()
    ratio=actual[i,axes,None]/g.get_scaling[rows][i,axes,None]
    peak,max_err,mae=fit_transmission(effective,ratio,offset)
    gain=rawvar.prod(1,keepdim=True).sqrt()/actual.prod(1,keepdim=True)
    raw_op=torch.logit((peak/gain).clamp(1.e-5,.99999))
    parent=g._xyz[rows].clone()
    extension={group["name"]:group["params"][0][rows].detach().clone() for group in g.optimizer.param_groups}
    extension.update(xyz=parent-shift,scaling=.5*rawvar.log(),opacity=raw_op)
    mapping=g.cat_tensors_to_optimizer(extension)
    for name,field in (("xyz","_xyz"),("scaling","_scaling"),("rotation","_rotation"),
                       ("f_dc","_features_dc"),("f_rest","_features_rest"),("opacity","_opacity")):
        setattr(g,field,mapping[name])
    for field in ("xyz_gradient_accum","denom","max_radii2D"):
        val=getattr(g,field)
        setattr(g,field,torch.cat((val,torch.zeros_like(val[rows])),dim=0))
    if g.use_mip_filter:
        g.mip_filter=torch.cat((g.mip_filter,g.mip_filter[rows]),dim=0)
    g._xyz[rows]=parent+shift
    g._scaling[rows]=extension["scaling"]
    g._opacity[rows]=raw_op
    for p in (g._xyz,g._scaling,g._opacity):
        for key in ("exp_avg","exp_avg_sq"):
            g.optimizer.state[p][key][rows]=0
    return dict(added=len(rows),initial=n,max_delta_m=float(shift.norm(dim=1).max()),
                opacity_fit_max=max_err,opacity_fit_mae=mae,
                max_opacity_after_mip_clamp=float((g.get_opacity[rows]-peak).abs().max()))


def edges(run):
    """Source depth discontinuities and silhouette crossings, newly introduced
    protected sample drift. Keep parent if splitting alone worsens support."""
    g=run.gaussians
    result={}
    for c in run.cameras:
        cid=key(c)
        old=run.old_maps[cid]
        new=run.raw_render(c,g,run.pipe,run.bg)
        z=old["surf_depth"][0]
        edge=torch.zeros_like(z,dtype=torch.bool)
        for axis in (0,1):
            delta=(z.diff(dim=axis).abs()>SPLIT_POLICY["edge_jump_m"])
            if axis==0:
                edge[:-1]|=delta
                edge[1:]|=delta
            else:
                edge[:,:-1]|=delta
                edge[:,1:]|=delta
        supported=old["rend_alpha"][0]>=.5
        fresh=new["rend_alpha"][0]>=.5
        shift=(new["surf_depth"][0]-z).abs()
        pinned=torch.zeros_like(edge)
        for group in ("active_near","protected"):
            name=f"{cid}/{group}"
            low,upper,floor=run.old_mass[name]
            xy=run.layouts[name]["xy"][(low<=.050002)&(upper-low>=floor-2.e-6)]
            x,y=torch.as_tensor(xy.T,device=z.device,dtype=torch.long)
            pinned[y,x]=True
        moves=supported&fresh&(shift>SPLIT_POLICY["max_pinned_motion_m"])
        affected=(edge|pinned)&((supported!=fresh)|moves)
        result[str(cid)]=dict(edge_pixels=int(edge.sum()),pinned_pixels=int(pinned.sum()),
            moved_edge=int((edge&moves).sum()),moved_pins=int((pinned&moves).sum()),
            changed_coverage=int((supported!=fresh).sum()),affected=int(affected.sum()))
    return result


@torch.no_grad()
def split_rows(run,ids,scene):
    candidates,ordinary,stats=proposals(run,ids,scene)
    selected=ordinary if run.mode=="area" else candidates
    note=dict(mode=run.mode,policy=SPLIT_POLICY,proposal=stats,proposed_count=len(selected))
    run.split=note
    if selected:
        index=torch.as_tensor([a[0] for a in selected],device=ids.device,dtype=torch.long)
        axis=torch.as_tensor([a[1] for a in selected],device=ids.device,dtype=torch.long)
        sign=torch.as_tensor([a[2] for a in selected],device=ids.device,dtype=torch.float32)
        rows=ids[index]
        run.ids=ids
        run.xyz=run.gaussians._xyz[ids].clone()
        data=replace_and_append(run.gaussians,rows,axis,sign)
        check=run.guard()
        edge=edges(run)
        ok=check["passes_guards"] and not any(p["affected"] or p["changed_coverage"] for p in edge.values())
        run.records.update(split_parent_rows=rows.cpu().numpy(),
                           locked_children=np.arange(data["initial"],data["initial"]+len(rows)),
                           split_axis=axis.cpu().numpy(),split_sign=sign.cpu().numpy())
        note.update(split=data,source=check,edges=edge,passes_split_guards=ok)
        run.gaussians.save_ply(str(run.out/"split-only.ply"))
    else:
        ok=False
        note.update(passes_split_guards=False,reason="No separable input conflict qualifies")
    note["entered_shape_optimization"]=bool(ok and run.mode!="split")
    run.scopestats.update(split=note)
    io.put(run.out/"split-guards.json",note)
    print("R6 split trial",run.mode,"proposed",len(selected),"admitted",ok,flush=True)
    return ids if note["entered_shape_optimization"] else ids[:0]

