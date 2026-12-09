"""Select one equal-budget final mesh using only calibrated real-input match anchors."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from e1.io import read_json, sha, write_json
from e1.initialize import _anchors
from . import dtu, stability

VIEWS=(22,25,28)
GROUPS=("shared_native","full_spatial","full_selected","depth_spatial","depth_selected")
SIX=(55,63,65,69,83,97)
SCANS=(24,*SIX)


def decide(targets,masks,hits):
    targets=np.asarray(targets,dtype=float)
    masks=np.asarray(masks)
    if (targets.ndim!=3 or targets.shape[0]!=3 or masks.shape!=targets.shape or masks.dtype!=bool
        or set(hits)!=set(GROUPS) or not np.all(np.isfinite(targets[masks]) & (targets[masks]>0))):
        raise ValueError("Invalid paired anchor inputs")
    depths=np.stack([hits[g] for g in GROUPS])
    if depths.shape[1:]!=targets.shape:
        raise ValueError("Different first-hit grids")
    present=np.isfinite(depths)&(depths>0)
    joint=np.all(present,axis=0)
    objective={g:[] for g in GROUPS};views={}
    for i,ref in enumerate(VIEWS):
        a=masks[i]
        use=joint[i]&a
        row=dict(total_anchors=int(a.sum()),common_anchors=int(use.sum()),
                 total_nonanchors=int((~a).sum()),joint_nonanchor_hits=int((~a&joint[i]).sum()),per_group={})
        for j,g in enumerate(GROUPS):
            delta=1000*(depths[j,i][use].astype(float)-targets[i][use])
            med=float(np.median(abs(delta))) if delta.size else None
            row["per_group"][g]=dict(median_abs_mm=med,anchor_hits=int((present[j,i]&a).sum()),
                  missing_anchor_hits=int((~present[j,i]&a).sum()),nonanchor_hits=int((present[j,i]&~a).sum()),
                  missing_nonanchor_hits=int((~present[j,i]&~a).sum()),
                  common_first_hit_front_gt5mm=int((delta < -5).sum()),common_first_hit_behind_gt5mm=int((delta >5).sum()))
            objective[g].append(med)
        views[str(ref)]=row
    fallback=any(v["common_anchors"]==0 for v in views.values())
    objective={g:None if fallback else float(np.mean(v)) for g,v in objective.items()}
    chosen=GROUPS[0] if fallback else min(GROUPS,key=objective.__getitem__)
    return dict(chosen=chosen,fallback=fallback,objective_mm=objective,views=views,
                reason="missing common anchor support in at least one view" if fallback else "minimum equal-view mean median")


def cast_mesh(path,rays,threads):
    import open3d as o3d
    mesh=o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles() or not np.isfinite(np.asarray(mesh.vertices)).all():
        raise ValueError(f"Expected a nonempty finite triangle mesh: {path}")
    engine=o3d.t.geometry.RaycastingScene(nthreads=threads)
    engine.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    tensor=o3d.core.Tensor(np.ascontiguousarray(rays,dtype=np.float32))
    depth=engine.cast_rays(tensor,nthreads=threads)["t_hit"].numpy()
    return np.where(np.isfinite(depth)&(depth>0),depth,np.nan)


def protocol():
    return dict(scan24="development check",retrospective=list(SIX),groups=list(GROUPS),views=list(VIEWS),
                stage="final; original uncapped native excluded",rule="All five meshes hit the same anchor rays."
                " Per view median absolute first-hit minus triangulated optical-Z; equal mean of all three medians."
                " Exact ties use listed group order; no common anchor in any one camera selects shared_native.",
                rays="original subpixel coordinates for triangulated measurements; other pixels at integer centres",
                scope="selection on real in-sample correspondences, not independent geometric truth; entire mesh only",
                code=sha(__file__))


def require(path,digest):
    if sha(path)!=digest:
        raise ValueError("Artifact hash mismatch: "+str(path))


def locate(roots,rel):
    for root in roots:
        path=root/rel
        if path.is_file(): return path
    raise FileNotFoundError(str(rel))


def anchors(roots,scan,ref,poses,K):
    order=[ref]+sorted(set(VIEWS)-{ref})
    rel=Path(f"runs/matcha-views/scan{scan}/ref{ref}/camera{ref}.npz")
    export=locate(roots,rel)
    note=read_json(export.with_suffix(".json"))
    require(export,note["sha256"])
    if note["reference"]!=ref or note["order"]!=order:
        raise ValueError("Wrong reference export")
    with np.load(export,allow_pickle=False) as f:
        if list(f["view_ids"])!=order or not np.allclose(f["K"],K[ref],rtol=0,atol=1e-4):
            raise ValueError("Chart reference camera or crop mismatch")
        mask=f["anchor"];spatial=f["spatial"]
        if (mask.shape!=(256,256) or mask.dtype!=bool or spatial.shape!=mask.shape or
            any(not np.array_equal(spatial[mask],f[k][mask]) for k in ("selected","joint"))):
            raise ValueError("Stored metric anchor was moved by a candidate")
    scope=Path() if ref==25 and scan in SIX else Path(f"runs/matcha-views/independent-reference-{ref}")
    feat=locate(roots,scope/f"runs/dtu_e1/scan{scan}/features.npz")
    meta=read_json(feat.with_suffix(".json"))
    require(feat,meta["sha256"])
    if (meta["stage"]!="complete" or int(meta["scan"])!=scan or meta["ids"]!=order
            or meta["camera_unit_m"]!=.001 or meta.get("crop") is not None or tuple(meta["inputs"])!=dtu.HASHES[scan]):
        raise ValueError("Unverified real three-image match source")
    with np.load(feat,allow_pickle=False) as f:
        kk,ee,m=f["K"],f["w2c"],f["matches"]
    if (not np.allclose(kk,np.stack([K[v] for v in order]),rtol=0,atol=1e-4)
        or not np.allclose(ee,np.stack([poses[v]@np.linalg.inv(poses[ref]) for v in order]),rtol=0,atol=1e-7)):
        raise ValueError("Original correspondences and render rays use different cameras")
    fit=_anchors(kk,ee,m,np.ones(mask.shape,np.int32))
    subpixel=fit["anchor_uv"];z=fit["anchor_xyz"][:,2]
    x,y=np.rint(subpixel).astype(int).T
    observed=np.zeros_like(mask);observed[y,x]=True
    if not np.array_equal(observed,mask) or not np.allclose(spatial[y,x],z,rtol=1e-7,atol=1e-9):
        raise ValueError("Frozen spatial anchor disagrees with original measured triangulation")
    targets=np.full(mask.shape,np.nan)
    targets[y,x]=z
    yy,xx=np.indices(mask.shape)
    uv=np.stack((xx,yy,np.ones_like(xx)),axis=-1).astype(float)
    uv[y,x,:2]=subpixel
    pose=poses[ref]
    dirs=uv@np.linalg.inv(K[ref]).T@pose[:3,:3]
    origin=-pose[:3,:3].T@pose[:3,3]
    rays=np.concatenate([np.broadcast_to(origin,dirs.shape),dirs],axis=-1).astype(np.float32)
    proof=dict(feature_sha=meta["sha256"],feature_receipt=sha(feat.with_suffix(".json")),export_sha=note["sha256"],
               export_receipt=sha(export.with_suffix(".json")),camera=ref,input_order=order,raw_rows=len(m),
               triangulated_anchors=len(z),ambiguous=len(fit["ambiguous_uv"]),origins="calibrated 2D MASt3R matches",
               max_spatial_minus_original_z_mm=float(1000*np.max(abs(spatial[y,x]-z))) if len(z) else None)
    return targets,mask,rays,proof


def cameras(roots,site,scan):
    from e1.prepare import _calibration,_roi
    raw=locate(roots,f"data/scan{scan}/cameras.npz")
    require(raw,dtu.HASHES[scan][0])
    note=site/"input/input.json"
    meta=read_json(note)
    keys=["cameras.npz"]+[f"image/{v:06d}.png" for v in VIEWS]
    if (meta["coordinate_unit"]!="metres" or meta["camera_convention"]!="opencv"
        or tuple(meta["inputs"][k] for k in keys)!=dtu.HASHES[scan] or len(meta["views"])!=3):
        raise ValueError("Unexpected official input camera or units")
    rows={row["view"]:row for row in meta["views"]}
    poses={};intrinsic={}
    with np.load(raw,allow_pickle=False) as src:
        for ref in VIEWS:
            ci=dict(camera_id=ref,size=[1600,1200])
            roi,A=_roi(ci,(1200,1600))
            k,e,_,_=_calibration(ci,src)
            e[:3,3]*=.001
            if (rows[ref]["crop"]!=roi or not np.allclose(rows[ref]["K_depth"],A@k,rtol=0,atol=1e-4)
                or not np.allclose(rows[ref]["world_to_camera_m"],e,rtol=0,atol=1e-7)):
                raise ValueError("MAtCha inputs differ from original DTU calibration")
            poses[ref]=e;intrinsic[ref]=A@k
    return poses,intrinsic,dict(camera_archive=sha(raw),input_receipt=sha(note))


def mesh_identity(site,group,count,poses):
    from .matcha_stage import OFFICIAL_SHA
    base=site/"final_meshes"/group
    ply=base/"tetra_mesh_binary_search_7.ply"
    mesh_note=base/"round2-mesh.json";train_note=site/"models"/group/"round2-refine.json"
    scene=site/"native" if group=="shared_native" else site/"charts"/group
    camera=scene/"cameras.json"
    mesh=read_json(mesh_note);train=read_json(train_note)
    f,t=mesh["fingerprint"],train["fingerprint"]
    for record,stage in ((f,"mesh"),(t,"refine")):
        if record["stage"]!=stage or record["official"]!=OFFICIAL_SHA or record["cameras"]!=sha(camera):
            raise ValueError("Different official stage or final camera set")
    if (t["initial_count"]!=count or Path(f["model"]).name!=group or
        f["cloud"]!=train["artifacts"]["point_cloud/iteration_7000/point_cloud.ply"]):
        raise ValueError("Different starting budget or trained model")
    view=read_json(camera)
    ids=[int(Path(name).stem) for name in view["filepaths"]]
    if len(ids)!=3 or set(ids)!=set(VIEWS) or any(not np.allclose(np.linalg.inv(c),poses[i],rtol=1e-5,atol=2e-5)
                                                  for i,c in zip(ids,view["cams2world"])):
        raise ValueError("Final chart coordinate frame differs from raw DTU world metres")
    mesh_sha=mesh["artifacts"][ply.name]
    require(ply,mesh_sha)
    return ply,dict(mesh_sha256=mesh_sha,mesh_receipt=sha(mesh_note),trainer_receipt=sha(train_note),
                    training_cloud_sha256=f["cloud"],initial_gaussians=count)


def seal(out,proto):
    path=out/"protocol.json"
    with stability.writer(out):
        if path.exists() and read_json(path)!=proto:
            raise ValueError("Changed protocol; choose a new output directory")
        if not path.exists(): write_json(path,proto)
    return sha(path)


def select(run,roots,out,scan,threads,protocol_sha):
    import open3d as o3d
    start=perf_counter()
    site=run/"e2"/f"scan{scan}"
    budget=run/"runs/round2_matcha_camera_v2/gaussian_budget.json"
    count=read_json(budget)["count"]
    if type(count)!=int or count<=0: raise ValueError("Invalid common Gaussian budget")
    folder=out/f"scan{scan}"
    with stability.writer(folder):
        done=folder/"selected.json"
        if done.exists():
            prior=read_json(done)
            if prior["protocol"]!=protocol_sha or prior["scan"]!=scan or prior["sources"]["budget"]!=sha(budget):
                raise ValueError("Existing choice protocol mismatch")
            marker=folder/"seal.json"
            identity=dict(selection_sha256=sha(done),protocol=protocol_sha)
            if marker.exists() and read_json(marker)!=identity:
                raise ValueError("Existing selection differs from its seal")
            for g in GROUPS:
                require(site/"final_meshes"/g/"tetra_mesh_binary_search_7.ply",prior["meshes"][g]["mesh_sha256"])
            if not marker.exists():
                write_json(marker,identity)
            print(scan,"already frozen",prior["selection"]["chosen"],flush=True)
            return
        poses,K,sources=cameras(roots,site,scan)
        sources["budget"]=sha(budget)
        data=[];proofs={};missing={}
        for v in VIEWS:
            try:
                target,mask,rays,proof=anchors(roots,scan,v,poses,K)
            except FileNotFoundError as exc:
                missing[str(v)]=str(exc)
                continue
            data.append((target,mask,rays))
            proofs[str(v)]=proof
        meshes={};paths={}
        for g in GROUPS:
            paths[g],meshes[g]=mesh_identity(site,g,count,poses)
        if missing:
            # Missing measured-source files cannot be replaced by pseudo-depth. This explicit
            # fallback is distinct from a corrupt or mismatched receipt (which raises).
            result=dict(chosen=GROUPS[0],fallback=True,reason="missing original anchor sources",sources_missing=missing,
                        objective_mm={g:None for g in GROUPS},views={})
        else:
            target,mask,rays=[np.stack(x) for x in zip(*data)]
            hits={g:cast_mesh(paths[g],rays,threads) for g in GROUPS}
            result=decide(target,mask,hits)
        write_json(done,dict(scan=scan,protocol=protocol_sha,sources=sources,anchor_proof=proofs,meshes=meshes,
                          selection=result,seconds=perf_counter()-start,open3d=o3d.__version__,raycast_threads=threads))
        write_json(folder/"seal.json",dict(selection_sha256=sha(done),protocol=protocol_sha))
        print(scan,result["chosen"],result["objective_mm"],"fallback",result["fallback"],flush=True)


def evaluate(run,out,scans,protocol_sha):
    from .round2_results import metric_record
    freezes={}
    for scan in scans:
        folder=out/f"scan{scan}"
        choice=folder/"selected.json"; note=read_json(folder/"seal.json")
        require(choice,note["selection_sha256"])
        info=read_json(choice)
        if info["protocol"]!=protocol_sha or note["protocol"]!=protocol_sha or info["scan"]!=scan:
            raise ValueError("Invalid sealed selection")
        freezes[scan]=(note["selection_sha256"],info)
    rows={}
    for scan in scans:
        receipt,info=freezes[scan]
        values={};files={};protocols=set()
        for g in GROUPS:
            path=run/f"e2/scan{scan}/metrics/final/{g}/metrics.json"
            r=metric_record(read_json(path),scan)
            if r["mesh_sha256"]!=info["meshes"][g]["mesh_sha256"]:
                raise ValueError("DTU score evaluated a different final mesh")
            values[g]={k:r[k] for k in ("chamfer_mm","accuracy_mm","completeness_mm")}
            files[g]=sha(path);protocols.add(r["evaluation_sha256"])
        if len(protocols)!=1: raise ValueError("Unequal official DTU scoring conditions")
        g=info["selection"]["chosen"]
        rows[str(scan)]=dict(choice=g,selection_sha=receipt,fallback=info["selection"]["fallback"],
                             metrics_sha=files,official_final_mm=values,selected_mm=values[g],
                             delta_vs_fixed_groups_mm={k:values[g]["chamfer_mm"]-v["chamfer_mm"] for k,v in values.items()})
    cohorts={}
    for name,group in (("development24",[24]),("seen_six",list(SIX))):
        if all(str(s) in rows for s in group):
            subset=[rows[str(s)] for s in group]
            cohorts[name]=dict(scans=group,mean_selected_CD_mm=float(np.mean([r["selected_mm"]["chamfer_mm"] for r in subset])),
                mean_delta_vs_fixed_groups_mm={g:float(np.mean([r["delta_vs_fixed_groups_mm"][g] for r in subset])) for g in GROUPS})
    file=out/("scores-"+"-".join(map(str,sorted(scans)))+".json")
    write_json(file,dict(protocol=protocol_sha,sign="chosen minus comparator CD; negative is better",rows=rows,cohorts=cohorts))
    print(file,cohorts,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["select","score"])
    p.add_argument("--run",type=Path,required=True,help="Outer run containing e2-surface-v2, or that v2 directory itself")
    p.add_argument("--source-root",type=Path,action="append",default=[],help="Additional original feature/data root")
    p.add_argument("--out",type=Path)
    p.add_argument("--scan",type=int,nargs="+",choices=SCANS,default=list(SIX))
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args(argv)
    if a.threads<1 or len(set(a.scan))!=len(a.scan): p.error("Positive threads and distinct scans required")
    base=a.run.resolve(strict=True)
    run=base/"e2-surface-v2" if (base/"e2-surface-v2").is_dir() else base
    roots=[run,*(a.source_root),run.parent/"e2"]
    out=a.out or run.parent/"metrics/anchor-mesh-selection-v1"
    if a.stage=="select":
        h=seal(out,protocol())
        for scan in a.scan:
            select(run,roots,out,scan,a.threads,h)
    else:
        if read_json(out/"protocol.json")!=protocol(): raise ValueError("Selection source code changed")
        evaluate(run,out,a.scan,sha(out/"protocol.json"))


if __name__=="__main__":
    main()
