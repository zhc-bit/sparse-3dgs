"""Score completed individual MAtCha meshes while other scenes continue training."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
from tempfile import mkdtemp

import numpy as np

from e1.io import read_json, sha, write_json
from e1.prepare import _calibration
from . import dtu, matcha_batch, matcha_mesh
from .matcha_stage import OFFICIAL_SHA
from . import camera_geometry_v2 as cg


class Pending(Exception):
    """A producer or a different scoring process has not yet published its receipt."""


def require_digest(path, expected):
    if not path.is_file() or not expected or sha(path) != expected:
        raise ValueError(f"Missing or altered file in a completed stage: {path}")


def complete_marker(path):
    if not path.is_file():
        raise Pending(str(path))
    return read_json(path)


def normalize_group(stage, group):
    # Free and budget-controlled native training start from precisely the same charts.
    return "shared_native" if stage == "initial" and group == "native" else group


def stage_input(root, scan, stage, group):
    site = root / "e2" / f"scan{scan}"
    source = site/"native" if group in ("native","shared_native") else site/"charts"/group
    chart = source/"charts_data.npz"
    if group in ("native","shared_native"):
        marker = source / "round2-align.json"
        record = complete_marker(marker)
        if record["fingerprint"]["stage"]!="align" or record["fingerprint"]["official"]!=OFFICIAL_SHA:
            raise ValueError("Wrong native alignment stage or upstream version")
        chart_digest=record["artifacts"]["charts_data.npz"]
    else:
        marker = source / ("custom_init.json" if group.startswith("full_") else "adapter.json")
        record = complete_marker(marker)
        chart_digest = record["sha256"] if group.startswith("full_") else record["chart_sha256"]
    require_digest(chart,chart_digest)
    dependencies = {str(marker):sha(marker)}
    if stage=="initial":
        mesh = site/"initial_meshes"/(group+".ply")
        note_file = mesh.with_suffix(".json")
        if note_file.is_file():
            note=read_json(note_file)
            if note["charts"]!=chart_digest or note["unit"]!="metres":
                raise ValueError("Initial mesh has different chart inputs or units")
            require_digest(mesh,note["mesh"])
            dependencies[str(note_file)]=sha(note_file)
        else:
            mesh=None
    else:
        model=site/"models"/group
        final=site/"final_meshes"/group
        mesher_path=final/"round2-mesh.json"
        mesher=complete_marker(mesher_path)
        trainer_path=model/"round2-refine.json"
        trainer=complete_marker(trainer_path)
        camera_hash=sha(source/"cameras.json")
        for receipt,name in ((mesher,"mesh"),(trainer,"refine")):
            fp=receipt["fingerprint"]
            if fp["stage"]!=name or fp["official"]!=OFFICIAL_SHA or fp["cameras"]!=camera_hash:
                raise ValueError(f"Incorrect {name} stage, camera fingerprint or upstream commit")
            if Path(fp["scene"]).resolve()!=source.resolve():
                raise ValueError(f"Unexpected chart scene in {name} receipt")
        if Path(mesher["fingerprint"]["model"]).resolve()!=model.resolve():
            raise ValueError("Mesh points to a different trained model")
        cloud="point_cloud/iteration_7000/point_cloud.ply"
        cloud_sha=trainer["artifacts"][cloud]
        if trainer["fingerprint"]["charts"]!=chart_digest or mesher["fingerprint"]["cloud"]!=cloud_sha:
            raise ValueError("Mesh, training checkpoint and chart sources do not form a chain")
        require_digest(model/cloud,cloud_sha)
        mesh=final/"tetra_mesh_binary_search_7.ply"
        require_digest(mesh,mesher["artifacts"][mesh.name])
        for path in (mesher_path,trainer_path):
            dependencies[str(path)]=sha(path)
    return source, mesh, dependencies


def chart_coordinates(pts, depths, scale, pose, intrinsic, chart_pose=None):
    cam=pts.astype(np.float64)/scale @ pose[:3,:3].T + pose[:3,3]
    z=cam[...,2]
    if not np.isfinite(cam).all() or not np.isfinite(depths).all():
        raise ValueError("Invalid chart geometry")
    native_um=cg.compare_depths(pts.astype(np.float64)/scale,depths.astype(np.float64)/scale,
                                pose if chart_pose is None else chart_pose)
    uvw=cam@intrinsic.T
    positive=z>1.e-6
    pixels=np.floor(uvw[...,:2]/np.where(positive,z,1.)[...,None]+.5).astype(np.int64)
    inside=positive & (pixels>=0).all(-1) & (pixels<256).all(-1)
    if not inside.any():
        raise ValueError("Chart has no rays inside the calibrated 256-square crop")
    hits=pixels[inside]
    unique=len(np.unique(hits[:,0]+256*hits[:,1]))
    return dict(native_height=z.shape[0],native_width=z.shape[1],native_vertices=int(z.size),
                positive_vertices=int(positive.sum()),projected_inside=int(inside.sum()),
                native_fraction_inside=float(inside.mean()),unique_camera256_pixels=unique,
                camera256_fraction=unique/65536.,pixel_min=hits.min(0).tolist(),pixel_max=hits.max(0).tolist(),
                max_native_vertex_depth_um=native_um,
                p95_vertex_depth_error_mm=float(np.percentile(np.abs(z-depths/scale),95)*1000),
                max_vertex_depth_error_mm=float(np.abs(z-depths/scale).max()*1000))


def coordinate_audit(root,scan,source):
    site=root/"e2"/f"scan{scan}"
    proof_file=site/"camera_replay_v2"/"verified.json"
    if not proof_file.is_file():
        probe=proof_file.with_name("attempt1.json")
        if not probe.is_file():
            raise Pending(str(proof_file))
        proof_file=probe
    proof=cg.load_camera_proof(proof_file,site/"native",site/"input")
    input_note=read_json(site/"input/input.json")
    if input_note["coordinate_unit"]!="metres":
        raise ValueError("Expected MAtCha inputs in metres")
    raw=root/f"data/scan{scan}/cameras.npz"
    require_digest(raw,dtu.HASHES[scan][0])
    if input_note["inputs"]["cameras.npz"]!=dtu.HASHES[scan][0]:
        raise ValueError("Calibration belongs to a different DTU scene")
    source_cams=read_json(source/"cameras.json")
    views={r["filename"]:r for r in input_note["views"]}
    names=[Path(path).name for path in source_cams["filepaths"]]
    if len(names)!=3 or set(names)!=set(views) or {r["view"] for r in views.values()}!={22,25,28}:
        raise ValueError("Unexpected DTU views")
    result={}
    with np.load(raw,allow_pickle=False) as truth, np.load(source/"charts_data.npz",allow_pickle=False) as charts:
        scale=float(np.asarray(charts["scale_factor"]).item())
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid native chart scale")
        points,depths=charts["pts"],charts["depths"]
        for i,name in enumerate(names):
            row=views[name]
            k,pose,_,_=_calibration(dict(camera_id=row["view"]),truth)
            pose[:3,3]*=.001
            c2w=np.asarray(source_cams["cams2world"][i])
            if not np.allclose(np.linalg.inv(c2w),pose,rtol=1.e-5,atol=2.e-5):
                raise ValueError("Native scene not in original DTU metric world frame")
            x,y,side=row["crop"]
            ratio=256./side
            transform=np.array([[ratio,0.,ratio*(.5-x)-.5],[0.,ratio,ratio*(.5-y)-.5],[0.,0.,1.]])
            k256=transform@k
            if not np.allclose(k256,row["K_depth"],rtol=1.e-6,atol=1.e-5):
                raise ValueError("Pixel-centre crop transform differs from frozen input")
            owner=proof["views"][str(row["view"])]
            if owner["filename"]!=name or not np.allclose(owner["dataset_w2c_m"],pose,atol=1e-8,rtol=1e-8):
                raise ValueError("Native chart pose receipt differs from frozen dataset calibration")
            chart_pose=np.asarray(owner["p3d_w2c_m"])
            stats=chart_coordinates(points[i],depths[i],scale,pose,k256,chart_pose)
            stats["native_to_calibrated_centre_mm"]=float(1000*np.linalg.norm(
                np.linalg.inv(chart_pose)[:3,3]-np.linalg.inv(pose)[:3,3]))
            stats["camera_center_error_mm"]=float(1000*np.linalg.norm(c2w[:3,3]-np.linalg.inv(pose)[:3,3]))
            result[str(row["view"])]=stats
    return dict(scale_factor=scale,metres_to_scanner_mm=1000.,scanner_camera_sha256=sha(raw),
                native_camera_proof_sha256=sha(proof_file),native_camera_proof=str(proof_file),
                convention="World coordinates of DTU calibration; pixel-centre crop; optical-axis depth",per_view=result)


def truth_digests(dataset,scan):
    files=[dataset/"ObsMask"/f"ObsMask{scan}_10.mat",dataset/"ObsMask"/f"Plane{scan}.mat",
           dataset/"Points/stl"/f"stl{scan:03d}_total.ply"]
    values={}
    for path in files:
        if not path.is_file():
            raise Pending(str(path))
        values[path.name]=sha(path)
        metadata=path.with_suffix(path.suffix+".json")
        if metadata.exists() and read_json(metadata)["sha256"]!=values[path.name]:
            raise ValueError(f"DTU input no longer matches its extraction record: {path}")
    return values


def mesh_frame_audit(mesh,obs_mask):
    import open3d as o3d
    from scipy.io import loadmat
    geometry=o3d.io.read_triangle_mesh(str(mesh))
    pts=np.asarray(geometry.vertices)
    if not geometry.has_triangles() or not np.isfinite(pts).all():
        raise ValueError("Expected nonempty finite frozen mesh")
    bb=np.asarray(loadmat(str(obs_mask),variable_names=["BB"])["BB"],dtype=float).reshape(2,3)
    pmin,pmax=pts.min(0)*1000.,pts.max(0)*1000.
    if (pmax<bb[0]-60.).any() or (pmin>=bb[1]+120.).any():
        raise ValueError("Metric mesh bounds are disjoint from the benchmark bounding box with official padding")
    inside=((pts>=(bb[0]-60.)/1000.) & (pts<(bb[1]+120.)/1000.)).all(axis=1)
    return dict(mesh_vertices=len(pts),mesh_triangles=len(geometry.triangles),observed_bbox_mm=bb.tolist(),
                metric_mesh_min_mm=pmin.tolist(),metric_mesh_max_mm=pmax.tolist(),
                vertices_inside_padded_bbox=int(inside.sum()),padded_bbox_vertex_fraction=float(inside.mean()))


def existing_result(dest,mesh_hash,truth,scan):
    f=dest/"metrics.json"
    if not f.exists():
        return None
    record=read_json(f)
    inputs=record["inputs"]
    expected=dict(mesh=mesh_hash,truth=truth,evaluator=matcha_mesh.EVALUATOR,scan=scan,
                  seed=23,metres_to_mm=1000.,density_mm=.2,patch_mm=60.,truncation_mm=20.)
    if inputs!=expected or not np.isfinite([record[k] for k in ("accuracy_mm","completeness_mm","chamfer_mm")]).all():
        raise ValueError("Existing scores belong to different inputs or are nonfinite")
    if min(record["prediction_points_retained"],record["scan_points_retained"])<=0:
        raise ValueError("Empty scoring denominator")
    return record


def score(a,scan,stage,group):
    site=a.root/"e2"/f"scan{scan}"
    group=normalize_group(stage,group)
    dest=site/"metrics"/stage/group
    audit=site/"score_existing"/stage/group
    with matcha_batch.shared_record(audit,"score"):
        source,mesh,dependencies=stage_input(a.root,scan,stage,group)
        truth=truth_digests(a.dataset,scan)
        require_digest(a.evaluator,matcha_mesh.EVALUATOR)
        if mesh is None and (dest/"initial-source.ply").exists():
            saved=read_json(dest/"initial-source.json")
            if saved["unit"]!="metres" or saved["charts"]!=sha(source/"charts_data.npz"):
                raise ValueError("Previous initial export no longer matches its chart")
            mesh=dest/"initial-source.ply"
            require_digest(mesh,saved["mesh"])
        if mesh is not None:
            current=existing_result(dest,sha(mesh),truth,scan)
            if current:
                return current
        if dest.exists():
            raise Pending(f"Another scorer has created {dest} without a completed result")
        attempt=Path(mkdtemp(prefix="attempt-",dir=audit))
        working=attempt/"output"
        working.mkdir()
        try:
            check=coordinate_audit(a.root,scan,source)
            if mesh is None:
                mesh=working/"initial-source.ply"
                matcha_mesh.export_chart(a.repo,source,mesh)
            check["mesh_in_scanner_frame"]=mesh_frame_audit(mesh,a.dataset/"ObsMask"/f"ObsMask{scan}_10.mat")
            write_json(working/"coordinate-audit.json",check)
            record=matcha_mesh.evaluate(mesh,a.dataset,a.evaluator,scan,working,a.workers)
            for path,digest in dependencies.items():
                require_digest(Path(path),digest)
            require_digest(mesh,record["inputs"]["mesh"])
            existing_result(working,record["inputs"]["mesh"],truth,scan)
            write_json(working/"producer.json",dict(markers=dependencies,stage=stage,group=group,scan=scan,
                       scorer_sha256=sha(__file__),metric_source_sha256=sha(matcha_mesh.__file__)))
            dest.parent.mkdir(parents=True,exist_ok=True)
            try:
                working.rename(dest)
            except OSError:
                if dest.is_dir() and existing_result(dest,record["inputs"]["mesh"],truth,scan):
                    return record
                raise
            return record
        except Exception:
            (attempt/"failure.log").write_text(traceback.format_exc(),encoding="utf-8")
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("root","repo","evaluator"):
        p.add_argument("--"+item,required=True,type=Path)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--scans",nargs="+",type=int,required=True,choices=matcha_batch.DEV+matcha_batch.INDEPENDENT)
    p.add_argument("--stages",nargs="+",choices=("initial","final"),default=("initial","final"))
    p.add_argument("--groups",nargs="+",choices=("native",*matcha_batch.GROUPS),default=("native",*matcha_batch.GROUPS))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--poll-seconds",type=float,default=0.,help="Wait for outstanding producer markers or GT, with this interval")
    a=p.parse_args()
    a.root=a.root.resolve(strict=True)
    a.repo=a.repo.resolve(strict=True)
    a.evaluator=a.evaluator.resolve(strict=True)
    a.dataset=(a.dataset or a.root/"data/dtu_mesh_eval").resolve()
    if a.workers<1 or a.poll_seconds<0:
        p.error("Invalid worker count or polling interval")
    remaining={(scan,stage,normalize_group(stage,g)) for scan in a.scans for stage in a.stages for g in a.groups}
    errors=[]
    while remaining:
        for unit in sorted(remaining):
            scan,stage,group=unit
            try:
                r=score(a,*unit)
            except Pending:
                continue
            except Exception:
                directory=a.root/"e2"/f"scan{scan}"/"score_existing"/stage/group
                directory.mkdir(parents=True,exist_ok=True)
                folder=Path(mkdtemp(prefix="failure-",dir=directory))
                (folder/"error.log").write_text(traceback.format_exc(),encoding="utf-8")
                errors.append(unit)
                print(json.dumps(dict(scan=scan,stage=stage,group=group,status="failed",log=str(folder/"error.log"))),flush=True)
            else:
                print(json.dumps(dict(scan=scan,stage=stage,group=group,status="scored",accuracy_mm=r["accuracy_mm"],
                      completeness_mm=r["completeness_mm"],chamfer_mm=r["chamfer_mm"],
                      result=str(a.root/"e2"/f"scan{scan}"/"metrics"/stage/group/"metrics.json"))),flush=True)
            remaining.remove(unit)
        if not a.poll_seconds or not remaining:
            break
        time.sleep(a.poll_seconds)
    print(json.dumps(dict(pending=sorted(remaining),failed=errors)),flush=True)
    if errors:
        raise SystemExit(1)


if __name__=="__main__":
    main()
