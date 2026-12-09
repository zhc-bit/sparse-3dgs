"""Diagnose camera-25 first intersections on five fixed-budget final meshes in each of six scenes."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import mesh_frame_probe as physical, mesh_hit_layers as layers, round2_results as results
from .ray_error_decomposition import count, mean, put, sha, verified_source


GROUPS=results.GROUPS[1:]
MM_TOL=.01
DEPTH_TOL=.05
BASE="metrics/frontface-sweep-v1"
SHAPE=(256,256)


def front_faces(vertices,faces,origin):
    # For any point P in one triangle, n dot (P-C) is constant. A forward ray
    # meeting the triangle has the same sign of n dot d. Camera C is fixed.
    keep=np.empty(len(faces),bool)
    for i in range(0,len(faces),65536):
        tri=vertices[faces[i:i+65536]].astype(np.float64)
        n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        keep[i:i+len(tri)]=np.einsum("ij,ij->i",n,tri[:,0]-origin)<0
    return keep


def differences(actual,expected):
    a,b=np.isfinite(actual),np.isfinite(expected)
    common=a&b
    d=np.abs(actual[common]-expected[common])
    return dict(rays=actual.size,actual_hit=count(a),expected_hit=count(b),common=count(common),
                missing=count(b&~a),extra=count(a&~b),absolute_error_over_tol=count(d>MM_TOL),
                max_absolute_mm=float(d.max()) if d.size else None,passed=bool(np.array_equal(a,b) and not np.any(d>MM_TOL)))


def compare(gt,raw,front,region):
    valid=region & np.isfinite(gt)&(gt>0)
    a,b=np.isfinite(raw),np.isfinite(front)
    paired=valid&a&b
    lost=valid&a&~b
    changed=paired&(front>raw+DEPTH_TOL)
    er=np.abs(raw-gt)
    ef=np.abs(front-gt)
    d=ef-er
    def fraction(n,den):
        return count(n)/count(den) if count(den) else None
    return dict(region_rays=count(region),gt_valid=count(valid),original_hit=count(valid&a),
        front_hit=count(valid&b),neither=count(valid&~a&~b),original_only_no_front=count(lost),
        front_only_no_original=count(valid&b&~a),original_coverage=fraction(valid&a,valid),
        front_coverage=fraction(valid&b,valid),coverage_loss_fraction_of_valid=fraction(lost,valid),
        paired=count(paired),different_first_surface=count(changed),unchanged_depth_within_tolerance=count(paired&~changed),
        paired_original_mae_mm=mean(er[paired]),paired_front_mae_mm=mean(ef[paired]),
        paired_delta_front_minus_original_mm=mean(d[paired]),original_hit_mae_mm=mean(er[valid&a]),
        front_hit_mae_mm=mean(ef[valid&b]),lost_original_mae_mm=mean(er[lost]),
        paired_initial_error_gt20=count(paired&(er>20)),original_error_gt20=count(valid&a&(er>20)),
        changed_better=count(changed&(d < -DEPTH_TOL)),changed_worse=count(changed&(d>DEPTH_TOL)),
        changed_tied=count(changed&(np.abs(d)<=DEPTH_TOL)),improved_gt20=count(paired&(d < -20)),
        worsened_gt20=count(paired&(d>20)),original_bad_recovered_within20=count(paired&(er>20)&(ef<=20)),
        original_good_worsened_beyond20=count(paired&(er<=20)&(ef>20)),
        original_bad_lost=count(lost&(er>20)),original_good_lost=count(lost&(er<=20)),
        front_within20=count(paired&(ef<=20)),front_within20_per_original_hit=fraction(paired&(ef<=20),valid&a))


def read_scene(root,scan):
    from . import audit,dtu,matcha_visible
    src=results.Sources(root)
    site=results.site(scan)
    viz=site+"/metrics/final/visible"
    manifest=src.read(viz+"/metrics.json")
    if not manifest or manifest["scan"]!=scan or manifest["reference_view"]!=25:
        raise ValueError("Missing or incorrect final camera-25 score receipt")
    if not set(GROUPS).issubset(manifest["meshes"]):
        raise ValueError("Final visible receipt lacks one of the five fixed groups")
    fixed=src.read(site+"/input/input.json")
    row=next(r for r in fixed["views"] if r["view"]==25)
    hashes={}
    def verify(paths,expected):
        path,rel=verified_source(root,paths,expected)
        hashes[rel]=expected
        return path
    def asset(name):
        return [f"{b}/{name}" for b in ("e2-surface-v2","e2")]
    ref=verify(asset(f"runs/matcha-views/scan{scan}/ref25/camera25.npz"),manifest["source_sha"])
    raw=verify(asset(f"data/scan{scan}/cameras.npz"),dtu.HASHES[scan][0])
    if row["crop"]!=[200,0,1200] or fixed["inputs"]["cameras.npz"]!=dtu.HASHES[scan][0]:
        raise ValueError("Calibrated source differs from original DTU crop or archive")
    with np.load(ref,allow_pickle=False) as f:
        if list(f["view_ids"])!=[25,22,28] or not np.allclose(f["K"],row["K_depth"]):
            raise ValueError("Reference intrinsics/order differ from the frozen inputs")
        rays=matcha_visible.rays_for_camera(f["K"],np.asarray(row["world_to_camera_m"]))
    with np.load(raw,allow_pickle=False) as f:
        p,c=physical.physical_camera(f["world_mat_25"])
    uv=np.indices(SHAPE)[::-1].reshape(2,-1).T
    d=physical.raw_rays(p,uv)
    ray0=rays.reshape(-1,6).astype(np.float64)
    origin_error=np.linalg.norm(ray0[:,:3]*1000-c,axis=1)
    direction_error=np.linalg.norm(ray0[:,3:]-d,axis=1)*1000
    calibration=dict(full_image_rays=len(d),max_camera_centre_error_mm=float(origin_error.max()),
        max_direction_error_after_1m_optical_depth_mm=float(direction_error.max()),tolerance_mm=MM_TOL)
    if max(origin_error.max(),direction_error.max())>MM_TOL or not np.all(ray0[:,:3]==ray0[0,:3]):
        raise ValueError(f"Rays differ from the original raw DTU projection: {calibration}")
    saved=verify([viz+"/first_hits.npz"],manifest["first_hits_sha"])
    with np.load(saved,allow_pickle=False) as f:
        archived={g:np.asarray(f[g],np.float64)*1000. for g in GROUPS}
    pfm=verify(asset(f"data/audit/scan{scan}_25.pfm"),manifest["gt_sha"])
    if dtu.verify_truth(pfm,scan)!=manifest["gt_sha"]:
        raise ValueError("PFM truth source changed")
    gt=audit.read_depth(pfm)[0].astype(np.float64)
    if gt.shape!=SHAPE or any(v.shape!=SHAPE for v in archived.values()):
        raise ValueError("Incorrect reference or depth image shape")
    hashes.update({k:v["sha256"] for k,v in src.hashes.items()})
    return src,site,manifest,rays,calibration,gt,archived,hashes


def cast(scene,o3d,rays):
    m=scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)*1000.
    return np.where(np.isfinite(m)&(m>0),m,np.nan)


def crosscheck(scene,verts,faces,rays,raw,front):
    import open3d as o3d
    # A fixed, GT-independent 24-ray independent implementation check on each mesh.
    rng=np.random.default_rng(911430)
    visible=np.flatnonzero(np.isfinite(raw.ravel()))
    ids=np.unique(np.r_[rng.choice(np.prod(SHAPE),12,replace=False),
                        rng.choice(visible,min(12,len(visible)),replace=False)])
    rr=np.ascontiguousarray(rays.reshape(-1,6)[ids])
    try:
        h=scene.list_intersections(o3d.core.Tensor(rr))
        rid=h["ray_ids"].numpy().astype(int)
        ts=h["t_hit"].numpy().astype(np.float64)*1000.
        tids=h["primitive_ids"].numpy().astype(int)
        method="Open3D all intersections on original mesh"
    except (AttributeError,RuntimeError,NotImplementedError):
        rid,ts,tids=layers.all_numpy_intersections(verts.astype(float)*1000.,faces,
                                   rr[0,:3].astype(float)*1000.,rr[:,3:].astype(float))
        method="NumPy double-sided intersections on original mesh"
    target=np.full(len(ids),np.inf)
    tri=verts[faces[tids]].astype(float)
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    facing=np.einsum("ij,ij->i",normals,rr[rid,3:])<0
    select=facing & np.isfinite(ts) & (ts>0)
    np.minimum.at(target,rid[select],ts[select])
    target[~np.isfinite(target)]=np.nan
    return dict(method=method,**differences(front.ravel()[ids],target))


def unit(root,scan,group,source,code):
    import open3d as o3d
    src,site,manifest,rays,cal,gt,archived,hashes=source
    mr=site+f"/final_meshes/{group}/round2-mesh.json"
    sr=site+f"/metrics/final/{group}/metrics.json"
    extraction,score=src.read(mr),src.read(sr)
    filename="tetra_mesh_binary_search_7.ply"
    mesh_hash=manifest["meshes"][group]
    if not extraction or not score or extraction["artifacts"][filename]!=mesh_hash or score["inputs"]["mesh"]!=mesh_hash:
        raise ValueError("Extraction, final scan score and first-hit receipt disagree")
    rel=site+f"/final_meshes/{group}/"+filename
    path,_=verified_source(root,[rel],mesh_hash)
    inputs=dict(**hashes,**{mr:src.hashes[mr]["sha256"],sr:src.hashes[sr]["sha256"],rel:mesh_hash})
    sign=results.digest(results.encode(dict(inputs=inputs,code=code,open3d=o3d.__version__)))[:16]
    dst=root/BASE/f"scan{scan}"/group/sign
    done=dst/"results.json"
    maps=dst/"depths-mm.npz"
    if done.is_file():
        row=json.loads(done.read_bytes())
        if row["status"]=="scored" and row["inputs"]==inputs and sha(maps)==row["depth_maps_sha256"]:
            return row
        raise ValueError("Existing readout differs from its sealed data")
    mesh=o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles():
        raise ValueError("Expected final triangle mesh")
    tmesh=o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    vert=tmesh.vertex.positions.numpy()
    faces=tmesh.triangle.indices.numpy()
    origin=rays[0,0,:3].astype(np.float64)
    keep=front_faces(vert,faces,origin)
    both=o3d.t.geometry.RaycastingScene()
    both.add_triangles(tmesh)
    raw=cast(both,o3d,rays)
    replay=differences(raw,archived[group])
    if not replay["passed"]:
        put(dst/"replay-failure.json",dict(inputs=inputs,camera=cal,double_sided_replay=replay))
        raise ValueError(f"Original full-frame depth replay failed: {replay}")
    front=np.full(SHAPE,np.nan)
    if keep.any():
        one=o3d.t.geometry.RaycastingScene()
        one.add_triangles(tmesh.vertex.positions,o3d.core.Tensor(np.ascontiguousarray(faces[keep],dtype=np.uint32)))
        front=cast(one,o3d,rays)
    verification=crosscheck(both,vert,faces,rays,raw,front)
    invalid=np.isfinite(front)&(~np.isfinite(raw)|(front<raw-MM_TOL))
    if invalid.any() or not verification["passed"]:
        put(dst/"front-failure.json",dict(inputs=inputs,invalid_earlier_or_new=count(invalid),crosscheck=verification))
        raise ValueError("Front subset produces new/earlier hit, or original-mesh enumeration disagrees")
    regions=dict(all_rays=np.ones(SHAPE,bool),initial_abs_error_gt100_on_this_mesh=np.abs(raw-gt)>100.)
    for label,a,b in (("full","full_spatial","full_selected"),("depth","depth_spatial","depth_selected")):
        diff=np.abs(archived[b]-gt)-np.abs(archived[a]-gt)
        regions[label+"_pair_abs_delta_error_gt100"]=np.abs(diff)>100.
    out=dict(status="scored",scan=scan,group=group,code_sha256=code,open3d=o3d.__version__,inputs=inputs,
        calibrated_full_frame=cal,double_sided_replay=replay,independent_subset=verification,
        faces=len(faces),facing_faces=count(keep),all_image_rays=raw.size,all_original_hits=count(np.isfinite(raw)),
        all_front_hits=count(np.isfinite(front)),all_original_only=count(np.isfinite(raw)&~np.isfinite(front)),
        all_neither=count(~np.isfinite(raw)&~np.isfinite(front)),areas={k:compare(gt,raw,front,v) for k,v in regions.items()},
        unchanged_official_dtu=dict(source=sr,accuracy_mm=score["accuracy_mm"],completeness_mm=score["completeness_mm"],
            chamfer_mm=score["chamfer_mm"]),tolerance_mm=MM_TOL,changed_depth_threshold_mm=DEPTH_TOL,
        scope="Orientation is the winding of the actual frozen mesh. Camera-25 first-hit analysis does not change training, mesh extraction or official full-scan CD.")
    dst.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=dst,suffix=".partial",delete=False) as f:
        np.savez_compressed(f,original_mm=raw.astype(np.float32),first_front_mm=front.astype(np.float32))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,maps)
    out.update(depth_maps_sha256=sha(maps),result=done.relative_to(root).as_posix())
    put(done,out)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--scans",nargs="+",type=int,choices=results.SCANS,default=list(results.SCANS))
    p.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    a=p.parse_args()
    root=a.run.resolve(strict=True)
    code=sha(Path(__file__))
    rows=[];fail=[]
    def record(scan,group,exc):
        msg=dict(scan=scan,group=group,error=type(exc).__name__,message=str(exc))
        fail.append(msg)
        put(root/BASE/"failures"/f"scan{scan}-{group}-{results.digest(results.encode(msg))[:12]}.json",msg)
        print("FAILED",json.dumps(msg),flush=True)
    summary=root/BASE/("summary.json" if set(a.scans)==set(results.SCANS) and set(a.groups)==set(GROUPS) else
        "summary-"+results.digest(results.encode([a.scans,a.groups]))[:12]+".json")
    def update():
        by={}
        for g in a.groups:
            group=[r for r in rows if r["group"]==g]
            areas={}
            for name in (group[0]["areas"] if group else ()):
                stats=[r["areas"][name] for r in group]
                areas[name]=dict(scenes=len(stats),summed_counts={k:sum(v[k] for v in stats) for k in stats[0] if type(stats[0][k]) is int},
                    scene_equal={k:dict(n=sum(v[k] is not None for v in stats),mean=mean(np.array([v[k] for v in stats if v[k] is not None])))
                        for k in ("original_coverage","front_coverage","paired_original_mae_mm","paired_front_mae_mm","paired_delta_front_minus_original_mm")})
            by[g]=areas
        put(summary,dict(completed=len(rows),requested=len(set(a.scans))*len(set(a.groups)),groups=by,errors=fail,
            units=[{k:r[k] for k in ("scan","group","result","depth_maps_sha256")} for r in rows],code_sha256=code))
    for scan in dict.fromkeys(a.scans):
        try:
            source=read_scene(root,scan)
        except Exception as exc:
            record(scan,"source",exc)
            update()
            continue
        for group in dict.fromkeys(a.groups):
            try:
                row=unit(root,scan,group,source,code)
                rows.append(row)
                stats=row["areas"]["all_rays"]
                print("SCORED",scan,group,"valid/paired/lost",stats["gt_valid"],stats["paired"],stats["original_only_no_front"],
                    "paired MAE before/after",stats["paired_original_mae_mm"],stats["paired_front_mae_mm"],
                    "anomaly within20/denominator",row["areas"]["full_pair_abs_delta_error_gt100"]["front_within20"],
                    row["areas"]["full_pair_abs_delta_error_gt100"]["gt_valid"],flush=True)
            except Exception as exc:
                record(scan,group,exc)
            update()
    print("SUMMARY",summary,len(rows),"scored",len(fail),"failures",flush=True)
    if fail:
        sys.exit(1)


if __name__=="__main__":
    main()
