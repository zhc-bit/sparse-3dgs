"""Audit camera-25 first hits in absolute scanner coordinates using the raw 3x4 DTU projection."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import round2_results as results
from .ray_error_decomposition import sha, put


def physical_camera(matrix):
    p=np.array(matrix[:3,:4],dtype=np.float64)
    p*=np.sign(np.linalg.det(p[:,:3]))/np.linalg.norm(p[2,:3])
    center=-np.linalg.solve(p[:,:3],p[:,3])
    return p,center


def raw_rays(p,uv256,nearest_pfm_sample=False):
    raw=(np.asarray(uv256,float)+.5)*(1200./256.)-.5+[200,0]
    if nearest_pfm_sample:
        raw=np.floor(raw+.5)
    pixels=np.column_stack([raw,np.ones(len(raw))])
    return np.linalg.solve(p[:,:3],pixels.T).T


def quantile(x):
    values=np.asarray(x)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite statistic")
    return dict(n=values.size,mean=float(values.mean()) if values.size else None,
                p0_1_50_95_99_999_100=np.percentile(values,[0,1,50,95,99,99.9,100]).tolist() if values.size else [])


def triangle_first_hits(vertices_mm,faces,center,rays):
    """Double-sided ray/triangle intersections; no Open3D raycaster and no normalized directions."""
    best=np.full(len(rays),np.inf)
    for first in range(0,len(faces),65536):
        tri=vertices_mm[faces[first:first+65536]]
        base=tri[:,0]
        e1,e2=tri[:,1]-base,tri[:,2]-base
        s=center-base
        q=np.cross(s,e1)
        tnum=np.einsum("ij,ij->i",e2,q)
        normal=np.cross(e1,e2)
        eps=1e-13*np.maximum(1.,np.linalg.norm(normal,axis=1))
        for i,d in enumerate(rays):
            h=np.cross(d,e2)
            det=np.einsum("ij,ij->i",e1,h)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>eps)
            u=np.einsum("ij,ij->i",s,h)*inv
            v=np.einsum("ij,j->i",q,d)*inv
            t=tnum*inv
            allowed=(inv!=0)&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1.+1e-9)&(t>0)
            if allowed.any():
                best[i]=min(best[i],float(t[allowed].min()))
    return np.where(np.isfinite(best),best,np.nan)


def projected_centres(raw,uv,metric_points):
    hp=np.column_stack([1000.*metric_points,np.ones(len(metric_points))])@raw.T
    pixels=(hp[:,:2]/hp[:,2:3]-[200,0]+.5)*(256./1200.)-.5
    return quantile(np.linalg.norm(pixels-uv,axis=1))


def source(run,rel,checks,expected=None):
    p=run/rel
    h=sha(p)
    if expected is not None and h!=expected:
        raise ValueError(f"Digest mismatch: {rel}")
    checks[rel]=h
    return p


def run_probe(run,scan,groups,random_count):
    import open3d as o3d
    from scipy.spatial import cKDTree
    from . import dtu, audit
    from . import matcha_visible
    src=results.Sources(run)
    hashes={}
    site=results.site(scan)
    inputs=src.read(site+"/input/input.json")
    row=next(r for r in inputs["views"] if r["view"]==25)
    cams=source(run,f"e2/data/scan{scan}/cameras.npz",hashes,inputs["inputs"]["cameras.npz"])
    if hashes[f"e2/data/scan{scan}/cameras.npz"]!=dtu.HASHES[scan][0]:
        raise ValueError("Wrong DTU raw camera archive")
    with np.load(cams,allow_pickle=False) as f:
        raw,center=physical_camera(f["world_mat_25"])
    if row["crop"]!=[200,0,1200]:
        raise ValueError("Unexpected native full-resolution crop")
    layout=site+"/metrics/final/visible"
    vr=src.read(layout+"/metrics.json")
    if vr["scan"]!=scan or vr["reference_view"]!=25:
        raise ValueError("Visible receipt points to another scene/view")
    first=source(run,layout+"/first_hits.npz",hashes,vr["first_hits_sha"])
    pfm=source(run,f"e2/data/audit/scan{scan}_25.pfm",hashes,vr["gt_sha"])
    if dtu.verify_truth(pfm,scan)!=vr["gt_sha"]:
        raise ValueError("PFM calibration source mismatch")
    with pfm.open("rb") as f:
        if f.readline().strip()!=b"Pf" or f.readline().split()!=[b"1600",b"1200"] or float(f.readline())!=-1:
            raise ValueError("Unexpected PFM header")
        full=np.fromfile(f,"<f4").reshape(1200,1600)[::-1]
    i=np.floor((np.arange(256)+.5)*1200./256.).astype(int)
    gt=full[np.ix_(i,i+200)].astype(float)
    reference,_=audit.read_depth(pfm)
    if not np.array_equal(gt,reference,equal_nan=True):
        raise ValueError("Independent PFM extraction disagrees with scored input")
    with np.load(first,allow_pickle=False) as f:
        maps={g:1000.*f[g].astype(np.float64) for g in groups}
    aa,bb=(maps[g] for g in groups)
    valid=np.isfinite(gt)&(gt>0)
    common=valid & np.isfinite(aa) & np.isfinite(bb)
    if not common.any():
        raise ValueError("No GT-valid common rays for requested pair")
    coords=np.argwhere(common)[:,::-1]
    a,b,z=aa[common],bb[common],gt[common]
    delta=np.abs(b-z)-np.abs(a-z)
    order=np.argsort(delta)
    rng=np.random.default_rng(911430)
    indexes=np.unique(np.concatenate([rng.choice(len(a),min(random_count,len(a)),replace=False),
                                     order[:4],order[-4:]]))
    points=coords[indexes]
    rays=raw_rays(raw,points)
    rfit=matcha_visible.rays_for_camera(np.asarray(row["K_depth"]),np.asarray(row["world_to_camera_m"]))
    from_adapter=rfit[points[:,1],points[:,0]]
    with np.errstate(invalid="raise"):
        cam_check=dict(independent_camera_center_mm=center.tolist(),original_to_adapter_camera_centre_mm=quantile(
                np.linalg.norm(1000.*from_adapter[:,:3]-center,axis=1)),
            displacement_after_one_metre_optical_depth_mm=quantile(np.linalg.norm(1000*(from_adapter[:,3:]-rays),axis=1)),
            adapter_one_metre_original_projection_pixel_drift=projected_centres(
                raw,points,from_adapter[:,:3].astype(float)+from_adapter[:,3:].astype(float)))
    final=src.read(site+"/metrics/final/"+groups[0]+"/metrics.json")
    cloud_name=f"stl{scan:03d}_total.ply"
    cloud_rel=f"e2/data/dtu_mesh_eval/Points/stl/{cloud_name}"
    cloudfile=source(run,cloud_rel,hashes,final["inputs"]["truth"][cloud_name])
    cloud=np.asarray(o3d.io.read_point_cloud(str(cloudfile)).points)
    if not len(cloud) or not np.isfinite(cloud).all():
        raise ValueError("Invalid scanner point cloud")
    tree=cKDTree(cloud)
    valid_uv=np.argwhere(valid)[:,::-1][::7]
    gt_values=gt[valid_uv[:,1],valid_uv[:,0]]
    gt_xyz=center+raw_rays(raw,valid_uv,True)*gt_values[:,None]
    independent_reference=dict(valid_gt_pixels=int(valid.sum()),sample_count=len(valid_uv),sampling="every seventh valid PFM pixel",
                               GT_depth_mm=quantile(gt_values),distance_GT_backprojection_to_raw_scanner_mm=quantile(tree.query(gt_xyz)[0]))
    out=dict(scan=scan,before=groups[0],after=groups[1],units="original DTU millimetres; no ICP or fitted scale",
             camera=cam_check,physical_reference=independent_reference,meshes={},pair=dict(common_rays=len(a),
                 common_signed_mae_delta_mm=quantile(delta),before_depth_mm=quantile(a),after_depth_mm=quantile(b),
                 gt_common_depth_mm=quantile(z),tail_contribution={str(t):dict(
                     rays=int((np.abs(delta)>t).sum()),sum_delta_divided_by_all_common_mm=float(delta[np.abs(delta)>t].sum()/len(delta)))
                     for t in (20,100,500,1000)}),tested_uv256=points.tolist())
    for g in groups:
        meta=src.read(site+f"/final_meshes/{g}/round2-mesh.json")
        trainer=src.read(site+f"/models/{g}/round2-refine.json")
        metrics=src.read(site+f"/metrics/final/{g}/metrics.json")
        fp=meta["fingerprint"]
        cloud_key="point_cloud/iteration_7000/point_cloud.ply"
        if (fp["stage"]!="mesh" or trainer["fingerprint"]["stage"]!="refine" or fp["official"]!=trainer["fingerprint"]["official"]
                or fp["cloud"]!=trainer["artifacts"][cloud_key] or fp["cameras"]!=trainer["fingerprint"]["cameras"]):
            raise ValueError(f"Training and meshing receipts disagree for {g}")
        h=meta["artifacts"]["tetra_mesh_binary_search_7.ply"]
        if h!=vr["meshes"][g] or h!=metrics["inputs"]["mesh"] or metrics["inputs"]["truth"][cloud_name]!=hashes[cloud_rel]:
            raise ValueError(f"Mesh hash differs between extraction, first-hit and scanner score for {g}")
        mf=source(run,site+f"/final_meshes/{g}/tetra_mesh_binary_search_7.ply",hashes,h)
        mesh=o3d.io.read_triangle_mesh(str(mf))
        vert=np.asarray(mesh.vertices)*1000.
        faces=np.asarray(mesh.triangles)
        if not len(faces) or not np.isfinite(vert).all():
            raise ValueError("Invalid final triangle mesh")
        saved=maps[g][points[:,1],points[:,0]]
        independent=triangle_first_hits(vert,faces,center,rays)
        hit=np.isfinite(independent)
        captured=center+rays*saved[:,None]
        m=dict(sha256=h,triangles=len(faces),vertices=len(vert),mesh_xyz_mm_min=vert.min(0).tolist(),
            mesh_xyz_mm_max=vert.max(0).tolist(),independent_hits=int(hit.sum()),sampled_expected_hits=len(saved),
            abs_independent_vs_archived_hit_mm=quantile(np.abs(independent[hit]-saved[hit])),
            samples=[dict(uv=uv.tolist(),gt_mm=float(t),saved_mm=float(s),independent_mm=float(j) if np.isfinite(j) else None,
                    hit_to_scanner_mm=float(d)) for uv,t,s,j,d in zip(points,z[indexes],saved,independent,tree.query(captured)[0])],
            scorer=dict(accuracy_mm=metrics["accuracy_mm"],completeness_mm=metrics["completeness_mm"],chamfer_mm=metrics["chamfer_mm"],
                d2s_retained=metrics["prediction_points_retained"],d2s_in_mask=metrics["prediction_points_in_mask"],
                s2d_retained=metrics["scan_points_retained"],s2d_above_plane=metrics["scan_points_above_plane"]))
        scaled_rel=site+f"/metrics/final/{g}/mesh-in-dtu-mm.ply"
        if (run/scaled_rel).is_file():
            sf=source(run,scaled_rel,hashes)
            scored_mesh=o3d.io.read_triangle_mesh(str(sf))
            scored_v=np.asarray(scored_mesh.vertices)
            scored_f=np.asarray(scored_mesh.triangles)
            m["actual_scoring_copy"]=dict(path=scaled_rel,same_topology=bool(np.array_equal(faces,scored_f)),
                max_pointwise_unit_conversion_error_mm=(float(np.linalg.norm(scored_v-vert,axis=1).max())
                    if scored_v.shape==vert.shape else None))
        trained_rel=site+f"/models/{g}/cameras.json"
        if (run/trained_rel).is_file():
            trained=json.loads(source(run,trained_rel,hashes).read_bytes())
            camera=next(c for c in trained if int(Path(c["img_name"]).stem)==25)
            world_delta=captured/1000.-np.asarray(camera["position"])
            cv=world_delta@np.asarray(camera["rotation"])
            xy=cv[:,:2]/cv[:,2:3]*[camera["fx"],camera["fy"]]+[camera["width"]/2,camera["height"]/2]
            normalized=(xy+.5)*[256./camera["width"],256./camera["height"]]-.5
            m["training_camera"]=dict(centre_difference_mm=float(np.linalg.norm(1000*np.asarray(camera["position"])-center)),
                camera_z_minus_raw_z_mm=quantile(1000*cv[:,2]-saved),symmetric_fov_projection_pixel_drift=quantile(
                    np.linalg.norm(normalized-points,axis=1)),renderer_convention="centered FoV; compare projected crop pixels")
        out["meshes"][g]=m
    hashes.update({k:v["sha256"] for k,v in src.hashes.items()})
    out["source_sha256"]=hashes
    out["implementation_sha256"]=sha(Path(__file__))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--scan",type=int,choices=results.SCANS,default=55)
    p.add_argument("--groups",nargs=2,choices=results.GROUPS,default=("full_spatial","full_selected"))
    p.add_argument("--random-rays",type=int,default=16)
    a=p.parse_args()
    if a.random_rays<1 or a.groups[0]==a.groups[1]:
        p.error("Supply distinct groups and at least one random ray")
    root=a.run.resolve(strict=True)
    rec=run_probe(root,a.scan,a.groups,a.random_rays)
    sign=results.digest(results.encode(rec))[:16]
    path=root/"metrics/mesh-frame-probe"/f"scan{a.scan}-{sign}.json"
    put(path,rec)
    print(json.dumps(dict(path=str(path),camera=rec["camera"],reference=rec["physical_reference"],pair=rec["pair"],
        meshes={k:{q:v[q] for q in ("independent_hits","sampled_expected_hits","abs_independent_vs_archived_hit_mm","actual_scoring_copy","training_camera") if q in v} for k,v in rec["meshes"].items()})),flush=True)


if __name__=="__main__":
    main()
