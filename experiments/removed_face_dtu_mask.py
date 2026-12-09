"""Post-hoc forward-only DTU mask/truncation audit of frozen joint removals."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

from . import real_anchor_surface as surface


EVALUATOR="927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
N=4096
CATEGORIES=("outside_roi","inside_roi_outside_obs","inside_obs_distance_ge20","inside_obs_distance_lt20")


def samples(triangle,rng):
    u,v=rng.random((N,2)).T
    t=np.sqrt(u)
    return ((1.-t)[:,None]*triangle[0]+(t*(1.-v))[:,None]*triangle[1]+(t*v)[:,None]*triangle[2])


def classify(points,bb,res,mask,tree):
    # Same millimetre world coordinates, float32 BB, asymmetric ROI and rounded voxel indices as eval.py.
    inside=((points>=bb[:1]-60.)&(points<bb[1:]+120.)).all(1)
    idx=np.flatnonzero(inside)
    grid=np.around((points[idx]-bb[:1])/res).astype(np.int32)
    valid=((grid>=0)&(grid<mask.shape)).all(1)
    observed=idx[valid][np.asarray(mask[tuple(grid[valid].T)],bool)]
    classes=np.zeros(len(points),np.uint8);classes[inside]=1
    distances=np.full(len(points),np.nan)
    if len(observed):
        d=tree.query(points[observed],k=1,eps=0.)[0]
        distances[observed]=d
        classes[observed]=np.where(d<20.,3,2)
    return classes,distances,int((~valid).sum())


def divide(a,b):
    return float(a/b) if b else None


def per_face(idx,triangle,counts,source_area,source_hits,classify_points,rng):
    v=triangle;area=float(.5*np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0])))
    row=dict(face=int(idx),area_m2=area,original_area_share=divide(area,source_area),
             hits_22_25_28=counts.tolist(),total_hits=int(counts.sum()),
             input_first_hit_share=divide(counts.sum(),source_hits.sum()))
    raw=dict(n=np.zeros(4,np.int64),ds=np.zeros(4),bad_vox=0)
    if area>0.:
        classes,d,bad=classify_points(samples(v*1000.,rng))
        raw=dict(n=np.bincount(classes,minlength=4),ds=np.bincount(classes,np.nan_to_num(d),minlength=4),
                 bad_vox=bad)
    row.update(samples=int(raw["n"].sum()),category_counts=dict(zip(CATEGORIES,raw["n"].tolist())),
               roi_in_grid_out=raw["bad_vox"],near_mean_mm=divide(raw["ds"][3],raw["n"][3]),
               rejected_mean_mm=divide(raw["ds"][2],raw["n"][2]),
               observed_untruncated_mean_mm=divide(raw["ds"][2:].sum(),raw["n"][2:].sum()))
    return row,raw


def run(run_root,dataset,evaluator,scan):
    import open3d as o3d
    key=f"scan{scan}";strict=run_root/"metrics/local-surface"/key;rank=run_root/"metrics/face-attribution"/key
    rec=surface.verify_seal(strict)
    grid=surface.read(rank/"overlap.json")
    if grid["inputs"]["strict_seal"]!=surface.sha(strict/"sealed.json"):
        raise ValueError("Face rank refers to another strict arm")
    surface.verified(evaluator,EVALUATOR)
    path=dataset/f"ObsMask/ObsMask{scan}_10.mat";stl=dataset/f"Points/stl/stl{scan:03d}_total.ply"
    truth={}
    for f in (path,stl):
        receipt=surface.read(f.with_suffix(f.suffix+".json"))
        surface.verified(f,receipt["sha256"]);truth[f.name]=receipt["sha256"]
    origin=rec["arms"]["original"]["mesh_sha256"]
    ref=strict/"official-dtu"/origin/"metrics.json"
    h=surface.sha(ref) if ref.exists() else None
    identity=dict(strict=surface.sha(strict/"sealed.json"),rank=surface.sha(rank/"overlap.json"),ground_truth=truth,
                  original_mesh=origin,official_original_score=h,evaluator=EVALUATOR,seed=23,
                  samples_per_positive_area_face=N,code=surface.sha(Path(__file__)))
    out=run_root/"metrics/removed-face-dtu-mask"/key
    target=out/("with-official.json" if h else "awaiting-official.json")
    if target.exists():
        cached=surface.read(target)
        if cached["inputs"]!=identity:
            raise ValueError("Different frozen mask diagnostic already exists")
        return cached
    official=None
    if h:
        score=surface.read(ref);i=score["inputs"]
        if (i["mesh"]!=origin or i["evaluator"]!=EVALUATOR or i["scan"]!=scan or i["seed"]!=23 or
            i["truncation_mm"]!=20. or i["patch_mm"]!=60. or any(i["truth"][k]!=v for k,v in truth.items())):
            raise ValueError("GT/mesh/evaluator mismatch with official baseline")
        inside=score["prediction_points_in_mask"];retained=score["prediction_points_retained"]
        official=dict(in_obs=inside,retained_lt20=retained,retained_fraction=divide(retained,inside),
                      downsampled=score["surface_samples_down"],mean_retained_mm=score["accuracy_mm"])
    rankings=surface.verified(rank/"rankings.npz",grid["rankings_sha256"])
    with np.load(rankings,allow_pickle=False) as f:
        visible=f["original_face_ids"];selected=np.sort(f["anchor_gaussian"]);hits=f["hits_22_25_28"]
        ix=np.searchsorted(visible,selected)
        if not np.array_equal(visible[ix],selected):
            raise ValueError("Missing original face occupancy")
        src_hits=hits.sum(0);hit_rows=hits[ix]
    with np.load(strict/"anchor_gaussian/removed_face_ids.npz",allow_pickle=False) as f:
        if not np.array_equal(selected,np.sort(f["original_triangle_ids"])):
            raise ValueError("Face ID sets differ")
    if not np.array_equal(src_hits,grid["hit_pixels_by_view"]):
        raise ValueError("Source-ray denominators differ")
    total_area=rec["source_area_m2"]
    tri_area=rec["arms"]["anchor_gaussian"]["removed_area_m2"]
    weighted=np.zeros(4);sums=np.zeros(4);total=np.zeros(4,np.int64);out_grid=0.;faces=[]
    if len(selected):
        volume=loadmat(path);bb=volume["BB"].astype(np.float32);obs=volume["ObsMask"];res=volume["Res"]
        if bb.shape!=(2,3) or obs.ndim!=3 or np.any(res<=0):
            raise ValueError("Unexpected official bounding box, mask or resolution")
        pc=o3d.io.read_point_cloud(str(stl))
        xyz=np.asarray(pc.points)
        if len(xyz)==0 or not np.isfinite(xyz).all():
            raise ValueError("Invalid full DTU scan")
        tree=cKDTree(xyz)
        m=o3d.io.read_triangle_mesh(str(strict/"original/mesh.ply"))
        vertices=np.asarray(m.vertices);tri=np.asarray(m.triangles)[selected]
        rng=np.random.Generator(np.random.PCG64(23))
        for idx,v,hits in zip(selected,vertices[tri],hit_rows):
            row,raw=per_face(idx,v,hits,total_area,src_hits,
                lambda p:classify(p,bb,res,obs,tree),rng)
            faces.append(row)
            w=row["area_m2"]/N
            total+=raw["n"];weighted+=raw["n"]*w;sums+=raw["ds"]*w;out_grid+=raw["bad_vox"]*w
    if not np.isclose(weighted.sum(),tri_area,rtol=1e-8,atol=1e-12):
        raise ValueError("Partition does not conserve frozen removed area")
    removed_hits=hit_rows.sum(0)
    summary=dict(removed_faces=len(faces),removed_area_m2=tri_area,source_area_m2=total_area,
        removed_area_share=divide(tri_area,total_area),removed_hits_22_25_28=removed_hits.tolist(),
        source_hits_22_25_28=src_hits.tolist(),input_first_hit_share=divide(removed_hits.sum(),src_hits.sum()),
        area_categories={k:dict(samples=int(total[j]),area_m2=float(weighted[j]),
                    fraction_of_removed_area=divide(weighted[j],tri_area)) for j,k in enumerate(CATEGORIES)},
        in_roi_outside_grid_area_m2=float(out_grid),obs_mean_before_truncation_mm=divide(sums[2:].sum(),weighted[2:].sum()),
        obs_mean_retained_mm=divide(sums[3],weighted[3]),obs_mean_rejected_mm=divide(sums[2],weighted[2]))
    result=dict(inputs=identity,scan=scan,official_original=official,summary=summary,per_face=faces,
              scope="Post-hoc area quadrature of removed triangles. Official forward means use global radius suppression and truncation. Reverse distances are not estimated.")
    surface.put(target,result)
    return result


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","dataset","eval-script"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scan",required=True,type=int,choices=surface.DEV)
    a=p.parse_args();root=a.run.resolve(strict=True)
    out=root/f"metrics/removed-face-dtu-mask/scan{a.scan}";out.mkdir(parents=True,exist_ok=True)
    with (out/"audit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        r=run(root,a.dataset,a.eval_script,a.scan)
    print(a.scan,json.dumps(dict(summary=r["summary"],official=r["official_original"])),flush=True)


if __name__=="__main__":
    main()
