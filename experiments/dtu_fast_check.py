"""Cross-check the pinned DTU evaluator on exactly its data_down samples or a fresh input mesh."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from e1.io import read_json,sha
from .candidate_track_replay import ident
from .heldout_surface_truth import atomic_json
from . import dtu_knn_cuda

PIN="927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
COUNTS=("surface_samples_down","prediction_points_in_mask","prediction_points_retained",
        "scan_points_above_plane","scan_points_retained")


def clouds(data,obs,stl,ground):
    bb=obs["BB"].astype(np.float32);mask=obs["ObsMask"];res=obs["Res"]
    inside=((data>=bb[:1]-60)&(data<bb[1:]+120)).all(1)
    reference=data[inside]
    bins=np.around((reference-bb[:1])/res).astype(np.int32)
    good=((bins>=0)&(bins<mask.shape)).all(1)
    grid=bins[good];seen=mask[grid[:,0],grid[:,1],grid[:,2]].astype(bool)
    stl4=np.concatenate([stl,np.ones_like(stl[:,:1])],axis=1)
    above=(ground.reshape(1,4)*stl4).sum(1)>0
    return reference,reference[good][seen],stl[above]


def compare(actual,official):
    integer={k:int(actual[k])-int(official[k]) for k in COUNTS}
    error={k:float(actual[k])-float(official[k]) for k in ("accuracy_mm","completeness_mm","chamfer_mm")}
    return dict(count_differences=integer,differences_mm=error,
                matches_counts_and_1e_minus_8_mm=all(x==0 for x in integer.values()) and all(abs(x)<=1e-8 for x in error.values()))


def run(a):
    import open3d as o3d
    from scipy.io import loadmat
    timer=perf_counter();times={};scan=a.scan
    gt_files=[a.dataset/"ObsMask"/f"ObsMask{scan}_10.mat",a.dataset/"ObsMask"/f"Plane{scan}.mat",
              a.dataset/"Points/stl"/f"stl{scan:03d}_total.ply"]
    gt_sha={p.name:sha(p) for p in gt_files}
    basis=None
    if a.reference:
        basis=read_json(a.reference/"metrics.json")
        exp=dict(mesh=basis["inputs"]["mesh"],truth=gt_sha,evaluator=PIN,scan=scan,seed=23,
            metres_to_mm=1000.,density_mm=.2,patch_mm=60.,truncation_mm=20.)
        if basis["inputs"]!=exp:raise ValueError("Official reference did not use these exact data and evaluation settings")
    meta={}
    if a.mesh:
        from . import dtu_fast_samples as sampler
        fingerprint=sha(a.mesh)
        if basis and basis["inputs"]["mesh"]!=fingerprint:raise ValueError("Different reference mesh")
        data,meta=sampler.get(a.mesh,a.out/"samples",o3d)
    else:
        if not a.reference:raise ValueError("Supply --reference or --mesh")
        vis=a.reference/f"vis_{scan:03d}_d2s.ply"
        data=np.asarray(o3d.io.read_point_cloud(str(vis)).points).copy()
        if len(data)!=basis["surface_samples_down"]:raise ValueError("Different official retained sample count")
        fingerprint=basis["inputs"]["mesh"];meta=dict(source="official_data_down_vis",vis_sha256=sha(vis))
    times["sample_input_s"]=perf_counter()-timer;start=perf_counter()
    ob=loadmat(gt_files[0]);gd=loadmat(gt_files[1])["P"];points=np.asarray(o3d.io.read_point_cloud(str(gt_files[2])).points).copy()
    inside,masked,above=clouds(data,ob,points,gd)
    times["truth_regions_s"]=perf_counter()-start;start=perf_counter()
    engine=dtu_knn_cuda.Nearest(a.out/"cuda-kernel")
    times["cuda_init_s"]=perf_counter()-start;start=perf_counter()
    d=engine.query(points,masked);times["data_to_scan_tree_and_gpu_s"]=perf_counter()-start;start=perf_counter()
    s=engine.query(inside,above);times["scan_to_data_tree_and_gpu_s"]=perf_counter()-start
    good_d=d<20;good_s=s<20
    if not good_d.any() or not good_s.any():raise ValueError("No retained point in a distance direction")
    da=float(d[good_d].mean());sa=float(s[good_s].mean())
    actual=dict(surface_samples_down=len(data),prediction_points_in_mask=len(d),prediction_points_retained=int(good_d.sum()),
                scan_points_above_plane=len(s),scan_points_retained=int(good_s.sum()),accuracy_mm=da,completeness_mm=sa,chamfer_mm=(da+sa)/2)
    ref=compare(actual,basis) if basis else None
    signature=dict(scan=scan,official_evaluator=PIN,mesh_sha=fingerprint,truth=gt_sha,sample=meta,
                   reference_sha=sha(a.reference/"metrics.json") if a.reference else None,
                   code=sha(__file__),kernel_code=sha(dtu_knn_cuda.__file__),ptx_key=engine.key)
    directory=a.out/"checks"/ident(signature)[:16]
    times["total_s"]=perf_counter()-timer
    record=dict(inputs=signature,auxiliary_metrics=actual,official_comparison=ref,timings=times,
                device=engine.torch.cuda.get_device_name(),reference_is_authoritative=True)
    atomic_json(directory/"auxiliary.json",record)
    print("DTU AUXILIARY",directory/"auxiliary.json",actual,ref,times,flush=True)
    if ref and not ref["matches_counts_and_1e_minus_8_mm"]:raise SystemExit(2)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--scan",type=int,required=True)
    for k in ("dataset","out","reference","mesh"):p.add_argument("--"+k,type=Path,required=k in ("dataset","out"))
    a=p.parse_args()
    if a.reference and (a.out.resolve()==a.reference.resolve() or a.reference.resolve() in a.out.resolve().parents):
        p.error("Choose an auxiliary output outside the official result")
    run(a)


if __name__=="__main__":main()
