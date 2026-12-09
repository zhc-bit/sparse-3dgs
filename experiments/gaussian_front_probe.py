"""Compare final 2DGS camera-25 depths, the tetra mesh and the measured DTU surface."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np

from . import mesh_frame_probe as frame, round2_results as layout, training_frame_probe as training
from .ray_error_decomposition import put, sha, verified_source


GROUPS = ("full_spatial", "full_selected")
PIN = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
CLOUD = "point_cloud/iteration_7000/point_cloud.ply"
TETRA = "tetra_mesh_binary_search_7.ply"


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Artifact digest changed: {path}")
    return path


def save_npz(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, prefix=path.name+".partial-") as f:
        np.savez_compressed(f, **data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def model_config(path):
    node = ast.parse(path.read_text(), mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "Namespace" or node.args:
        raise ValueError("Expected the upstream saved model Namespace")
    return SimpleNamespace(**{v.arg: ast.literal_eval(v.value) for v in node.keywords})


def render(root, repo, scan, group, out):
    if subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("Unexpected MAtCha checkout")
    if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        raise ValueError("Official tracked source is modified")
    sys.path.insert(0, str(repo/"2d-gaussian-splatting"))
    from gaussian_renderer import GaussianModel, render as render_view
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.camera_utils import loadCam, camera_to_JSON
    import torch

    site = root/layout.site(scan)
    model, scene = site/"models"/group, site/"charts"/group
    mr = read(site/"final_meshes"/group/"round2-mesh.json")
    rr = read(model/"round2-refine.json")
    cloud = checked(model/CLOUD, rr["artifacts"][CLOUD])
    if mr["fingerprint"]["cloud"] != rr["artifacts"][CLOUD]:
        raise ValueError("Mesh and render source Gaussian clouds differ")
    cfg = model_config(model/"cfg_args")
    camera_manifest = checked(scene/"cameras.json", rr["fingerprint"]["cameras"])
    mesh_camera = mr["fingerprint"]["cameras"]
    if mesh_camera != sha(camera_manifest):
        raise ValueError("Mesh and render cameras differ")
    native = read(site/"native/round2-sfm.json")
    extr = checked(scene/"sparse/0/images.bin", native["artifacts"]["sparse/0/images.bin"])
    intr = checked(scene/"sparse/0/cameras.bin", native["artifacts"]["sparse/0/cameras.bin"])
    source = dict(scan=scan, group=group, view=25, iteration=7000, implementation=sha(Path(__file__)),
                  renderer=sha(repo/"2d-gaussian-splatting/gaussian_renderer/__init__.py"),
                  official_commit=PIN, cloud=rr["artifacts"][CLOUD], mesh=mr["artifacts"][TETRA],
                  cameras=mesh_camera, trained_cameras=sha(model/"cameras.json"), cfg=sha(model/"cfg_args"),
                  colmap_extrinsics=sha(extr), colmap_intrinsics=sha(intr))
    cameras = read_extrinsics_binary(str(extr))
    cams25 = {k:v for k,v in cameras.items() if int(Path(v.name).stem)==25}
    if len(cams25) != 1:
        raise ValueError("Expected just one COLMAP camera image for original view 25")
    name = Path(next(iter(cams25.values())).name).name
    source["training_rgb"] = sha(checked(scene/cfg.images/name, native["artifacts"]["images/"+name]))
    note, maps = out/"render.json", out/"native.npz"
    if note.exists():
        done = read(note)
        if done["source"] != source:
            raise ValueError("Existing render is from a different run")
        checked(maps, done["maps"])
        return done
    info, = readColmapCameras(cams25, read_intrinsics_binary(str(intr)), str(scene/cfg.images))
    original = [c for c in read(model/"cameras.json") if int(Path(c["img_name"]).stem)==25]
    if len(original)!=1:
        raise ValueError("Training camera 25 is missing or ambiguous")
    live = camera_to_JSON(original[0]["id"], info)
    for k in ("rotation", "position", "fx", "fy", "width", "height"):
        np.testing.assert_allclose(live[k], original[0][k], atol=1e-6, rtol=1e-7)
    cam = loadCam(cfg, original[0]["id"], info, 1.)
    with torch.no_grad():
        pc = GaussianModel(cfg.sh_degree)
        pc.load_ply(str(cloud))
        pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=1., debug=False)
        bg = torch.full((3,), float(cfg.white_background), dtype=torch.float32, device="cuda")
        pkg = render_view(cam, pc, pipe, bg)
        arrays = {name:pkg[k][0].detach().cpu().numpy() for name,k in
                  (("median_m","surf_depth"), ("expected_m","rend_depth"), ("alpha","rend_alpha"))}
    shape = (cam.image_height, cam.image_width)
    if any(a.shape!=shape or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Malformed official render")
    if np.any(arrays["alpha"] < -1.e-5) or np.any(arrays["alpha"] > 1.00001):
        raise ValueError("Alpha is outside its physical range")
    save_npz(maps, arrays)
    result = dict(source=source, maps=sha(maps), camera=live, render_wh=list(shape[::-1]),
                  focal_xy=[float(cam.focal_x),float(cam.focal_y)], mip=bool(pc.use_mip_filter),
                  device=torch.cuda.get_device_name(), n_gaussians=int(pc.get_xyz.shape[0]))
    put(note, result)
    return result


def count(mask):
    return int(np.count_nonzero(mask))


def mean(a):
    return float(np.mean(a)) if len(a) else None


def compare(gt, before, after, region):
    paired = region & np.isfinite(gt) & np.isfinite(before) & np.isfinite(after)
    eb, ea = np.abs(before[paired]-gt[paired]), np.abs(after[paired]-gt[paired])
    d = ea-eb
    return dict(paired=count(paired), before_mae_mm=mean(eb), after_mae_mm=mean(ea),
                delta_mae_mm=mean(d), improved=count(d<0), worsened=count(d>0), equal=count(d==0),
                improved_gt20=count(d < -20), worsened_gt20=count(d > 20))


def classify(gt, mesh, alpha, med, expected, region):
    valid = region & np.isfinite(gt) & (gt>0)
    hit = valid & np.isfinite(mesh)
    front = hit & (mesh < gt-20)
    use = np.isfinite(alpha) & (alpha>=.5) & np.isfinite(med)
    near = med < gt-20
    buckets = dict(alpha_missing=count(front & ~np.isfinite(alpha)),
                   alpha_below_half=count(front & np.isfinite(alpha) & (alpha<.5)),
                   alpha_supported_median_missing=count(front & (alpha>=.5) & ~np.isfinite(med)),
                   gaussian_also_front_same_within20=count(front & use & near & (np.abs(med-mesh)<=20)),
                   gaussian_also_front_different_depth=count(front & use & near & (np.abs(med-mesh)>20)),
                   gaussian_within20_of_gt=count(front & use & (np.abs(med-gt)<=20)),
                   gaussian_behind_gt_gt20=count(front & use & (med>gt+20)))
    if sum(buckets.values()) != count(front):
        raise ValueError("Front partition does not close")
    a = alpha[front & np.isfinite(alpha)]
    return dict(valid_gt=count(valid), mesh_hits=count(hit), mesh_front_gt20=count(front),
                alpha_positive=count(valid & (alpha>0)), alpha_ge_half=count(valid & (alpha>=.5)),
                alpha_ge_95pct=count(valid & (alpha>=.95)), front_bins=buckets,
                front_alpha_p10_p50_p90=np.percentile(a,[10,50,90]).tolist() if len(a) else [],
                gaussian_to_mesh={k:compare(gt,z,mesh,valid & gate) for k,z,gate in
                    (("median_at_alpha_ge_half",med,alpha>=.5),("expected_at_alpha_ge_half",expected,alpha>=.5),
                     ("expected_at_alpha_positive",expected,alpha>0))})


def center_grid(wh, native_wh, uv):
    mapped = (uv+.5)*np.asarray(wh)/np.asarray(native_wh)-.5
    q = np.floor(mapped+.5).astype(int)
    inside = (q>=0).all(1) & (q<wh).all(1)
    return q, inside


def score(root, scan, group, out):
    import cv2
    from . import audit, dtu, matcha_visible
    site = root/layout.site(scan)
    render_note=read(out/"render.json")
    ident = render_note["source"]
    if (ident["scan"], ident["group"], ident["view"]) != (scan,group,25):
        raise ValueError("Wrong render archive")
    stored=checked(out/"native.npz",render_note["maps"])
    frames=site/"metrics/final/visible"
    vr = read(frames/"metrics.json")
    mesh = checked(site/"final_meshes"/group/TETRA, ident["mesh"])
    if vr["meshes"][group]!=ident["mesh"]:
        raise ValueError("Saved first-hit image came from a different mesh")
    with np.load(checked(frames/"first_hits.npz",vr["first_hits_sha"]),allow_pickle=False) as arr:
        archived_mesh=arr[group].astype(float).ravel()*1000.
    pfm,_ = verified_source(root,[f"{b}/data/audit/scan{scan}_25.pfm" for b in ("e2","e2-surface-v2")],vr["gt_sha"])
    if dtu.verify_truth(pfm,scan)!=vr["gt_sha"]:
        raise ValueError("Reference PFM identity differs")
    gt=audit.read_depth(pfm)[0].astype(float).ravel()
    inp=read(site/"input/input.json")
    rows=sorted(inp["views"],key=lambda x:x["filename"])
    i,row=next((i,r) for i,r in enumerate(rows) if r["view"]==25)
    if row["crop"]!=[200,0,1200]:
        raise ValueError("Unexpected crop")
    prep=checked(site/"input/cameras.npz",inp["outputs"]["cameras.npz"])
    with np.load(prep,allow_pickle=False) as f:
        mat=f[f"world_mat_{i}"].astype(np.float32)@f[f"scale_mat_{i}"].astype(np.float32)
    k=cv2.decomposeProjectionMatrix(mat[:3,:4])[0]
    k=k/k[2,2]
    target,native_wh=training.calibrated_target(k,1200,1200)
    cam=render_note["camera"]
    if (cam["width"],cam["height"])!=native_wh:
        raise ValueError("Upstream rectified frame dimensions differ")
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    wh=render_note["render_wh"]
    pix,inside=center_grid(wh,native_wh,training.warp_points(uv,k,target))
    q=np.clip(pix,0,np.asarray(wh)-1)
    # The pinned rasterizer transforms NDC to [(W-1)/2,(H-1)/2]. Depths are camera z.
    directions=np.column_stack([(q-(np.array(wh)-1)/2)/render_note["focal_xy"],np.ones(len(q))])
    directions=directions@np.asarray(cam["rotation"]).T
    origin=np.asarray(cam["position"])
    rays=np.ascontiguousarray(np.column_stack([np.broadcast_to(origin,directions.shape),directions]),
                              dtype=np.float32).reshape(256,256,6)
    same_mesh_m=matcha_visible.render(mesh,rays).reshape(-1).astype(float)
    pose=np.asarray(row["world_to_camera_m"])
    offset=float(pose[2,:3]@origin+pose[2,3])
    factor=directions@pose[2,:3]
    def official_z(z):
        return np.where(inside & np.isfinite(z) & (z>0),(offset+z*factor)*1000.,np.nan)
    matched_mesh=official_z(same_mesh_m)
    with np.load(stored,allow_pickle=False) as f:
        alpha=np.where(inside,f["alpha"][q[:,1],q[:,0]],np.nan)
        med,exp=[official_z(f[n][q[:,1],q[:,0]]) for n in ("median_m","expected_m")]
    # At the reference depth, quantify the distance between sampled raster ray and original PFM ray in crop256.
    z=(gt*.001-offset)/factor
    xyz=origin+directions*z[:,None]
    camxyz=xyz@pose[:3,:3].T+pose[:3,3]
    persp=camxyz@np.asarray(row["K_depth"]).T
    with np.errstate(invalid="ignore",divide="ignore"):
        residual=np.linalg.norm(persp[:,:2]/persp[:,2:3]-uv,axis=1)
    valid=np.isfinite(gt)&(gt>0)
    strict=inside & (residual<=.5) & (np.abs(matched_mesh-archived_mesh)<=5.)
    areas={"all_in_native_frame":classify(gt,archived_mesh,alpha,med,exp,inside),
           "same_raster_ray_mesh":classify(gt,matched_mesh,alpha,med,exp,inside),
           "strict_mesh_agrees_within5_gt_ray_within_half_px":classify(gt,matched_mesh,alpha,med,exp,strict)}
    maps=dict(alpha=alpha,median_mm=med,expected_mm=exp,same_raster_mesh_mm=matched_mesh,
              original_mesh_mm=archived_mesh,gt_mm=gt,in_native_frame=inside,strict=strict,pfm_ray_distance_px=residual)
    save_npz(out/"mapped256.npz",{k:v.reshape(256,256) for k,v in maps.items()})
    result=dict(scan=scan,group=group,view=25,source=ident,render_receipt=sha(out/"render.json"),
                mapped=sha(out/"mapped256.npz"),gt=vr["gt_sha"],original_hits=vr["first_hits_sha"],calibration=sha(prep),
                reference_valid=count(valid),outside_native_frame=count(valid & ~inside),regions=areas,
                pfm_ray_distance_px=frame.quantile(residual[valid & inside]),
                scope="Alpha is total ray opacity. Same-front and near-GT use 20 mm. Low alpha does not identify which layer was transparent.")
    put(out/"score.json",result)
    return result


def paired(out):
    data=[]
    for group in GROUPS:
        base=out/group
        note=read(base/"score.json")
        with np.load(checked(base/"mapped256.npz",note["mapped"]),allow_pickle=False) as f:
            data.append(dict(f))
    a,b=data
    np.testing.assert_equal(a["gt_mm"],b["gt_mm"])
    g=a["gt_mm"]
    mask=(g>0)&np.isfinite(g)&a["in_native_frame"]&b["in_native_frame"]
    def tables(mask):
        # Common support for every method and both arm comparisons within this table.
        mask=mask & (a["alpha"]>=.5) & (b["alpha"]>=.5)
        fields=("median_mm","expected_mm","same_raster_mesh_mm","original_mesh_mm")
        for d in data:
            for k in fields:
                mask &= np.isfinite(d[k])
        delta=np.abs(b["original_mesh_mm"]-g)-np.abs(a["original_mesh_mm"]-g)
        return {name:{k:compare(g,a[k],b[k],subset) for k in fields}
                for name,subset in (("all",mask),("original_mesh_improved_gt100",mask & (delta < -100)),
                                    ("original_mesh_worsened_gt100",mask & (delta > 100)))}
    result=dict(before=GROUPS[0],after=GROUPS[1],reference_valid=count(np.isfinite(g)&(g>0)),
                both_in_native_frame=count(mask),alpha_supported_common=tables(mask),strict=tables(mask&a["strict"]&b["strict"]),
                score_hashes={v:sha(out/v/"score.json") for v in GROUPS})
    put(out/"paired.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("render","score","pair"))
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--repo",type=Path)
    p.add_argument("--scan",required=True,type=int,choices=(55,63))
    p.add_argument("--group",choices=GROUPS)
    args=p.parse_args()
    root=args.run.resolve(strict=True)
    out=root/"metrics/gaussian-front-v1"/f"scan{args.scan}"
    if args.stage=="pair":
        r=paired(out)
        print(json.dumps(dict(path=str(out/"paired.json"),strict=r["strict"]["all"])),flush=True)
        return
    if not args.group or (args.stage=="render" and not args.repo):
        p.error("render needs --group and --repo; score needs --group")
    out=out/args.group
    if args.stage=="render":
        print(json.dumps(render(root,args.repo.resolve(strict=True),args.scan,args.group,out)),flush=True)
    else:
        r=score(root,args.scan,args.group,out)
        print(json.dumps(dict(path=str(out/"score.json"),regions={k:dict(n=v["mesh_front_gt20"],bins=v["front_bins"])
                         for k,v in r["regions"].items()})),flush=True)


if __name__=="__main__":
    main()
