"""Post-export DP-GS diagnostics. Inputs are immutable, one JSON record per stage.

Set Q and GT173 to the pinned queue and truth-helper files. No ground truth is
read. 'mesh' measures the two original exports on CPU. 'source' needs CUDA
and takes the original training lock, or fails immediately if the GPU is busy.
It reads the same trained cloud from a private copy and does not redo TSDF.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch


FILE = Path(__file__).absolute()
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
TRUTH = "9e96f60d28f605adc3f9da34ae90c9bec405ce3a736f99d47ffe8137cff77982"
VIEWS = [22, 25, 28]
CODE = {
    "gaussian_renderer/__init__.py": "972c1ea6eec31033e907f3f3bc38b47732d838efecc3187d5268ce2d8c1633eb",
    "scene/__init__.py": "65dc14670f2150e30147223d42a4b6c8277d762f6c56e2d52deb0f2f458e804a",
    "utils/mesh_utils.py": "8fbf9e7b372cf10328f7b40ca63dd757084a424fe50335e6ee7b63adea82f0fe",
    "submodules/diff-plane-rasterization/cuda_rasterizer/forward.cu":
        "f91ad5f48ee19221207dd9c91ff552d86ed04856953966295612169f15d018a7",
    "submodules/diff-plane-rasterization/diff_plane_rasterization/__init__.py":
        "a41eb7784070a8d124e0bf8111a72198643feea4e08a8a2495c344a2532c6c9a",
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def module(j, key, name, h):
    p = Path(os.environ.get(key, FILE.with_name(name)))
    need(j in p.parents and p.resolve(strict=True) == p and sha(p) == h, p)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(p):
    return json.loads(p.read_bytes())


def namespace(path):
    tree = ast.parse(path.read_text(), mode="eval").body
    need(isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and tree.func.id == "Namespace"
         and not tree.args and all(k.arg for k in tree.keywords), "invalid cfg_args")
    return {k.arg: ast.literal_eval(k.value) for k in tree.keywords}


def verify(j, dp, q, g, mode, n, stage):
    src = g.safe(j / f"data/small_overlap/scan{n}", j)
    base = j / f"out/{mode}/scan{n}"
    receipt = g.safe(base/"complete.json", j)
    s = read(receipt)
    wd = g.safe(Path(s["attempt"]), base)
    need(read(g.safe(wd/"status.json", j)) == s and s["scan"] == n and s["mode"] == mode,
         "run metadata")
    need(s["queue"] == QUEUE and s["commit"] == q.DP_PIN and s["status"] == "exported_unscored"
         and s["monitor"] == (q.MONITOR if mode == "D1" else None), "unexpected source")
    need(s["train"]["rc"] == s["extract"]["rc"] == 0 and s["source"] == q.verify_data(src, n),
         "training or data")
    model = g.safe(wd/"model", j)
    args = q.mesh_options(n, model)
    need(s["extract"]["command"][-len(args):] == args, "extraction options")
    cfg = namespace(g.safe(model/"cfg_args", j))
    need(cfg["source_path"] == str(src) and cfg["model_path"] == str(model) and
         cfg["dataset_name"] == "DTU" and cfg["resolution"] == 2 and cfg["images"] == "images" and
         cfg["sfm_type"] == "mast3r_sfm" and cfg["preload_img"], "author configuration")
    paths = dict(field=model/"point_cloud/iteration_10000/point_cloud.ply",
                 mesh=model/"train/ours_10000/fuse_post.ply", raw=model/"train/ours_10000/fuse.ply",
                 cfg=model/"cfg_args", cameras=src/"cameras.npz")
    hashes = {k:sha(g.safe(p, j)) for k,p in paths.items()}
    for k in ("field", "mesh"):
        need(str(paths[k]) == s[k]["path"] and hashes[k] == s[k]["sha256"], k)
    need(s["mesh"]["bad"] == 0 and s["mesh"]["faces"] > 0, "invalid native mesh")
    req = dict(scan=n, stage=stage, mode=mode, program=sha(FILE), source=s["source"], author=q.DP_PIN,
               receipt=sha(receipt), queue=QUEUE, monitor=s["monitor"], scripts=CODE,
               paths={k:str(p) for k,p in paths.items()}, hashes=hashes, extraction=args,
               field_bad=s["field"]["bad"], field_total=s["field"]["vertices"], views=VIEWS)
    return req, paths, cfg


def mesh_stats(path, scale):
    import numpy as np
    import open3d as o
    mesh = o.io.read_triangle_mesh(str(path))
    v = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    need(len(v) and len(faces) and np.isfinite(v).all(), path)
    need(faces.min() >= 0 and faces.max() < len(v), "invalid indices")
    ids, sizes, areas = mesh.cluster_connected_triangles()
    ids, sizes, areas = np.asarray(ids), np.asarray(sizes), np.asarray(areas)
    need(int(sizes.sum()) == len(faces) and np.isfinite(areas).all(), "components")
    need(np.array_equal(np.bincount(ids), sizes), "component labels")
    areas = areas * scale**2
    order = np.argsort(-sizes, kind="stable")
    row = dict(vertices=len(v), faces=len(faces), clusters=len(sizes), area_mm2=float(areas.sum()),
               max_component_faces=int(sizes.max()), max_component_area_mm2=float(areas.max()),
               top10=[[int(sizes[k]), float(areas[k])] for k in order[:10]],
               tiny_components=int((sizes < 50).sum()), tiny_faces=int(sizes[sizes < 50].sum()))
    return row, sizes, areas


def geometry(paths, scale, n):
    import open3d as o
    raw, sizes, areas = mesh_stats(paths["raw"], scale)
    post, _, _ = mesh_stats(paths["mesh"], scale)
    keep = 4 if n in (37, 55, 63, 97) else 1
    threshold = max(50, int(sorted(sizes)[-keep]))
    selected = sizes >= threshold
    return dict(raw=raw, post=post, requested_clusters=keep, threshold_faces=threshold,
                selected_clusters=int(selected.sum()), selected_faces=int(sizes[selected].sum()),
                selected_area_mm2=float(areas[selected].sum()), open3d=o.__version__,
                retained_area=post["area_mm2"]/raw["area_mm2"],
                retained_faces=post["faces"]/raw["faces"], unit_mm=scale,
                voxel_mm=0.002*scale, sdf_trunc_mm=0.01*scale)


def count(mask):
    return int(mask.sum())


def depth_stats(z, alpha, mask, ztsdf, scale):
    import numpy as np
    need(z.shape == alpha.shape == mask.shape == ztsdf.shape and mask.dtype == np.bool_, "depth shapes")
    ok = np.isfinite(z) & (z > 0)
    hit = np.isfinite(alpha) & (alpha > 0)
    tsdf = np.isfinite(ztsdf) & (ztsdf > 0)
    need(not (tsdf & ~(ok & mask)).any(), "TSDF input violates source support")
    fg = count(mask)
    need(fg > 0, "empty foreground")
    vals = z[ok & mask]
    return dict(pixels=z.size, fg=fg, finite=count(np.isfinite(z)), valid=count(ok),
                depth_valid_rate=count(ok)/z.size, alpha_invalid=count(~np.isfinite(alpha)),
                no_alpha=count(~hit), fg_no_alpha=count(mask & ~hit), fg_alpha_miss_rate=count(mask & ~hit)/fg,
                fg_no_depth=count(mask & ~ok), fg_depth_miss_rate=count(mask & ~ok)/fg,
                valid_after_mask=count(ok & mask), valid_after_trunc=count(tsdf),
                invalid_after_trunc=count(~np.isfinite(ztsdf)), zero=count(z == 0), negative=count(z < 0),
                fg_depth_mm_quantiles=(np.quantile(vals*scale, [0, .05, .5, .95, 1]).tolist() if vals.size else []))


def row_stats(flag, radii, obs, weights, fg):
    import numpy as np
    need(radii.shape == obs.shape == flag.shape and weights.shape == fg.shape, "projection shapes")
    ok = np.isfinite(weights)
    return dict(rows=count(flag), projected=count(flag & (radii > 0)),
                contributing_T_gt_half=count(flag & (obs > 0)),
                events_T_gt_half=int(obs[flag].sum(dtype=np.int64)),
                pixels_with_weight=count(ok & (weights > 0)), fg_pixels_with_weight=count(fg & ok & (weights > 0)),
                weight_sum=float(weights[ok].sum(dtype=np.float64)),
                fg_weight_sum=float(weights[fg & ok].sum(dtype=np.float64)), invalid_weight=count(~ok))


def render_stage(paths, cfg, req, scale, job, out, q):
    import numpy as np
    import open3d as o
    import torch
    from plyfile import PlyData
    from scene import Scene, GaussianModel
    from gaussian_renderer import render
    from utils.mesh_utils import GaussianExtractor, to_cam_open3d
    from diff_plane_rasterization import GaussianRasterizer, _C

    field = PlyData.read(str(paths["field"]))["vertex"].data
    bad = np.zeros(len(field), dtype=bool)
    for col in field.dtype.names:
        bad |= ~np.isfinite(field[col])
    need(count(bad) == req["field_bad"] and len(field) == req["field_total"], "bad rows")
    temp = job/"model"
    copy = temp/"point_cloud/iteration_10000/point_cloud.ply"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(paths["field"], copy)
    need(sha(copy) == req["hashes"]["field"], "cloud copy")
    # Author parser overwrites sfm_type when it reopens a trained model.
    # The model is loaded from the copied 10k snapshot, never initialized again.
    env = dict(cfg, model_path=str(temp), sfm_type="colmap_sfm", dataset_name="DTU")
    data = SimpleNamespace(**env)
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    gaussians = GaussianModel(data.sh_degree)
    scene = Scene(data, gaussians, load_iteration=10000, shuffle=False)
    xyz = np.stack([field[k] for k in "xyz"], axis=1)
    need(np.array_equal(gaussians.get_xyz.detach().cpu().numpy(), xyz, equal_nan=True), "row order")
    cams = scene.getTrainCameras()
    need([int(cam.image_name) for cam in cams] == VIEWS, "source order")
    gaussians.active_sh_degree = 0
    bg = [1, 1, 1] if data.white_background else [0, 0, 0]
    extractor = GaussianExtractor(gaussians, render, pipe, bg_color=bg)
    extractor.viewpoint_stack = cams
    extractor.estimate_bounding_sphere()
    trunc = float(2*extractor.radius)
    need(np.isfinite(trunc) and trunc > 0, "depth_trunc")
    colors = torch.tensor(np.stack((bad, ~bad, np.ones_like(bad)), axis=1), device="cuda", dtype=torch.float32)
    records = []
    forward = GaussianRasterizer.forward
    for cam, calib in zip(cams, to_cam_open3d(cams)):
        i = int(cam.image_name)
        need(cam.mask is not None, "missing source mask")
        shape = (cam.image_height, cam.image_width)
        need(shape == (581, 777), "wrong source grid")
        captured = []
        def capture(self, *args, **kwargs):
            result = forward(self, *args, **kwargs)
            captured.append(result[3][3].cpu().numpy().copy())
            return result
        with patch.object(GaussianRasterizer, "forward", capture):
            native = render(cam, gaussians, pipe, extractor.background)
            # A second pass assigns pure indicator colors, preserving all rows,
            # opacities and their ordering. This yields alpha*T mass per group.
            labels = render(cam, gaussians, pipe, torch.zeros_like(extractor.background),
                            override_color=colors, return_depth_normal=False)
        need(len(captured) == 2, "expected two raster calls")
        def array(t):
            return t.detach().cpu().numpy()
        z = array(native["plane_depth"]).reshape(shape)
        alpha = captured[0].reshape(shape)
        rgb = array(native["render"]).transpose(1, 2, 0)
        fg = array(cam.mask).reshape(shape) >= 0.5
        radii, obs = [array(native[k]).reshape(-1) for k in ("radii", "out_observe")]
        weights = array(labels["render"])
        same = {k: bool(np.array_equal(array(native[k]), array(labels[k]), equal_nan=True))
                for k in ("radii", "out_observe", "plane_depth")}
        same["alpha"] = bool(np.array_equal(alpha, captured[1], equal_nan=True))
        same["mass"] = bool(np.allclose(weights[2], alpha, equal_nan=True, rtol=1e-5, atol=2e-6)
                            and np.allclose(weights[0]+weights[1], alpha, equal_nan=True, rtol=1e-5, atol=2e-6))
        masked = np.where(fg, z, 0).astype(np.float32)
        with np.errstate(invalid="ignore"):
            rgb8 = np.asarray(rgb * 255, order="C", dtype=np.uint8)
        rgbd = o.geometry.RGBDImage.create_from_color_and_depth(
            o.geometry.Image(rgb8), o.geometry.Image(np.ascontiguousarray(masked)),
            depth_scale=1., depth_trunc=trunc, convert_rgb_to_intensity=False)
        ztsdf = np.asarray(rgbd.depth).copy()
        stats = depth_stats(z, alpha, fg, ztsdf, scale)
        stats.update(camera=i, invalid_rgb=count(~np.isfinite(rgb).all(axis=2)), control=same)
        if all(same.values()):
            stats["bad"] = row_stats(bad, radii, obs, weights[0], fg)
            stats["finite"] = row_stats(~bad, radii, obs, weights[1], fg)
        else:
            stats["attribution_error"] = "Color pass changed support or mass; suppress weighted attribution"
        np.savez_compressed(out/f"view{i}.npz", native_depth=z, alpha=alpha, mask=fg, tsdf_input=ztsdf,
                            bad_weight=weights[0], finite_weight=weights[1], radii=radii, observe=obs,
                            bad_rows=bad, K=np.asarray(calib.intrinsic.intrinsic_matrix),
                            E=np.asarray(calib.extrinsic), mm_per_unit=scale, depth_trunc=trunc,
                            attribution_ok=all(same.values()))
        q.save(out/f"view{i}.json", stats)
        records.append(stats)
        print("VIEW", req["scan"], i, stats, flush=True)
        del native, labels
    return dict(views=records, unit_mm=scale, trunc=trunc, trunc_mm=trunc*scale,
                voxel_mm=0.002*scale, renderer=sha(Path(_C.__file__)), open3d=o.__version__,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated())


def one(j, dp, q, g, mode, n, stage):
    import numpy as np
    req, paths, cfg = verify(j, dp, q, g, mode, n, stage)
    root = g.safe(j/f"out/stage/{mode}/{stage}/scan{n}", j)
    root.mkdir(exist_ok=True, parents=True)
    done = g.safe(root/"complete.json", j)
    if done.exists():
        old = read(done)
        need(old["request"] == req, "prior inputs changed")
        wd = g.safe(Path(old["attempt"]), root)
        for k,h in old["files"].items():
            need(sha(g.safe(wd/k, wd)) == h, k)
        print("CACHED_STAGE", mode, stage, n, done, flush=True)
        return
    need(shutil.disk_usage(j).free > 2 << 30, "disk space")
    wd = root/f"attempt-{time.time_ns()}"
    wd.mkdir()
    q.save(wd/"request.json", req)
    start = time.time()
    print("STAGE_START", start, wd, flush=True)
    with np.load(paths["cameras"], allow_pickle=False) as bank:
        mat = bank["scale_mat_0"].astype(np.float32)
        need(all(np.array_equal(mat, bank[f"scale_mat_{i}"].astype(np.float32)) for i in VIEWS), "scale mismatch")
    scale = float(mat[0, 0])
    need(np.isfinite(mat).all() and scale > 0, "bad meter conversion")
    if stage == "mesh":
        report = geometry(paths, scale, n)
    else:
        import torch
        torch.set_num_threads(1)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), tempfile.TemporaryDirectory(dir=j/"tmp", prefix="stage-") as tmp:
            report = render_stage(paths, cfg, req, scale, Path(tmp), wd, q)
        torch.cuda.empty_cache()
    need(req["hashes"] == {k:sha(p) for k,p in paths.items()}, "source modified")
    q.save(wd/"result.json", report)
    files = {p.name:sha(p) for p in wd.iterdir() if p.is_file()}
    q.save(done, dict(request=req, attempt=str(wd), files=files, seconds=time.time()-start, result=report))
    print("STAGE_DONE", mode, stage, n, done, report if stage == "mesh" else report["trunc_mm"], flush=True)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("source", "mesh"))
    p.add_argument("mode", choices=("D0", "D1"))
    p.add_argument("scans", type=int, nargs="*", default=[122, 65, 83, 110, 40])
    a = p.parse_args()
    j = Path(os.environ["J"])
    need(j in FILE.parents and FILE.resolve(strict=True) == FILE, "job path")
    g = module(j, "GT173", "r173_score_truth.py", TRUTH)
    need(g.roots()[1] == j, "root mismatch")
    q = module(j, "Q", "r173_queue.py", QUEUE)
    dp = g.safe(Path(os.environ["DP"]), j)
    need(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dp, text=True).strip() == q.DP_PIN,
         "author checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=dp, check=True)
    for name, h in dict(CODE, **{"render_and_mesh_extract.py": q.MESH}).items():
        need(sha(g.safe(dp/name, j)) == h, name)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      TBB_NUM_THREADS="1", TORCH_HOME=str(j/"cache/torch"), MPLBACKEND="Agg",
                      NUMBA_CACHE_DIR=str(j/"cache/numba"))
    os.chdir(dp)
    sys.path.insert(0, str(dp))
    if a.stage == "mesh":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-1:])
    lockname = "r173.lock" if a.stage == "source" else "dtu-score.lock"
    failed = []
    with g.safe(j/"logs"/lockname, j).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu = None
        if a.stage == "source":
            with g.safe(j/f"logs/gpu-stage-{time.time_ns()}.csv", j).open("x") as log:
                gpu = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,memory.used,utilization.gpu,power.draw",
                                        "--format=csv", "-l", "2"], stdout=log, stderr=subprocess.STDOUT)
        try:
            for n in a.scans:
                try:
                    one(j, dp, q, g, a.mode, n, a.stage)
                except Exception:
                    traceback.print_exc()
                    failed.append(n)
        finally:
            if gpu:
                gpu.terminate()
                gpu.wait()
    if failed:
        raise SystemExit(f"stage failures: {failed}")


if __name__ == "__main__":
    main()
