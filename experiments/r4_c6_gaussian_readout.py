"""Score frozen Gaussian median depth in calibrated held-out DTU views."""

import argparse
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from . import real_anchor_surface as surface
from .gaussian_front_probe import model_config
from .heldout_mesh_first_hit import HELD, SIZE, camera, pfm_source
from .r4_a1_first_hit import pool_views, score_view


PIN = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
ALPHA_MIN = 0.5


def projection(k, width, height, near=0.01, far=100.0):
    """Map DTU pixel centers to the 2DGS rasterizer's pixel-center NDC."""
    np.testing.assert_allclose(k[2], [0, 0, 1], atol=1e-7)
    p = np.zeros((4, 4), dtype=np.float64)
    p[0, :3] = 2 * k[0] / width
    p[1, :3] = 2 * k[1] / height
    p[0, 2] += 1 / width - 1
    p[1, 2] += 1 / height - 1
    p[2, 2] = far / (far - near)
    p[2, 3] = -far * near / (far - near)
    p[3, 2] = 1
    return p


def calibrated_camera(cal, torch, width=SIZE, height=SIZE):
    from scene.cameras import MiniCam

    k, w2c = cal["K"], cal["w2c"]
    p = projection(k, width, height)
    view = torch.as_tensor(w2c.T, device="cuda", dtype=torch.float32).contiguous()
    full = torch.as_tensor((p @ w2c).T, device="cuda", dtype=torch.float32).contiguous()
    fovx, fovy = 2 * np.arctan([width / (2 * k[0, 0]), height / (2 * k[1, 1])])
    cam = MiniCam(width, height, float(fovy), float(fovx), .01, 100., view, full)
    cam.focal_x, cam.focal_y = float(k[0, 0]), float(k[1, 1])
    return cam


def raster_self_check(torch):
    from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    def tensor(data):
        return torch.as_tensor(data, device="cuda", dtype=torch.float32)

    # Shift the principal point; a centered-projection error must be observable.
    k = np.array([[51., 0., 17.], [0., 49., 9.], [0., 0., 1.]])
    width, height = 44, 32
    cam = calibrated_camera(dict(K=k, w2c=np.eye(4)), torch, width, height)
    settings = GaussianRasterizationSettings(
        image_height=height, image_width=width,
        tanfovx=width / (2 * k[0, 0]), tanfovy=height / (2 * k[1, 1]),
        bg=tensor([0., 0., 0.]), scale_modifier=1., viewmatrix=cam.world_view_transform,
        projmatrix=cam.full_proj_transform, sh_degree=0, campos=cam.camera_center,
        prefiltered=False, debug=False,
    )
    raster = GaussianRasterizer(raster_settings=settings)
    _, _, allmap = raster(
        means3D=tensor([[0., 0., 1.2]]), means2D=tensor([[0., 0., 0.]]),
        colors_precomp=tensor([[1., 1., 1.]]), opacities=tensor([[0.96]]),
        scales=tensor([[.034, .041]]), rotations=tensor([[1., 0., 0., 0.]]),
    )
    alpha, median = allmap[1], allmap[5]
    iy, ix = np.unravel_index(int(alpha.argmax().item()), tuple(alpha.shape))
    depth = float(median[iy, ix])
    if (ix, iy) != (17, 9) or float(alpha[iy, ix]) < ALPHA_MIN or abs(depth - 1.2) > 2e-4:
        raise ValueError(f"GPU calibration check failed: pixel {(ix, iy)}, optical z {depth}")
    return {"peak_pixel": [int(ix), int(iy)], "optical_z_m": depth}


def run(args):
    repo = args.repo.resolve(strict=True)
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN or subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("Expected the clean pinned MAtCha renderer")
    sys.path.insert(0, str(repo / "2d-gaussian-splatting"))
    from gaussian_renderer import GaussianModel, render
    import torch

    before, after = args.before, args.after
    clouds = [before / "point_cloud/iteration_7000/point_cloud.ply",
              after / "point_cloud/iteration_7500/point_cloud.ply"]
    config = [model_config(folder / "cfg_args") for folder in (before, after)]
    cameras = args.assets / "data" / f"scan{args.scan}" / "cameras.npz"
    identity = dict(scan=args.scan, views=list(HELD), renderer_commit=PIN,
                    source_sha256=surface.sha(Path(__file__)), camera_sha256=surface.sha(cameras),
                    cloud_sha256=[surface.sha(f) for f in clouds],
                    cfg_sha256=[surface.sha(folder / "cfg_args") for folder in (before, after)])
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = args.out / "gaussian-first-hit.json"
    if receipt.exists():
        if surface.read(receipt)["inputs"] != identity:
            raise ValueError("Output already contains a different Gaussian comparison")
        return
    views = []
    maps = {}
    pipe = SimpleNamespace(compute_cov3D_python=False, convert_SHs_python=False, depth_ratio=1., debug=False)
    with torch.no_grad():
        calibration_test = raster_self_check(torch)
        models = [GaussianModel(cfg.sh_degree) for cfg in config]
        for model, cloud in zip(models, clouds):
            model.load_ply(str(cloud))
        for vid in HELD:
            cam = calibrated_camera(camera(cameras, args.scan, vid), torch)
            gt, digest = pfm_source(args.assets, args.truth, args.scan, vid)
            depths = []
            for name, cfg, model in zip(("before", "after"), config, models):
                bg = torch.full((3,), float(cfg.white_background), dtype=torch.float32, device="cuda")
                outputs = render(cam, model, pipe, bg)
                alpha = outputs["rend_alpha"][0].cpu().numpy()
                depth = outputs["surf_depth"][0].cpu().numpy()
                depths.append(np.where((alpha >= ALPHA_MIN) & (depth > 0), depth * 1000, np.nan))
                maps[f"view{vid}_{name}_alpha"] = alpha
                maps[f"view{vid}_{name}_depth_mm"] = depths[-1]
            views.append(dict(view=vid, pfm_sha256=digest, metrics=score_view(gt, *depths)))
    surface.npz_atomic(args.out / "gaussian-first-hit.npz", **maps)
    surface.put(receipt, dict(inputs=identity, calibration_test=calibration_test,
                              depth_meaning="2DGS median optical depth, alpha >= 0.5",
                              views=views, held_out=pool_views([v["metrics"] for v in views])))
    print(f"scan{args.scan}: verified four Gaussian holdout renders", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", choices=(24, 37, 40, 106), type=int, required=True)
    for name in ("repo", "assets", "truth", "before", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

