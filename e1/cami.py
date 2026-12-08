"""Offline CamI2V inference. The only inputs are one RGB view and a camera command."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .preflight import SHA256, hash_file, version

COMMIT = "c5d7b2fcdeb89a1ce9a0ef376909d9539b95639f"
CONFIG = "configs/inference/003_cami2v_256x256.yaml"
# Also works with source archives. The hashes cover the calibration interface only.
SOURCES = {
    CONFIG: "089a12a7396f29787582d2a42f8949dda030b709781246800dc8a5d9eb7d1922",
    "CameraControl/CamI2V/cami2v.py": "7237aa051ae6534b359e5aba1dbbf363647f4dc6dfae7a9fc6e022e7c337c689",
    "CameraControl/base/base.py": "f0d7661fc6529eda566c7c75b66542e615e6cc0a09406b5811a816c36cc7061f",
    "CameraControl/CamI2V/epipolar.py": "0941397c14c3e8943c43802fbcca826233f2682811e4758cbab662c9ad3c9c8d",
}
PROMPT = "A static scene with fixed lighting. Only the camera moves."
PARAMS = dict(ddim_steps=25, ddim_eta=1.0, unconditional_guidance_scale=7.5,
              timestep_spacing="uniform_trailing", guidance_rescale=0.7,
              camera_cfg=1.0, camera_cfg_scheduler="constant",
              enable_camera_condition=True, negative_prompt="", sampled_img_num=1)


def _validate(reference, K, w2c, seed, scale):
    ref = np.asarray(reference)
    K, w2c = np.asarray(K, dtype=np.float64), np.asarray(w2c, dtype=np.float64)
    if ref.shape != (256, 256, 3) or ref.dtype != np.uint8:
        raise ValueError("reference must be pre-calibrated 256x256 RGB uint8")
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose(K[[0, 1], [1, 0]], 0)):
        raise ValueError("expected a finite, zero-skew 3x3 pinhole K with positive focal lengths")
    if (w2c.shape != (16, 4, 4) or not np.isfinite(w2c).all()
            or not np.allclose(w2c[:, 3], [0, 0, 0, 1]) or not np.allclose(w2c[0], np.eye(4), atol=1e-6)):
        raise ValueError("expected 16 homogeneous w2c poses in the first camera frame, first pose I")
    r = w2c[:, :3, :3]
    if not (np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            and np.allclose(np.linalg.det(r), 1, atol=1e-5)):
        raise ValueError("rotations must belong to SO(3)")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("model_scale must be finite and positive")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2**32-1:
        raise ValueError("seed must be a uint32-compatible integer")
    return np.ascontiguousarray(ref), K, w2c


def _verify(repo, checkpoint, meta):
    if (repo / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        meta["upstream_git_head"] = head
        if head != COMMIT:
            raise ValueError("CamI2V checkout must be at " + COMMIT)
        subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"], check=True)
    for name, expected in SOURCES.items():
        raw = (repo / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"unexpected pinned source/config: {name}")
    meta["source_checks"] = SOURCES
    meta["checkpoint_sha256"] = hash_file(checkpoint)
    if meta["checkpoint_sha256"] != SHA256:
        raise ValueError("expected the official 256_cami2v.pt checkpoint, digest mismatch")


def _batch(torch, ref, K, w2c, device):
    image = torch.tensor(ref, device=device, dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1
    return {
        "video": image[None, :, None].repeat(1, 1, 16, 1, 1),
        "caption": [PROMPT], "video_path": [""],
        "fps": torch.tensor([29.0], device=device),
        "frame_stride": torch.tensor([1], device=device),
        "RT": torch.tensor(w2c[None], device=device, dtype=torch.float32),
        "camera_intrinsics": torch.tensor(K, device=device, dtype=torch.float32)[None, None].repeat(1, 16, 1, 1),
        "cond_frame_index": torch.zeros(1, dtype=torch.long, device=device),
    }


def _align_ray_centres(model):
    # The pinned upstream ray grid samples i+0.5. Epipolar pix2coord uses
    # (i+0.5)*downsample-0.5. Feed OpenCV K to epipolar and shift only ray K.
    upstream = model.ray_condition

    def aligned(K, *args, **kwargs):
        ray_K = K.clone()
        ray_K[..., :2, 2] += 0.5
        return upstream(ray_K, *args, **kwargs)

    model.ray_condition = aligned


def _sample(torch, model, batch, scale, output):
    result = model.log_images(batch, cond_frame_index=batch["cond_frame_index"].clone(),
                              trace_scale_factor=scale, result_dir=str(output), **PARAMS)
    x = result["samples"]
    if tuple(x.shape) != (1, 3, 16, 256, 256) or not torch.isfinite(x).all().item():
        raise ValueError("invalid CamI2V sample shape or nonfinite pixels")
    frames = x[0].permute(1, 2, 3, 0).float().clamp(-1, 1)
    return ((frames + 1) * 127.5).round().to(torch.uint8).cpu().numpy()


def _infer(repo, checkpoint, ref, K, w2c, seed, scale, output, meta):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CamI2V requires a visible GPU with a CUDA PyTorch build")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    meta.update(gpu=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                versions={name: version(name) for name in ("torch", "torchvision", "xformers",
                          "pytorch-lightning", "open-clip-torch", "diffusers", "transformers")})
    sys.path.insert(0, str(repo))
    try:
        from omegaconf import OmegaConf
        from pytorch_lightning import seed_everything
        from utils.utils import instantiate_from_config

        start = time.perf_counter()
        cfg = OmegaConf.load(repo / CONFIG)
        model = instantiate_from_config(cfg.model).half().eval().requires_grad_(False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for name in ("module", "state_dict"):
            if name in state:
                state = state[name]
                break
        state = {key.replace("framestride_embed", "fps_embedding"): value
                 for key, value in state.items()}
        model.load_state_dict(state, strict=True)
        del state
        model.uncond_type = "negative_prompt"
        _align_ray_centres(model)
        model.to(device)
        torch.cuda.synchronize(device)
        meta["load_seconds"] = time.perf_counter() - start
        seed_everything(int(seed))
        batch = _batch(torch, ref, K, w2c, device)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            frames = _sample(torch, model, batch, scale, output)
        torch.cuda.synchronize(device)
        meta["sample_seconds"] = time.perf_counter() - start
        return frames
    finally:
        sys.path.remove(str(repo))
        meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        meta["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)


def _record(output, meta):
    temp = output / "generation.tmp"
    temp.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(output / "generation.json")


def generate(reference, K, w2c, *, repo, checkpoint, seed, model_scale, output):
    """Generate one clip on logical cuda:0. Use separate processes for different GPUs."""
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"refusing to mix attempts in {out}")
    start = time.perf_counter()
    meta = {"status": "running", "started": datetime.now(timezone.utc).isoformat(),
            "upstream_commit_expected": COMMIT, "prompt": PROMPT, "sampler": PARAMS,
            "frame_stride": 1, "condition_frame": 0, "dtype": "float16",
            "command_is_not_observed_pose": True}
    _record(out, meta)
    try:
        ref, K, w2c = _validate(reference, K, w2c, seed, model_scale)
        meta.update(seed=int(seed), model_units_per_metre=float(model_scale),
                    reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                    K_opencv=K.tolist(), ray_principal_point=(K[:2, 2]+0.5).tolist(),
                    command_w2c_metres=w2c.tolist())
        repo = Path(repo).resolve()
        checkpoint = Path(checkpoint).resolve()
        _verify(repo, checkpoint, meta)
        _record(out, meta)
        frames = _infer(repo, checkpoint, ref, K, w2c, int(seed), float(model_scale), out, meta)
        folder = out / "frames"
        folder.mkdir()
        for i, frame in enumerate(frames):
            Image.fromarray(frame).save(folder / f"{i:03d}.png")
        meta.update(status="complete", frames_sha256=hashlib.sha256(frames.tobytes()).hexdigest())
        return frames
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        gc.collect()
        meta["total_seconds"] = time.perf_counter() - start
        meta["finished"] = datetime.now(timezone.utc).isoformat()
        _record(out, meta)
