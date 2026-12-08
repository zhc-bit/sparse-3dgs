"""Server-only adapters. All code and weights must already exist locally."""
from pathlib import Path
import argparse
import subprocess
import sys
from time import perf_counter

import numpy as np


def _paths(mast_repo, mast_weights, da_repo, da_weights):
    ma, mw, da, dw = [Path(p).expanduser().resolve(strict=True)
                      for p in (mast_repo, mast_weights, da_repo, da_weights)]
    for f in (ma / "mast3r/model.py", ma / "dust3r/dust3r/inference.py",
              ma / "dust3r/croco/models/croco.py", da / "depth_anything_v2/dpt.py", mw, dw):
        if not f.is_file():
            raise FileNotFoundError(f"Missing server asset or submodule: {f}")
    return ma, mw, da, dw


def _matches(images, weights, device):
    import torch
    from mast3r.model import AsymmetricMASt3R
    from mast3r.fast_nn import fast_reciprocal_NNs
    from dust3r.inference import inference

    # Using the square working frame directly prevents an unrecorded second
    # centre crop. Map descriptor coordinates back through the half-pixel resize.
    net = AsymmetricMASt3R.from_pretrained(str(weights)).to(device).eval()
    batch = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float()
    batch = torch.nn.functional.interpolate(batch, size=(512, 512), mode="bicubic",
                                             align_corners=False, antialias=True)
    batch = batch.clamp_(0., 255.).div_(127.5).sub_(1.)
    views = [dict(img=batch[i:i + 1], true_shape=np.array([[512, 512]], dtype=np.int32),
                  idx=i, instance=str(i)) for i in range(3)]
    rows = []
    for source in (1, 2):
        result = inference([(views[0], views[source])], net, device, batch_size=1, verbose=False)
        a, b = (result[f"pred{i}"]["desc"].squeeze(0).detach() for i in (1, 2))
        p, q = fast_reciprocal_NNs(a, b, subsample_or_initxy1=8, device=device,
                                   dist="dot", block_size=4096)
        xy = np.column_stack((p, q)).astype(np.float64)
        xy = xy[((xy >= 3) & (xy < 509)).all(1)]
        xy = (xy + .5) * .5 - .5
        rows.append(np.column_stack((np.full(len(xy), source), xy)))
    return np.concatenate(rows)


def _mono(image, weights, device):
    import cv2
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2

    # The explicitly selected relative-depth ViT-S checkpoint is small enough
    # to keep separate from video inference and has a fixed architecture.
    net = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    net.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True),
                        strict=True)
    net.to(device).eval()
    # Match V2's 518px cubic square transform without its implicit CUDA:0 choice.
    rgb = cv2.resize(image.astype(np.float32) / 255., (518, 518),
                     interpolation=cv2.INTER_CUBIC)
    normalized = (rgb - [.485, .456, .406]) / [.229, .224, .225]
    x = torch.from_numpy(normalized.astype(np.float32)).permute(2, 0, 1)[None].to(device)
    pred = torch.nn.functional.interpolate(net(x)[:, None], image.shape[:2],
                                            mode="bilinear", align_corners=True)
    return pred[0, 0].cpu().numpy()


def extract(images, *, mast_repo, mast_weights, da_repo, da_weights, device="cuda"):
    """Return calibrated-image match rows and the reference's relative inverse depth.

    Only use trusted, independently verified checkpoints. The upstream MASt3R
    .pth loader deserializes Python objects. No hub ID or remote URL is accepted.
    """
    if images.shape != (3, 256, 256, 3) or images.dtype != np.uint8:
        raise ValueError("feature extraction requires three 256x256 RGB uint8 frames")
    ma, mw, da, dw = _paths(mast_repo, mast_weights, da_repo, da_weights)
    import torch
    original = sys.path[:]
    try:
        sys.path[:0] = [str(ma), str(da)]
        with torch.no_grad():
            matches = _matches(images, mw, device)
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
            mono = _mono(images[0], dw, device)
    finally:
        sys.path[:] = original
    if not np.isfinite(mono).all() or not np.isfinite(matches).all():
        raise RuntimeError("non-finite feature observations")
    return matches, mono


def _revision(repo):
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    from .io import sha, validate, write_json

    p = argparse.ArgumentParser(description="Extract offline MASt3R and DA V2 features on the server.")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    for key in ("mast-repo", "mast-weights", "da-repo", "da-weights"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    out = args.output
    if out.suffix != ".npz":
        p.error("output must end in .npz")
    note = out.with_suffix(".features.json")
    if out.exists() or note.exists():
        raise FileExistsError(f"choose a fresh output path for {out} and its metadata")
    keys = ("images", "K", "w2c", "weak", "labels", "hidden_box")
    with np.load(args.input, allow_pickle=False) as f:
        data = {k: f[k] for k in keys}
    validate(data)
    ma, mw, da, dw = _paths(args.mast_repo, args.mast_weights, args.da_repo, args.da_weights)
    info = dict(kind="MASt3R_DA_V2_vits", input_sha256=sha(args.input),
                mast_revision=_revision(ma), dust_revision=_revision(ma / "dust3r"),
                croco_revision=_revision(ma / "dust3r/croco"), da_revision=_revision(da),
                mast_sha256=sha(mw), da_sha256=sha(dw), device=args.device)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    write_json(note, dict(info, state="started"))
    try:
        matches, mono = extract(data["images"], mast_repo=ma, mast_weights=mw,
                                da_repo=da, da_weights=dw, device=args.device)
        info["extraction_wall_s"] = perf_counter() - start
        with out.open("xb") as f:
            np.savez_compressed(f, **data, matches=matches, mono=mono)
        write_json(note, dict(info, state="complete", num_matches=len(matches), sha256=sha(out)))
    except Exception as exc:
        write_json(note, dict(info, state="failed", error=type(exc).__name__))
        raise
    print(f"{len(matches)} matches. Wrote {out} and {note}")


if __name__ == "__main__":
    main()
