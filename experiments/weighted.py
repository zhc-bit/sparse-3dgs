"""Spatial and leave-one-source-camera-out evaluation of inverse-depth propagation."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from e1.initialize import _anchors, _affine, _surface, make_surfels
from e1.io import load_npz, read_json, sha, write_json
from .real import arguments, folds, frozen, metrics, save

METHODS = ("spatial_median", "joint_median", "joint_mean")


def estimate(fit, mono, xy, device):
    """Propagate measured inverse-depth residuals to integer xy query pixels."""
    import torch

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    uv = np.rint(fit["anchor_uv"]).astype(int)
    u, v = uv.T
    rho = 1 / fit["anchor_xyz"][:, 2]
    affine = _affine(mono[v, u], rho)
    if affine is None:
        raise ValueError("Anchors do not constrain a positive inverse-depth scale")
    slope, bias = affine
    residual = tensor(rho - (slope * mono[v, u] + bias))
    xy0, prior = tensor(uv), tensor(mono)
    scale = float(np.diff(np.percentile(mono, [5, 95]))[0])
    anchor_prior = prior[v, u]
    result = []
    for chunk in np.array_split(xy, max(1, (len(xy) + 1023) // 1024)):
        x, y = chunk.T
        a = prior[y, x]
        dist, idx = torch.cdist(tensor(chunk), xy0).topk(min(96, len(uv)), largest=False)
        spatial = -.5 * (dist / 16) ** 2
        joint = spatial - .5 * ((anchor_prior[idx] - a[:, None]) / (.08 * scale + 1e-6)) ** 2
        values = residual[idx]
        ordered, perm = values.sort(1)
        cols = []
        for logits in (spatial, joint):
            cdf = logits.softmax(1).gather(1, perm).cumsum(1)
            cols.append(ordered.gather(1, (cdf < .5).sum(1, keepdim=True)).squeeze(1))
        cols.append((joint.softmax(1) * values).sum(1))
        z = 1 / (a[:, None] * slope + bias + torch.stack(cols, 1))
        result.append(z.cpu().numpy())
    pred = np.concatenate(result)
    if not np.isfinite(pred).all() or (pred <= 0).any():
        raise ValueError("Invalid propagated depths")
    return pred


def shared_pixels(train, test):
    """Exclude reference pixels shared across source pairs after pixel rounding."""
    a, b = [np.rint(x).astype(int) for x in (train, test)]
    return np.isin(b[:, 0] + 256 * b[:, 1], a[:, 0] + 256 * a[:, 1])


def spatial(d, src, out, device, digest):
    summary = read_json(src / "summary.json")
    if summary["features_sha256"] != digest:
        raise ValueError("Holdout and frozen feature inputs differ")
    mono = d["mono"].astype(float)
    K, E, m = d["K"], d["w2c"], d["matches"]
    fold = folds(m)
    one = np.ones(mono.shape, np.int32)
    errors = {tag: [] for tag in (*METHODS, "affine", "one", "edge")}
    for k in range(5):
        fit = _anchors(K, E, m[fold != k], one)
        test = load_npz(src / f"holdout_{k}.npz")
        xy = np.rint(test["uv"]).astype(int)
        if not np.all((xy[:, 0] // 32 + 2 * (xy[:, 1] // 32)) % 5 == k):
            raise ValueError(f"Inconsistent holdout assignments for fold {k}")
        test.update(zip(METHODS, estimate(fit, mono, xy, device).T))
        for tag in errors:
            errors[tag].append(1000 * abs(test[tag] - test["gt_proxy"]))
        save(out / f"fold_{k}.npz", **test)
    fit = _anchors(K, E, m, one)
    y, x = np.indices(one.shape)
    full = estimate(fit, mono, np.c_[x.ravel(), y.ravel()], device)
    u, v = np.rint(fit["anchor_uv"]).astype(int).T
    for j, tag in enumerate(METHODS):
        z = full[:, j].reshape(one.shape).astype(float)
        z[v, u] = fit["anchor_xyz"][:, 2]
        save(out / f"{tag}.npz", depth=z, **fit,
             **make_surfels(d["images"][0], K[0], z, one))
    return dict(protocol="5 spatial folds, 32px blocks, 96 neighbors, 16px and .08*(P95-P5)",
                results=metrics(errors))


def crosscam(d, out, device):
    mono = d["mono"].astype(float)
    K, E, m = d["K"], d["w2c"], d["matches"]
    one = np.ones(mono.shape, np.int32)
    errors = {tag: [] for tag in (*METHODS, "affine", "one")}
    unique = {tag: [] for tag in errors}
    if not np.isin(m[:, 0], [1, 2]).all():
        raise ValueError("Unexpected source camera")
    for source in (1, 2):
        fit = _anchors(K, E, m[m[:, 0] != source], one)
        test = _anchors(K, E, m[m[:, 0] == source], one)
        xy = np.rint(test["anchor_uv"]).astype(int)
        gt = test["anchor_xyz"][:, 2]
        x, y = xy.T
        z, _, ab = _surface(mono, one, fit)
        values = dict(zip(METHODS, estimate(fit, mono, xy, device).T))
        values.update(one=z[y, x], affine=1 / (ab[0] * mono[y, x] + ab[1]))
        shared = shared_pixels(fit["anchor_uv"], xy)
        for tag, pred in values.items():
            err = 1000 * abs(pred - gt)
            errors[tag].append(err)
            unique[tag].append(err[~shared])
        save(out / f"test_camera_{source}.npz", uv=xy, gt_proxy=gt, shared=shared, **values)
    return dict(protocol="Hold out source 22 then 28. Primary results exclude shared pixels.",
                results=metrics(unique), all=metrics(errors))


def main(argv=None):
    import torch
    args = arguments(["spatial", "crosscam"], argv)
    torch.set_num_threads(1)
    start = perf_counter()
    d, digest = frozen(args)
    out = args.runs / ("weighted" if args.stage == "spatial" else "crosscam") / args.name
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "spatial":
        result = spatial(d, args.runs / "dtu_e1" / args.name, out, args.device, digest)
    else:
        result = crosscam(d, out, args.device)
    result.update(scan=str(args.scan), gpu=os.getenv("CUDA_VISIBLE_DEVICES"), source=digest,
                  code=sha(Path(__file__)), seconds=perf_counter() - start)
    if torch.device(args.device).type == "cuda":
        result["peak_MiB"] = torch.cuda.max_memory_allocated(args.device) // 2**20
    write_json(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    main()
