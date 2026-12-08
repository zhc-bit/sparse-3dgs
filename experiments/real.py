"""DTU three-view features and spatial holdout. Run with python -m experiments.real."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from e1.features import _revision, extract
from e1.initialize import _anchors, _surface, initialize
from e1.io import load_npz, read_json, sha, write_json

IDS = [25, 22, 28]


def arguments(stages, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--root", type=Path, required=True, help="Task with data, models and runs")
    parser.add_argument("--runs", type=Path, help="Separate replay output tree, defaults to ROOT/runs")
    parser.add_argument("--scan", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.root = args.root.resolve(strict=True)
    args.runs = (args.runs or args.root / "runs").resolve()
    args.name = f"scan{args.scan}"
    return args


def save(path, **arrays):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def frozen(args):
    folder = args.runs / "dtu_e1" / args.name
    if not (folder / "features.json").exists():
        folder = args.root / "runs/dtu_e1" / args.name
    note = read_json(folder / "features.json")
    f = folder / "features.npz"
    if (note.get("stage") != "complete" or note["ids"] != IDS
            or int(note["scan"]) != args.scan or note["sha256"] != sha(f)):
        raise ValueError(f"Missing or inconsistent frozen features at {folder}")
    return load_npz(f), note["sha256"]


def features(args, folder, *, crop=None):
    import torch
    from e1.prepare import _read, _roi, _calibration, _resize, _reprojection

    saved, note = folder / "features.npz", folder / "features.json"
    if saved.exists():
        if read_json(note).get("crop") != crop:
            raise ValueError("Refusing to mix crops in an existing result folder")
        _, digest = frozen(args)
        print("Verified existing features", digest)
        return
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(23)
    np.random.seed(23)
    data = args.root / "data" / args.name
    assets = args.root / "external"
    models = args.root / "models"
    ma, da = assets / "mast3r", assets / "DA"
    mw = models / "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
    dw = models / "depth_anything_v2_vits.pth"
    weights = {mw: "e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2",
               dw: "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"}
    for file, expected in weights.items():
        if sha(file) != expected:
            raise ValueError(f"Checkpoint mismatch at {file}")
    cameras = data / "cameras.npz"
    source = {i: data / "image" / f"{i:06d}.png" for i in IDS}
    meta = dict(scan=str(args.scan), ids=IDS, stage="calibration", seed=23, crop=crop,
                gpu=os.getenv("CUDA_VISIBLE_DEVICES"), torch=torch.__version__,
                camera_unit_m=.001, ma=_revision(ma), da=_revision(da),
                dust=_revision(ma / "dust3r"), croco=_revision(ma / "dust3r/croco"),
                inputs=[sha(cameras)] + [sha(source[i]) for i in sorted(IDS)],
                weights={p.name: h for p, h in weights.items()}, script=sha(__file__))
    write_json(note, meta)
    rgb, intrinsics, extrinsics, errors = [], [], [], []
    with np.load(cameras, allow_pickle=False) as cams:
        for i in IDS:
            image = _read(source[i], 3)
            view = dict(camera_id=i, size=[1600, 1200])
            if crop is not None:
                view["crop"] = crop
            roi, transform = _roi(view, image.shape)
            K, E, P, _ = _calibration(view, cams)
            E[:3, 3] *= .001
            if not extrinsics:
                ref = E.copy()
            relative = E @ np.linalg.inv(ref)
            errors.append(_reprojection(P, transform, transform @ K, ref, relative, .001))
            rgb.append(_resize(image, roi))
            intrinsics.append(transform @ K)
            extrinsics.append(relative)
    images = np.stack(rgb)
    write_json(note, dict(meta, stage="extracting", roundtrip_px=errors))
    matches, mono = extract(images, mast_repo=ma, mast_weights=mw, da_repo=da,
                            da_weights=dw, device=args.device)
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize(args.device)
        meta["peak_MiB"] = torch.cuda.max_memory_allocated(args.device) // 2**20
    save(saved, images=images, K=np.stack(intrinsics), w2c=np.stack(extrinsics),
         matches=matches, mono=mono)
    write_json(note, dict(meta, stage="complete", count=len(matches), roundtrip_px=errors,
                          sha256=sha(saved), seconds=perf_counter() - start))


def folds(matches):
    u, v = np.rint(matches[:, 1:3]).astype(int).T
    return (u // 32 + 2 * (v // 32)) % 5


def charts(mono):
    import cv2
    yy, xx = np.indices(mono.shape)
    tiles = 1 + xx // 32 + 8 * (yy // 32)
    low, high = np.percentile(mono, [5, 95])
    scaled = (mono - low) / max(high - low, 1e-8)
    cuts = cv2.morphologyEx(scaled, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) > .08
    if cuts.all():
        raise ValueError("No smooth chart support")
    _, labels = cv2.connectedComponents((~cuts).astype("uint8"), connectivity=4)
    # Attach boundary pixels to their nearest non-boundary component.
    idx = cv2.distanceTransformWithLabels(cuts.astype("uint8"), cv2.DIST_L2, 5,
                                          labelType=cv2.DIST_LABEL_PIXEL)[1]
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx[~cuts]] = labels[~cuts]
    return dict(one=np.ones(mono.shape, np.int32), tile32=tiles.astype(np.int32), edge=lut[idx])


def metrics(errors):
    values = {tag: np.concatenate(parts) for tag, parts in errors.items()}
    common = np.isfinite(np.stack(list(values.values()))).all(0)
    if not common.any():
        raise ValueError("No common finite holdout samples")
    result = {}
    for tag, raw in values.items():
        x = raw[common]
        result[tag] = dict(n=len(raw), paired=len(x), coverage=float(np.isfinite(raw).mean()),
                           med_mm=float(np.median(x)), mae_mm=float(x.mean()),
                           p90_mm=float(np.percentile(x, 90)), within10=float(np.mean(x <= 10)))
    return result


def holdout(args, folder):
    d, digest = frozen(args)
    K, E, m = d["K"], d["w2c"], d["matches"]
    mono = d["mono"].astype(float)
    layers = charts(mono)
    fold = folds(m)
    errors, progress = {}, []
    for k in range(5):
        fit = _anchors(K, E, m[fold != k], layers["one"])
        test = _anchors(K, E, m[fold == k], layers["one"])
        x, y = np.rint(test["anchor_uv"]).astype(int).T
        gt = test["anchor_xyz"][:, 2]
        if not len(gt):
            raise ValueError(f"No held-out anchor in fold {k}")
        predictions = {}
        for tag, labels in layers.items():
            depth, _, ab = _surface(mono, labels, fit)
            predictions[tag] = depth[y, x]
            if tag == "one":
                inv = ab[0] * mono[y, x] + ab[1]
                predictions["affine"] = np.where(inv > 1e-9, 1 / np.maximum(inv, 1e-9), np.nan)
        for tag, z in predictions.items():
            err = 1000 * np.abs(z - gt)
            errors.setdefault(tag, []).append(err)
            valid = np.isfinite(z) & (z > 0)
            progress.append(dict(fold=k, method=tag, n=len(gt), valid=int(valid.sum()),
                                 fit=len(fit["anchor_uv"]),
                                 mm=float(np.median(err[valid])) if valid.any() else None))
        save(folder / f"holdout_{k}.npz", uv=test["anchor_uv"], gt_proxy=gt, **predictions)
        write_json(folder / "holdout.progress.json", progress)
    full = initialize(**d, labels=layers["edge"])
    save(folder / "initial.npz", **full, labels=layers["edge"])
    summary = dict(scan=str(args.scan), features_sha256=digest, script=sha(__file__),
                   protocol="5 spatial folds, 32px blocks, held-out match depth proxies",
                   anchors=len(full["anchor_uv"]), conflicts=len(full["ambiguous_uv"]),
                   surfels=len(full["surfel_xyz"]), charts=int(layers["edge"].max()),
                   initial_sha256=sha(folder / "initial.npz"), results=metrics(errors))
    write_json(folder / "summary.json", summary)
    print(summary)


def main(argv=None):
    args = arguments(["features", "holdout"], argv)
    folder = args.runs / "dtu_e1" / args.name
    folder.mkdir(exist_ok=True, parents=True)
    if args.stage == "features":
        features(args, folder)
    else:
        holdout(args, folder)


if __name__ == "__main__":
    main()
