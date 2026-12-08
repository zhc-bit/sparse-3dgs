"""Use changes of image support to compare two fixed centre-surface candidates.

All resamples are correlated predictions from the input triplet. They never
increase the number of observed cameras. Each group can be recovered separately.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from . import stability, real, regions, gate, weighted
from .dtu import SCANS, HASHES
from .fuse_regions import reproject
from e1.io import load_npz, read_json, write_json, sha


def margins(samples, base, prop):
    # Positive means the new surface is closer. Each source has a veto.
    diff = np.abs(samples-base) - np.abs(samples-prop)
    idx = np.arange(len(diff)) % 4
    if not len(idx) or len(idx) % 4:
        raise ValueError("Require complete source groups")
    separate = np.stack([np.mean(diff[np.isin(idx, group)], axis=0)
                         for group in ((0,1),(2,),(3,))])
    return separate.min(0), separate.mean(0)


def inputs(root, scan):
    d, _, joint, anchor, _ = stability.inputs(root, scan)
    spatial = load_npz(root / f"runs/weighted/scan{scan}/spatial_median.npz")["depth"]
    if not np.array_equal(spatial[anchor], joint[anchor]):
        raise ValueError("Frozen anchors differ")
    return d, spatial, joint, anchor


def directory(root, scan, i, series="context"):
    return root / "runs" / series / f"roi{i:02d}" / f"scan{scan}"


def region(root, scan, i, series="context"):
    import torch
    torch.set_num_threads(1)
    out = directory(root, scan, i, series)
    method = "spatial_median" if series == "context_spatial" else "joint_median"
    src = root / f"runs/regions/roi{i:02d}/dtu_e1/scan{scan}"
    note = read_json(src / "features.json")
    datafile = src / "features.npz"
    if (note["stage"] != "complete" or note["ids"] != real.IDS or int(note["scan"]) != scan
            or note["crop"] != regions.windows()[i] or note["sha256"] != sha(datafile)
            or tuple(note["inputs"]) != HASHES[scan]):
        raise ValueError("Region mismatch")
    d, z0, z1, _ = inputs(root, scan)
    samples = 64
    args = SimpleNamespace(seed=501+i, scan=scan, device="cuda")
    identity = dict(scan=scan, index=i, seed=args.seed, samples=samples, method=method, code=sha(__file__),
                    source=note["sha256"], input_hash=sha(root / f"runs/dtu_e1/scan{scan}/features.npz"),
                    spatial=sha(root / f"runs/weighted/scan{scan}/spatial_median.npz"),
                    joint=sha(root / f"runs/weighted/scan{scan}/joint_median.npz"),
                    weighted=sha(weighted.__file__), draws=sha(stability.__file__))
    with stability.writer(out):
        config = out / "config.json"
        if not config.exists():
            write_json(config, identity)
        if read_json(config) != identity:
            raise ValueError("Source changed")
        cfg = sha(config)
        if (out / "prediction.json").exists():
            stability.verified(out)
            return
        data = load_npz(datafile)
        data["mono"] = data["mono"].astype(float)
        if not np.allclose(data["w2c"],d["w2c"]):
            raise ValueError("Camera mismatch")
        # Predict on all local pixels: do not reinsert dropped anchors.
        blank = np.zeros(z0.shape, bool)
        xy = np.argwhere(~blank)[:, ::-1].copy()
        def draw(j):
            return stability.draw_depth(data, z0, blank, xy, args, j, method=method)
        chunks = []
        for j in range(0,samples,4):
            raw = stability.checkpoint(out / f"group_{j:03d}.npz", cfg, j, 4, draw)
            chunks.extend(reproject(z, d["K"][0], data["K"][0]) for z in raw)
        conservative, avg = margins(np.stack(chunks), z0, z1)
        real.save(out / "prediction.npz", worst=conservative, avg=avg)
        write_json(out / "prediction.json",dict(config_sha=cfg, sha256=sha(out / "prediction.npz")))
        print("sealed",i,scan,flush=True)


def finish(root, scan, count, series="context"):
    data, base, prop, anchor = inputs(root,scan)
    out = root / "runs" / series / f"prefix{count}/scan{scan}"
    out.mkdir(parents=True,exist_ok=True)
    context = []
    for i in range(count):
        src = directory(root, scan, i, series)
        meta = read_json(src / "config.json")
        if meta["index"] != i or meta["scan"] != scan or meta["code"] != sha(__file__):
            raise ValueError("Mixed checkpoint")
        context.append(stability.verified(src))
        if series == "context_spatial":
            # Must compare paired resamples and identical crop/candidate inputs.
            other = directory(root, scan, i)
            reference = read_json(other / "config.json")
            keys = ("index","seed","scan","samples","source","weighted","spatial","joint","input_hash")
            if any(reference[k] != meta[k] for k in keys) or reference.get("method","joint_median") != "joint_median":
                raise ValueError("Resample or candidate mismatch")
            for j in range(0,meta["samples"],4):
                group = f"group_{j:03d}.json"
                if read_json(other / group)["retries"] != read_json(src / group)["retries"]:
                    raise ValueError("Different accepted draws")
            context[-1]["joint_worst"] = stability.verified(other)["worst"]
    eligible = (~anchor) & (base != prop)
    (c0,v0),(c1,v1) = gate.photometric_costs(data,[base,prop],"cuda")
    rgb = gate.decisions(c0,c1,v0&v1)["both"]
    # A fixed 1 mm absolute gain is required in at least 75% of overlapping windows.
    masks = {}
    for key in ("avg","worst"):
        g = np.stack([item[key] for item in context])
        n = np.isfinite(g).sum(0)
        masks[key] = (n>=3) & (4*(g>.001).sum(0)>=3*n) & eligible
    masks.update(rgb=rgb & eligible, joint_test=masks["worst"] & rgb)
    if series == "context_spatial":
        other = np.stack([item["joint_worst"] for item in context])
        ref_n = np.isfinite(other).sum(0)
        ref_mask = (ref_n>=3) & (4*(other>.001).sum(0)>=3*ref_n) & eligible
        masks.update(joint_fit=ref_mask, paired_fit=ref_mask & masks["worst"],
                     paired_rgb=ref_mask & masks["worst"] & rgb)
    path = out / "prediction.npz"
    real.save(path, base=base, prop=prop, eligible=eligible, **masks)
    write_json(out / "frozen.json",dict(scan=scan,count=count,sha=sha(path),code=sha(__file__)))


def score(root,count,series="context"):
    folder = root / "runs" / series / f"prefix{count}"
    scenes = {}
    for scan in SCANS:
        tag = f"scan{scan}"
        src = folder / tag
        path = src / "prediction.npz"
        if read_json(src / "frozen.json") != dict(scan=scan,count=count,sha=sha(path),code=sha(__file__)):
            raise ValueError("Missing predictions")
        data = load_npz(path)
        truth = load_npz(root / "runs/audit_gt" / tag / "errors.npz")
        xy = (truth["y"], truth["x"])
        a, b = [np.abs(data[k][xy]*1000-truth["gt"]) for k in ("base","prop")]
        if not np.allclose(a, truth["spatial_median"]) or not np.allclose(b, truth["joint_median"]):
            raise ValueError("Reference mismatch")
        valid = data["eligible"][xy]
        def stats(mask):
            if np.any(mask & ~valid):
                raise ValueError("Updated a protected pixel")
            # Exact expectation over uniform subsets of the same size.
            cov = float(mask.sum()/valid.sum())
            e = np.where(mask,b,a)
            random = a.mean()+cov*(b[valid]-a[valid]).sum()/len(a)
            return dict(mae_mm=float(e.mean()),random_mm=float(random),fraction=cov,
                        damage5=float((e-a>5).mean()), improve5=float((a-e>5).mean()),
                        within10=float((e<=10).mean()))
        rows = dict(spatial=stats(np.zeros_like(valid)), joint=stats(valid))
        for key in sorted(set(data) - {"base","prop","eligible"}):
            rows[key] = stats(data[key][xy])
        scenes[tag] = rows
        print(tag,{k:round(r["mae_mm"],4) for k,r in rows.items()})
    macro = {k:{col:float(np.mean([r[k][col] for r in scenes.values()])) for col in v}
             for k,v in rows.items()}
    write_json(folder / "summary.json",dict(scenes=scenes,macro=macro,count=count))
    for k,v in macro.items():
        print(k, *(round(v[c],6) for c in ("mae_mm","random_mm","fraction","damage5","improve5")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["region","finish","score"])
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--scan",type=int,choices=SCANS)
    p.add_argument("--index",type=int,choices=range(27))
    p.add_argument("--count",type=int,choices=(9,18,27))
    p.add_argument("--series",choices=["context","context_spatial"],default="context")
    a = p.parse_args()
    if a.stage == "region" and a.scan and a.index is not None:
        region(a.root,a.scan,a.index,a.series)
    elif a.stage == "finish" and a.count:
        for scan in SCANS:
            finish(a.root,scan,a.count,a.series)
    elif a.stage == "score" and a.count:
        score(a.root,a.count,a.series)
    else:
        p.error("region requires --index and --scan, other stages require --count")
