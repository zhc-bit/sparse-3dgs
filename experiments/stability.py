"""Estimate update stability from sparse views, then audit frozen predictions separately.

Use one predict process per scan. Each complete group is reusable after preemption.
The score command requires all requested scans, including difficult scenes.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from e1 import initialize
from e1.io import load_npz, read_json, sha, write_json
from . import real, weighted


@contextmanager
def writer(folder):
    """Use an advisory lock released by the operating system at process exit."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def inputs(root, scan):
    """Load the measured matches and frozen proposal. Fit one chart to all anchors."""
    folder = root / "runs"
    name = f"scan{scan}"
    d, digest = real.frozen(argparse.Namespace(root=root, runs=folder, name=name, scan=scan))
    proposal = folder / "weighted" / name / "joint_median.npz"
    if read_json(proposal.with_name("summary.json"))["source"] != digest:
        raise ValueError("Proposal and frozen features come from different runs")
    prop = load_npz(proposal)["depth"].astype(float)
    mono = d["mono"].astype(float)
    one = np.ones(mono.shape, np.int32)
    full = initialize._anchors(d["K"], d["w2c"], d["matches"], one)
    base, _, _ = initialize._surface(mono, one, full)
    if prop.shape != mono.shape or not np.isfinite([prop, base]).all() or min(prop.min(), base.min()) <= 0:
        raise ValueError("Expected two finite positive depth predictions")
    u, v = np.rint(full["anchor_uv"]).astype(int).T
    measured = full["anchor_xyz"][:, 2]
    if not np.allclose(prop[v, u], measured, rtol=1e-7, atol=1e-9):
        raise ValueError("Proposal disagrees with full-input anchor depths")
    anchor = np.zeros(mono.shape, bool)
    anchor[v, u] = True
    base[v, u] = prop[v, u] = measured
    d["mono"] = mono
    return d, base, prop, anchor, dict(features=digest, proposal=sha(proposal))


def subset(matches, shape, seed, scan, draw, attempt):
    """Each quartet keeps both, both, only view 22, only view 28, respectively."""
    rng = np.random.default_rng([seed, scan, draw, attempt])
    h, w = shape
    nrows, ncols = (h + 31) // 32, (w + 31) // 32
    blocks = nrows * ncols
    dropped = rng.choice(blocks, size=blocks // 4, replace=False)
    x, y = np.rint(matches[:, 1:3]).astype(int).T
    keep = ~np.isin(y // 32 * ncols + x // 32, dropped)
    source = (0, 0, 1, 2)[draw % 4]
    if source:
        keep &= matches[:, 0] == source
    return matches[keep]


def draw_depth(data, base, anchor, xy, args, index, method="joint_median"):
    labels = np.ones(base.shape, np.int32)
    for attempt in range(16):
        matches = subset(data["matches"], base.shape, args.seed, args.scan, index, attempt)
        fit = initialize._anchors(data["K"], data["w2c"], matches, labels)
        if len(fit["anchor_uv"]) < 3:
            continue
        try:
            estimates = weighted.estimate(fit, data["mono"], xy, args.device)
        except ValueError as exc:
            if str(exc) not in ("Anchors do not constrain a positive inverse-depth scale",
                                "Invalid propagated depths"):
                raise
            continue
        result = base.copy()
        result[~anchor] = estimates[:, weighted.METHODS.index(method)]
        return result, attempt
    raise ValueError(f"Draw {index} has insufficient valid support after 16 attempts")


def checkpoint(path, config_sha, start, length, make):
    """Publish the checksum last. An interrupted data-only write can be rebuilt."""
    note = path.with_suffix(".json")
    identity = dict(config_sha=config_sha, start=start, length=length)
    if note.exists():
        saved = read_json(note)
        if any(saved[k] != v for k, v in identity.items()) or saved["sha256"] != sha(path):
            raise ValueError(f"Checkpoint mismatch at {path}")
        return load_npz(path)["depth"]
    predictions, retries = zip(*(make(i) for i in range(start, start + length)))
    group = np.stack(predictions)
    real.save(path, depth=group)
    write_json(note, dict(identity, sha256=sha(path), retries=list(retries)))
    return group


def confidence(base, prop, anchor, draws):
    """Conservative agreement across source subsets plus robust metric dispersion."""
    if len(draws) % 4 or len(draws) < 4:
        raise ValueError("Use complete quartets")
    if not np.array_equal(draws[:, anchor], np.broadcast_to(base[anchor], draws[:, anchor].shape)):
        raise ValueError("A resample changed a full-input anchor")
    delta = prop - base
    changed = (~anchor) & (delta != 0)
    agree = ((draws - base) * delta) > 0
    votes = np.stack([agree[np.isin(np.arange(len(draws)) % 4, codes)].mean(0)
                      for codes in [(0, 1), (2,), (3,)]])
    median = np.median(draws, axis=0)
    mad = np.median(abs(draws - median), axis=0)
    worst = votes.min(0)
    relative = mad / np.maximum(abs(delta), .001)
    conf = worst / (1 + relative)
    accepted = changed & (worst >= .75) & (relative <= .5)
    return dict(one=base, always=prop, anchor=anchor, changed=changed,
                vote_all=agree.mean(0), vote_groups=votes, min_vote=worst,
                mad_mm=1000 * mad, confidence=conf, accepted=accepted,
                stable=np.where(accepted, prop, base))


def predict(args):
    import torch
    torch.set_num_threads(1)
    start = perf_counter()
    if args.samples < 4 or args.samples % 4:
        raise ValueError("--samples must be a positive multiple of four")
    folder = args.out / f"scan{args.scan}"
    data, base, prop, anchor, digests = inputs(args.root, args.scan)
    xy = np.argwhere(~anchor)[:, ::-1].copy()
    if not len(xy):
        raise ValueError("No unanchored queries")
    code = {Path(f).name: sha(f) for f in (__file__, real.__file__, weighted.__file__,
                                            initialize.__file__)}
    config = dict(scan=args.scan, seed=args.seed, samples=args.samples, block_px=32,
                  source_ids=[25, 22, 28], hashes=digests, code=code, device=args.device,
                  numpy=np.__version__, torch=str(torch.__version__))
    if torch.device(args.device).type == "cuda":
        config["gpu_name"] = torch.cuda.get_device_name(args.device)
    with writer(folder):
        config_path = folder / "config.json"
        if config_path.exists():
            if read_json(config_path) != config:
                raise ValueError("Input, configuration or code changed. Choose a new --out.")
        else:
            write_json(config_path, config)
        cfg = sha(config_path)
        result = folder / "prediction.npz"
        note = folder / "prediction.json"
        if note.exists():
            verified(folder)
            print("Verified completed prediction", result, flush=True)
            return
        groups = []
        for j in range(0, args.samples, 4):
            path = folder / f"group_{j:03d}.npz"
            groups.append(checkpoint(path, cfg, j, 4,
                                     lambda i: draw_depth(data, base, anchor, xy, args, i)))
            print(args.scan, j + 4, "/", args.samples, path.name, flush=True)
        arrays = confidence(base, prop, anchor, np.concatenate(groups))
        real.save(result, **arrays)
        info = dict(config_sha=cfg, sha256=sha(result), seconds_this_attempt=perf_counter() - start,
                    gpu=os.getenv("CUDA_VISIBLE_DEVICES"), anchors=int(anchor.sum()),
                    accepted=int(arrays["accepted"].sum()), candidates=int(arrays["changed"].sum()))
        write_json(note, info)
        print(info, flush=True)


def verified(folder):
    note = read_json(folder / "prediction.json")
    if (note["config_sha"] != sha(folder / "config.json")
            or note["sha256"] != sha(folder / "prediction.npz")):
        raise ValueError(f"Prediction checksum mismatch at {folder}")
    return load_npz(folder / "prediction.npz")


def evaluate(p, audit, seed):
    """Compare policies at identical update counts on the common audited support."""
    x, y, gt = audit["x"], audit["y"], audit["gt"]
    base, prop = [1000 * p[k][y, x] for k in ("one", "always")]
    e0, e1 = abs(base - gt), abs(prop - gt)
    if not np.allclose(e0, audit["one"]) or not np.allclose(e1, audit["joint_median"]):
        raise ValueError("Frozen predictions do not match audited inputs")
    eligible = np.flatnonzero(p["changed"][y, x])
    conf = p["confidence"][y, x]
    stable = np.flatnonzero(p["accepted"][y, x])
    if not len(eligible):
        raise ValueError("No audited update candidates")
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(eligible)
    ties = rng.permutation(eligible)
    ranked = ties[np.argsort(-conf[ties], kind="stable")]
    correct = (prop - base) * (gt - base) > 0

    def row(ids):
        err = e0.copy()
        err[ids] = e1[ids]
        risk = float(np.mean(err[ids] - e0[ids] > 5)) if len(ids) else None
        direction = float(correct[ids].mean()) if len(ids) else None
        return dict(n=len(gt), updated=len(ids), coverage=len(ids) / len(eligible),
                    mae_mm=float(err.mean()), med_mm=float(np.median(err)),
                    p90_mm=float(np.percentile(err, 90)), within10=float(np.mean(err <= 10)),
                    improve5=float(np.mean(e0 - err > 5)), damage5=float(np.mean(err - e0 > 5)),
                    risk5_given_update=risk, direction_accuracy=direction)

    rows = dict(one=row(eligible[:0]), always=row(eligible), stable=row(stable),
                shuffled=row(shuffled[:len(stable)]))
    curve = []
    for pct in range(10, 101, 10):
        count = round(len(eligible) * pct / 100)
        curve.append(dict(percent=pct, confidence=row(ranked[:count]),
                          shuffled=row(shuffled[:count])))
    reliability = []
    for k in range(5):
        group = eligible[np.minimum((conf[eligible] * 5).astype(int), 4) == k]
        reliability.append(dict(bin=k, count=len(group),
                                direction_accuracy=float(correct[group].mean()) if len(group) else None))
    return dict(results=rows, candidates=len(eligible), curve=curve, reliability=reliability)


def score(args):
    scenes = {}
    scans = args.scans
    if len(set(scans)) != len(scans):
        raise ValueError("Duplicate scan in score request")
    for scan in scans:
        folder = args.out / f"scan{scan}"
        p = verified(folder)
        cfg = read_json(folder / "config.json")
        if cfg["scan"] != scan:
            raise ValueError("Scan identity mismatch")
        audit = args.root / "runs/audit_gt" / folder.name / "errors.npz"
        summary = evaluate(p, load_npz(audit), [cfg["seed"], scan, 731])
        summary.update(audit_sha=sha(audit), prediction_sha=sha(folder / "prediction.npz"),
                       score_script=sha(__file__))
        write_json(folder / "summary.json", summary)
        scenes[folder.name] = summary
        print(folder.name, {k: round(v["mae_mm"], 4) for k, v in summary["results"].items()})
    def means(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]
                if k not in ("n", "updated") and all(r[k] is not None for r in rows)}

    macro = {}
    for name in ("one", "always", "stable", "shuffled"):
        macro[name] = means([s["results"][name] for s in scenes.values()])
    curve = []
    for index in range(10):
        point = {"percent": (index + 1) * 10}
        for name in ("confidence", "shuffled"):
            point[name] = means([s["curve"][index][name] for s in scenes.values()])
        curve.append(point)
    write_json(args.out / "summary.json", dict(scenes=scenes, macro=macro, macro_curve=curve))
    print("Scene means", macro)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("predict")
    audit = commands.add_parser("score")
    for sub in (run, audit):
        sub.add_argument("--root", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
    run.add_argument("--scan", type=int, required=True)
    run.add_argument("--seed", type=int, default=23)
    run.add_argument("--samples", type=int, default=64)
    run.add_argument("--device", default="cuda")
    audit.add_argument("--scans", nargs="+", type=int, default=[24, 37, 40, 106])
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
