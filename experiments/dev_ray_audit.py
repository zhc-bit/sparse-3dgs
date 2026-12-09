"""Four development scenes only. Freeze one-pair candidates before third-view checking."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from e1 import initialize, io
from e1.io import backproject, load_npz, project, read_json, sha, write_json
from . import audit, dtu, real, stability, weighted

SCANS = (24, 37, 40, 106)
IDS = (25, 22, 28)
TOL_PX = 1.5
CELL = 8
SUPPORT = 3
FOLDS = {22: 28, 28: 22}


def protocol():
    return dict(scans=list(SCANS), ids=list(IDS), cell=CELL, min_distinct_support=SUPPORT,
                tolerance_px=TOL_PX, min_separation_px=2*TOL_PX,
                calibration=dict(raw_wh=[1600, 1200], crop=[200, 0, 1200], output_wh=[256, 256],
                                 raw_input_revision=dtu.REVISION, K_atol_px=1e-4, E_atol=1e-7,
                                 roundtrip_atol_px=1e-6, prepare_sha=sha(Path(io.__file__).with_name("prepare.py"))),
                score="all positive finite reference PFM pixels, scene macro",
                gate="exclude all raw match centres; all separable votes must support joint",
                transfer="same 8x8 reference cell; no transfers across cells",
                advance="four complete scenes, lower macro MAE than spatial and both matched randoms,"
                        " positive coverage, strict improvement in at least 3 scenes,"
                        " no scene has more new >20mm errors than rescued >20mm errors",
                code={p.name: sha(p) for p in map(Path, (__file__, initialize.__file__,
                       weighted.__file__, audit.__file__, dtu.__file__, real.__file__, io.__file__))})


def freeze(out):
    with stability.writer(out):
        path = out / "protocol.json"
        if path.exists() and read_json(path) != protocol():
            raise ValueError("Existing protocol differs; use a separate result directory")
        write_json(path, protocol())


def check(out):
    if read_json(out / "protocol.json") != protocol():
        raise ValueError("Code or prespecified protocol has changed")
    return sha(out / "protocol.json")


def digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype}/{a.shape}/".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def inside(xy, shape):
    h, w = shape
    return (np.isfinite(xy).all(1) & (xy >= 0).all(1)
            & (xy <= [w-1, h-1]).all(1))


def locations(rows, shape):
    good = inside(rows[:, 1:3], shape)
    xy = np.rint(rows[good, 1:3]).astype(int)
    mask = np.zeros(shape, bool)
    mask[xy[:, 1], xy[:, 0]] = True
    return mask


def candidates(mono, K_pair, E_pair, train, device):
    if len(np.unique(train[:, 0])) != 1:
        raise ValueError("Require one nonempty training pair")
    local = train.copy()
    local[:, 0] = 1
    fit = initialize._anchors(K_pair, E_pair, local, np.ones(mono.shape, np.int32))
    if not len(fit["anchor_uv"]):
        raise ValueError("No accepted training anchors")
    yy, xx = np.indices(mono.shape)
    all_xy = np.column_stack([xx.ravel(), yy.ravel()])
    raw = weighted.estimate(fit, mono.astype(float), all_xy, device)
    base, prop = (raw[:, i].reshape(mono.shape).astype(float) for i in range(2))
    u, v = np.rint(fit["anchor_uv"]).astype(int).T
    base[v, u] = prop[v, u] = fit["anchor_xyz"][:, 2]
    return base, prop, len(u)


def project_both(uv, base, prop, K0, Kb, Eb):
    idx = np.rint(uv).astype(int)
    coords, depths = [], []
    for z in (base, prop):
        xyz = backproject(uv, z[idx[:, 1], idx[:, 0]], K0)
        q, depth = project(xyz, Kb, Eb)
        coords.append(q)
        depths.append(depth)
    valid = (inside(coords[0], base.shape) & inside(coords[1], base.shape)
             & (depths[0] > 0) & (depths[1] > 0))
    sep = np.linalg.norm(coords[0] - coords[1], axis=1)
    return coords, valid & (sep >= 2*TOL_PX), sep


def validate(base, prop, K0, Kb, Eb, train, verifier):
    shape = base.shape
    raw_train = locations(train, shape)
    raw_test = locations(verifier, shape)
    eligible = (~raw_train) & (~raw_test) & (base != prop)
    rows = verifier[inside(verifier[:, 1:3], shape) & inside(verifier[:, 3:], shape)]
    uv = rows[:, 1:3]
    xy = np.rint(uv).astype(int)
    shared = raw_train[xy[:, 1], xy[:, 0]]
    # Repeated or ambiguous reference pixels cannot vote even once.
    keys = xy[:, 1] * shape[1] + xy[:, 0]
    _, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    duplicate = count[inverse] > 1
    fresh = ~shared & ~duplicate
    uv, xy, observed = uv[fresh], xy[fresh], rows[fresh, 3:]
    coords, separable, sep = project_both(uv, base, prop, K0, Kb, Eb)
    errors = np.stack([np.linalg.norm(q-observed, axis=1) for q in coords], axis=1)
    joint = separable & (errors[:, 1] <= TOL_PX) & (errors[:, 0]-errors[:, 1] >= TOL_PX)
    spatial = separable & (errors[:, 0] <= TOL_PX) & (errors[:, 1]-errors[:, 0] >= TOL_PX)

    yy, xx = np.indices(shape)
    dense_uv = np.column_stack([xx.ravel(), yy.ravel()])
    _, can_test, _ = project_both(dense_uv, base, prop, K0, Kb, Eb)
    distinguishable = eligible & can_test.reshape(shape)
    h, w = shape
    nx = (w + CELL-1)//CELL
    cells = (xy[:, 1]//CELL)*nx + xy[:, 0]//CELL
    nc = nx*((h + CELL-1)//CELL)
    wins = np.bincount(cells[joint], minlength=nc)
    seen = np.bincount(cells[separable], minlength=nc)
    accept = (wins >= SUPPORT) & (wins == seen)
    gate = distinguishable & accept[(yy//CELL)*nx + xx//CELL]
    arrays = dict(base=base, prop=prop, eligible=eligible, distinguishable=distinguishable,
                  gate=gate, raw_train=raw_train, raw_verifier=raw_test, heldout_uv=uv,
                  heldout_observed=observed, heldout_sep_px=sep, heldout_err_px=errors,
                  heldout_separable=separable, heldout_joint=joint, heldout_spatial=spatial)
    counts = dict(train_rows=len(train), verifier_rows=len(verifier), in_frame=len(rows),
                  overlap_rows=int(shared.sum()), duplicate_rows_after_overlap=int((duplicate & ~shared).sum()),
                  disjoint_distinct=len(uv), separable=int(separable.sum()), joint=int(joint.sum()),
                  spatial=int(spatial.sum()), undecided_separable=int((separable & ~joint & ~spatial).sum()),
                  eligible=int(eligible.sum()), distinguishable=int(distinguishable.sum()),
                  supported_cells=int(accept.sum()), updated=int(gate.sum()))
    return arrays, counts


def verified_geometry(root, scan, meta, data):
    from e1.prepare import _calibration, _reprojection, _roi

    if meta.get("crop") is not None:
        raise ValueError("Expected the central full-size chart")
    raw = root / f"data/scan{scan}"
    cam_path = raw / "cameras.npz"
    camera_sha = sha(cam_path)
    if camera_sha != dtu.HASHES[scan][0] or tuple(meta["inputs"]) != dtu.HASHES[scan]:
        raise ValueError("Frozen raw calibration or input image digests differ")
    cal = protocol()["calibration"]
    images, K, E = (data[k] for k in ("images", "K", "w2c"))
    if (images.shape != (3, 256, 256, 3) or images.dtype != np.uint8
            or K.shape != (3, 3, 3) or E.shape != (3, 4, 4)):
        raise ValueError("Wrong shape or dtype for archived charts or cameras")
    old_errors = np.asarray(meta["roundtrip_px"], dtype=float)
    if old_errors.shape != (3,) or not np.isfinite(old_errors).all() or (old_errors < 0).any():
        raise ValueError("Invalid recorded camera round-trip errors")
    rows = []
    with np.load(cam_path, allow_pickle=False) as cams:
        for i, camera in enumerate(IDS):
            view = dict(camera_id=camera, size=cal["raw_wh"])
            roi, A = _roi(view, tuple(reversed(cal["raw_wh"])))
            if roi != cal["crop"]:
                raise ValueError("Original crop convention changed")
            kin, external, P, _ = _calibration(view, cams)
            external[:3, 3] *= meta["camera_unit_m"]
            if i == 0:
                reference = external.copy()
            expected_E = external @ np.linalg.inv(reference)
            expected_K = A @ kin
            if not np.allclose(K[i], expected_K, rtol=0, atol=cal["K_atol_px"]):
                raise ValueError(f"Camera {camera}: archived K differs from central 256-square crop")
            if not np.allclose(E[i], expected_E, rtol=0, atol=cal["E_atol"]):
                raise ValueError(f"Camera {camera}: archived w2c differs from metric camera-25 frame")
            err = _reprojection(P, A, expected_K, reference, expected_E, meta["camera_unit_m"])
            if not np.isclose(err, old_errors[i], rtol=0, atol=cal["roundtrip_atol_px"]):
                raise ValueError(f"Camera {camera}: archived round-trip differs from calibrated projection")
            rows.append(dict(camera=camera, K=expected_K.tolist(), w2c=expected_E.tolist(),
                             max_K_error_px=float(np.max(abs(K[i]-expected_K))),
                             max_E_error=float(np.max(abs(E[i]-expected_E))),
                             roundtrip_px=err, archived_roundtrip_px=float(old_errors[i])))
    return dict(schema="crop_field" if "crop" in meta else "verified_legacy_missing_crop",
                camera_sha=camera_sha, input_sha=meta["inputs"], producer=meta.get("script"),
                crop=roi, crop_transform=A.tolist(), views=rows)


def predict(root, out, scan, train_id, device):
    start = perf_counter()
    src = root / f"runs/dtu_e1/scan{scan}"
    path = src / "features.npz"
    note = src / "features.json"
    meta = read_json(note)
    if (meta["stage"] != "complete" or tuple(meta["ids"]) != IDS or int(meta["scan"]) != scan
            or meta["camera_unit_m"] != .001
            or tuple(meta["inputs"]) != dtu.HASHES[scan] or meta["sha256"] != sha(path)):
        raise ValueError("Feature identity or camera convention mismatch")
    folder = out / f"scan{scan}/fit{train_id}"
    identity = dict(protocol=check(out), scan=scan, train=train_id, verifier=FOLDS[train_id],
                    source=meta["sha256"], source_receipt=sha(note), device=device)
    d = load_npz(path)
    geometry = verified_geometry(root, scan, meta, d)
    if sealed(folder, identity):
        return
    m, K, E, mono = (d[k] for k in ("matches", "K", "w2c", "mono"))
    if (mono.shape != (256, 256) or not np.allclose(E[0], np.eye(4), atol=1e-7)
            or m.ndim != 2 or m.shape[1] != 5 or not np.isin(m[:, 0], [1, 2]).all()):
        raise ValueError("Wrong chart or unexpected source indices")
    a, b = IDS.index(train_id), IDS.index(FOLDS[train_id])
    train, verifier = m[m[:, 0] == a], m[m[:, 0] == b]
    base, prop, num = candidates(mono, K[[0, a]], E[[0, a]], train, device)
    arrays, counts = validate(base, prop, K[0], K[b], E[b], train, verifier)
    real.save(folder / "prediction.npz", **arrays)
    write_json(folder / "frozen.json", dict(identity=identity, sha=sha(folder / "prediction.npz"),
               counts=dict(anchors=num, **counts), train_rows_sha=digest(train),
               verify_rows_sha=digest(verifier), base_sha=digest(base), prop_sha=digest(prop),
               calibration=geometry, predict_seconds=perf_counter()-start))


def sealed(folder, identity):
    if not (folder / "frozen.json").exists():
        return False
    note = read_json(folder / "frozen.json")
    if note["identity"] != identity or note["sha"] != sha(folder / "prediction.npz"):
        raise ValueError("Existing prediction identity differs")
    return True


def statistics(gt, base, prop, eligible, mask):
    if any(z.shape != gt.shape for z in (base, prop, eligible, mask)):
        raise ValueError("Expected a single common reference grid")
    valid = np.isfinite(gt) & (gt > 0)
    if np.any(mask & ~eligible) or not valid.any():
        raise ValueError("Invalid score support")
    if not np.isfinite([base, prop]).all() or min(base.min(), prop.min()) <= 0:
        raise ValueError("Candidate depth missing; refusing to drop valid truth")
    a, b = (abs(x[valid]*1000 - gt[valid]) for x in (base, prop))
    delta = b-a
    pool, use = eligible[valid], mask[valid]
    n, m, k = len(a), int(pool.sum()), int(use.sum())
    p = k/m if m else 0.
    damage = np.sort(np.maximum(delta[use], 0))[::-1]
    result = dict(valid=n, eligible=m, updated=k, eligible_fraction=k/m if m else None,
                  coverage=k/n, mae_mm=float((a.sum()+delta[use].sum())/n),
                  random_expected_mae_mm=float((a.sum()+p*delta[pool].sum())/n),
                  damage_sum_mm=float(damage.sum()), benefit_sum_mm=float(np.maximum(-delta[use],0).sum()))
    for cutoff in (5, 20):
        for label, change in (("damage", delta), ("benefit", -delta)):
            result[f"{label}_gt{cutoff}_count"] = int((change[use] > cutoff).sum())
            result[f"random_expected_{label}_gt{cutoff}_count"] = float(p*(change[pool] > cutoff).sum())
        new = (a <= cutoff) & (b > cutoff)
        rescued = (a > cutoff) & (b <= cutoff)
        for label, crossed in (("new", new), ("rescued", rescued)):
            result[f"{label}_gt{cutoff}_count"] = int(crossed[use].sum())
            result[f"random_expected_{label}_gt{cutoff}_count"] = float(p*crossed[pool].sum())
    for pct in (1, 5):
        top = int(np.ceil(k*pct/100))
        result[f"top{pct}pct_of_updates_damage_share"] = float(damage[:top].sum()/damage.sum()) if damage.sum() else None
    return result


def read_gt(root, scan):
    p = root / f"data/audit/scan{scan}_25.pfm"
    identity = dtu.verify_truth(p, scan)
    return audit.read_depth(p)[0], identity


def score(root, out, scan, unit):
    folder = out / f"scan{scan}/{unit}"
    legacy = unit == "legacy9"
    src = root / f"runs/context/prefix9/scan{scan}" if legacy else folder
    meta = read_json(src / "frozen.json")
    pred_sha = sha(src / "prediction.npz")
    if pred_sha != meta["sha"]:
        raise ValueError("Prediction checksum mismatch")
    if legacy and (meta["scan"] != scan or meta["count"] != 9):
        raise ValueError("Incorrect legacy prediction")
    if not legacy:
        identity = meta["identity"]
        if (identity["protocol"] != check(out) or identity["scan"] != scan
                or unit != f"fit{identity['train']}" or identity["verifier"] != FOLDS[identity["train"]]):
            raise ValueError("Fold prediction provenance mismatch")
    d = load_npz(src / "prediction.npz")
    if legacy and not np.array_equal(d["base"] != d["prop"], d["eligible"]):
        raise ValueError("Frozen eligible pool differs from the original unequal candidates")
    modes = {"spatial": np.zeros_like(d["eligible"]), "joint_on_eligible": d["eligible"]}
    if legacy:
        modes["old9"] = d["worst"]
    else:
        modes["ray_gate"] = d["gate"]
    gt, pfm_sha = read_gt(root, scan)
    stats = {key: statistics(gt, d["base"], d["prop"], d["eligible"], mask) for key, mask in modes.items()}
    if not legacy:
        stats["ray_matched_separation"] = statistics(gt, d["base"], d["prop"], d["distinguishable"], d["gate"])
        stats["unrestricted_joint"] = statistics(gt, d["base"], d["prop"], d["base"] != d["prop"], d["base"] != d["prop"])
    write_json(folder / "score.json", dict(scan=scan, unit=unit, protocol=check(out), prediction=pred_sha,
               pfm=pfm_sha, source_receipt_sha=sha(src / "frozen.json"), results=stats))


def summary(out):
    protocol_sha = check(out)
    units = ["legacy9", "fit22", "fit28"]
    manifest, paired = {}, {}
    for unit in units:
        vals = {}
        for scan in SCANS:
            folder = out / f"scan{scan}/{unit}"
            path = folder / "score.json"
            if path.exists():
                item = read_json(path)
                if item["protocol"] != protocol_sha or item["scan"] != scan or item["unit"] != unit:
                    raise ValueError("Score provenance mismatch")
                vals[scan] = item["results"]
                state = dict(state="scored", sha=sha(path))
            elif (folder / "failure.json").exists():
                state = dict(state="failed", failure=read_json(folder / "failure.json"))
            else:
                state = dict(state="pending")
            manifest[f"{scan}/{unit}"] = state
        paired[unit] = vals
    macro = {}
    for name, group in (("old9", ["legacy9"]), ("cross_pair", ["fit22","fit28"])):
        if not all(len(paired[u]) == len(SCANS) for u in group):
            continue
        keys = paired[group[0]][SCANS[0]].keys()
        macro[name] = {key: {metric: float(np.mean([np.mean([paired[u][scan][key][metric] for u in group])
                        for scan in SCANS])) for metric in ("mae_mm","random_expected_mae_mm","coverage")}
                       for key in keys}
    verdict = dict(state="awaiting_all_eight_folds")
    if "cross_pair" in macro:
        rows = macro["cross_pair"]
        scene_checks = {}
        for scan in SCANS:
            policies = [paired[u][scan] for u in ("fit22","fit28")]
            gain = sum(p["spatial"]["mae_mm"]-p["ray_gate"]["mae_mm"] for p in policies)/2
            net_new = sum(p["ray_gate"]["new_gt20_count"]-p["ray_gate"]["rescued_gt20_count"] for p in policies)
            scene_checks[scan] = dict(gain_mm=gain, net_new_gt20=net_new)
        mae = rows["ray_gate"]["mae_mm"]
        checks = dict(coverage_positive=rows["ray_gate"]["coverage"]>0,
                      beats_spatial=mae<rows["spatial"]["mae_mm"],
                      beats_random=mae<rows["ray_gate"]["random_expected_mae_mm"],
                      beats_random_separable=mae<rows["ray_matched_separation"]["random_expected_mae_mm"],
                      improves_three=sum(v["gain_mm"]>0 for v in scene_checks.values())>=3,
                      avoids_net_new_severe=all(v["net_new_gt20"]<=0 for v in scene_checks.values()))
        verdict = dict(state="eligible_for_independent_confirmation" if all(checks.values()) else "retain_spatial",
                       criteria=checks, per_scene=scene_checks)
    result = dict(protocol=protocol_sha, expected_units=len(SCANS)*len(units), manifest=manifest,
                  development_verdict=verdict,
                  scene_macro=macro, real_units=paired)
    write_json(out/"summary.json", result)
    print({k:v["state"] for k,v in manifest.items()}, macro, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["freeze", "predict", "score", "legacy", "summary"])
    p.add_argument("--root", type=Path, required=True, help="Read-only original development archive")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scan", choices=SCANS, type=int)
    p.add_argument("--train", choices=list(FOLDS), type=int)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if a.stage == "freeze":
        return freeze(a.out)
    check(a.out)
    if a.stage == "summary":
        return summary(a.out)
    if a.scan is None or (a.stage != "legacy" and a.train is None):
        p.error("unit requires --scan and cross-pair unit also requires --train")
    unit = "legacy9" if a.stage == "legacy" else f"fit{a.train}"
    folder = a.out / f"scan{a.scan}/{unit}"
    with stability.writer(folder):
        try:
            if a.stage == "predict":
                predict(a.root, a.out, a.scan, a.train, a.device)
            else:
                score(a.root, a.out, a.scan, unit)
        except Exception as exc:
            write_json(folder/"failure.json", dict(stage=a.stage, kind=type(exc).__name__, message=str(exc)))
            raise
    print(a.stage, a.scan, unit, "complete", flush=True)


if __name__ == "__main__":
    main()
