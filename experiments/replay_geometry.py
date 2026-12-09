"""Replay frozen CamI2V pixels through verified cameras and the E1 surface update."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from e1 import evaluate, policy, readout
from e1.io import backproject, load_npz, project, read_json, sha, write_json
from . import pose_probe, pose_refine
from .real import save
from .video_audit import BATCHES


BATCH_NAMES = [batch for _, batch in BATCHES] + ["cami_scale025"]
READERS = ("chain", "direct", "learned", "refined")


def event(folder, stage, **fields):
    with (folder / "events.jsonl").open("a", encoding="utf-8") as handle:
        row = dict(time=datetime.now(timezone.utc).isoformat(), stage=stage, **fields)
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def extent(points, shape):
    if len(points) < 3:
        return 0.
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))) / np.prod(shape))


def camera_stream(reader, scene, init, images, learned):
    ref = scene["images"][0]
    uv, xyz, held = pose_probe.anchors(scene, init)
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (ref, *images)]
    checks = []
    results = np.full((len(images), 4, 4), np.nan)
    tracks = np.full((len(images), len(uv), 2), np.nan)
    if reader == "chain":
        tracks[:] = readout._tracks(gray, 0, uv)[1:]
    for i, im in enumerate(images):
        if reader == "direct":
            tracks[i] = readout._tracks([gray[0], gray[i+1]], 0, uv)[1]
        elif reader == "learned":
            tracks[i] = learned[i]
        elif reader == "refined":
            tracks[i] = pose_refine.refine(ref, im, uv, learned[i])
        if reader == "chain":
            matrix, check = readout._camera(scene["K"][0], xyz, tracks[i], held, ref.shape[:2])
        else:
            matrix, check = pose_probe.check(scene["K"][0], xyz, tracks[i], held)
        finite = np.isfinite(tracks[i]).all(1)
        check.update(fit_hull_fraction=extent(tracks[i, finite & ~held], ref.shape[:2]),
                     held_hull_fraction=extent(tracks[i, finite & held], ref.shape[:2]))
        checks.append(check)
        if matrix is not None:
            results[i] = matrix
    return results, checks, dict(anchor_tracks=tracks, anchor_uv=uv, anchor_xyz=xyz, held=held)


def compare_arrays(actual, expected):
    if set(actual) != set(expected):
        return "keys"
    for key in sorted(expected):
        x, y = actual[key], expected[key]
        if x.shape != y.shape:
            return key + ".shape"
        if not np.allclose(x, y, atol=1e-6, rtol=1e-6, equal_nan=True):
            diff = np.argwhere(~np.isclose(x, y, atol=1e-6, rtol=1e-6, equal_nan=True))[0]
            return key + str(tuple(map(int, diff)))
    return None


def surface_audit(data, init, pred):
    current, previous, K = pred["depth"], init["depth"], data["K"][0]
    protected = ~data["weak"] & np.isfinite(previous)
    bad = protected & (~np.isfinite(current) | (np.abs(current-previous) > .05))
    weak = data["weak"] & np.isfinite(previous)
    ys, xs = np.nonzero(weak & np.isfinite(current))
    depth = current[ys, xs]
    updated = backproject(np.c_[xs, ys], depth, K)
    ys, xs = np.nonzero(weak)
    original = backproject(np.c_[xs, ys], previous[ys, xs], K)
    violations = []
    for cam, pose in zip(data["K"], data["w2c"]):
        uv, z = project(init["anchor_xyz"], cam, pose)
        valid = (z > 0) & ((uv >= 0) & (uv < 255)).all(1)
        u, v = np.rint(uv[valid]).astype(int).T
        was = policy.raster(original, cam, pose)[v, u] >= .98*z[valid]
        proposals = np.vstack((updated, pred["hidden_xyz"]))
        occluded = policy.raster(proposals, cam, pose)[v, u] < .98*z[valid]
        violations.append(dict(visible_anchor_rays=int(was.sum()),
                               newly_occluded=int((was & occluded).sum())))
    return dict(protected_changed_m2=float(np.sum(previous[bad]**2)/(K[0,0]*K[1,1])),
                first_hit_by_input_view=violations,
                weak_abstained_fraction=float(np.equal(current[weak],previous[weak]).mean()))


def audit_worlds(archive, slot, data, init, pred, input_sha):
    scores = {}
    for label, name, card in (("card", f"c{slot}", True), ("empty", f"alt{slot}", False)):
        case = archive / "cases" / name
        world = read_json(case / "audit/world.json")
        if (world["input_sha256"] != input_sha or sha(case/"input/scene.npz") != input_sha
                or world["turns"] != slot or world["has_card"] != card):
            raise ValueError("Twin label or input fingerprint mismatch")
        scores[label] = evaluate.score(data, init, pred, *evaluate.audit_targets(data, world), .05)
    return scores


def replay(archive, out, batch, slot, name, reader):
    run = archive / "runs" / batch / f"slot-{slot}"
    source = archive / "cases" / f"c{slot}/input/scene.npz"
    state = read_json(run/"run.json")
    cfg = state["config"]
    entry = state["policies"][name]
    src = run / entry["directory"]
    group = out / batch / reader / f"slot{slot}-{name}"
    group.mkdir(parents=True, exist_ok=True)
    frame_images, digest = pose_probe.load_frames(src/"clip")
    gen = read_json(src/"clip/generation.json")
    command = read_json(src/"command.json")
    previous = run / entry["prediction"]
    if (state["status"] != "complete" or cfg["backend"] != "cami" or cfg["world_sha256"] is not None
            or sha(source) != cfg["input_sha256"] or sha(run/"initial.npz") != state["initial_sha256"]
            or sha(previous) != entry["sha256"] or gen["checkpoint_sha256"] != cfg["checkpoint_sha256"]
            or gen["seed"] != cfg["seed"] or gen["model_units_per_metre"] != cfg["model_scale"]):
        raise ValueError("Input, configuration or initialization fingerprint mismatch")
    data, init = load_npz(source), load_npz(run/"initial.npz")
    if (hashlib.sha256(data["images"][0].tobytes()).hexdigest() != gen["reference_sha256"]
            or not np.array_equal(data["K"][0], gen["K_opencv"])
            or not np.array_equal(command["K"], gen["K_opencv"])
            or not np.array_equal(command["w2c"], gen["command_w2c_metres"])):
        raise ValueError("Conditioning reference or calibration changed")
    library = Path(readout.__file__).parent
    files = [Path(__file__), Path(pose_probe.__file__), Path(pose_refine.__file__),
             *(library/f for f in ("readout.py","io.py","policy.py","evaluate.py","initialize.py","controlled.py"))]
    identity = dict(batch=batch, reader=reader, policy=name, slot=slot, frames_sha256=digest,
                    input_sha256=cfg["input_sha256"], initial_sha256=state["initial_sha256"],
                    source={p.name:sha(p) for p in files}, cv2=cv2.__version__, numpy=np.__version__,
                    run_sha256=sha(run/"run.json"), previous_tracks_sha256=sha(src/"tracks.npz"),
                    readout_sha256=sha(src/"readout.json"), generation_sha256=sha(src/"clip/generation.json"),
                    command_sha256=sha(src/"command.json"), audit_tolerance_m=.05)
    for prefix in ("c","alt"):
        identity[prefix+"_world_sha256"] = sha(archive/f"cases/{prefix}{slot}/audit/world.json")
    learned = None
    if reader in ("learned", "refined"):
        probe = archive / f"runs/pose_probe_{batch}/slot{slot}-{name}.npz"
        rec = read_json(probe.with_suffix(".json"))
        if rec["digest"] != digest or sha(probe) != rec["raw"]:
            raise ValueError("Cached descriptor correspondence fingerprint mismatch")
        learned = load_npz(probe)["learned_tracks"]
        identity["correspondences_sha256"] = rec["raw"]
    receipt = group / "complete.json"
    if receipt.exists():
        saved = read_json(receipt)
        if saved["identity"] != identity or any(sha(group/f)!=h for f,h in saved["outputs"].items()):
            raise ValueError("Completed unit changed; use a new output directory")
        return read_json(group/"metrics.json")
    manifest = group / "manifest.json"
    if manifest.exists() and read_json(manifest) != identity:
        raise ValueError("Partial unit belongs to different inputs or code")
    write_json(manifest, identity)
    event(group, "start")
    cv2.setRNGSeed(cfg["seed"])
    poses, checks, anchor_data = camera_stream(reader, data, init, frame_images, learned)
    save(group/"anchor_tracks.npz", **anchor_data)
    event(group, "pose", valid=sum(c["reason"] == "ok" for c in checks))
    u, v = np.rint(init["anchor_uv"]).astype(int).T
    bg = ~data["weak"][v, u]
    read = readout.read_video(data["images"][0], frame_images, data["K"][0],
                              init["anchor_xyz"][bg],init["anchor_uv"][bg],policy.target_features(data),
                              data["hidden_box"],reference_depth=init["depth"],
                              verified_camera=(poses,checks),trace_tracks=True)
    diag = read.pop("diagnostics")
    write_json(group/"readout.json",diag)
    save(group/"tracks.npz",**read)
    layer = {}
    pred, actions = policy.update(data,init,read,hidden_diagnostics=layer)
    write_json(group/"surface_fit.json",layer)
    save(group/"prediction.npz", **pred)
    event(group, "prediction_frozen", prediction_sha256=sha(group/"prediction.npz"))
    plan = np.asarray(command["w2c"])
    save(group/"conditioning.npz", command_w2c_m=plan, command_c2w_m=np.linalg.inv(plan),
         input_K=data["K"], ray_principal_point=np.array(gen["ray_principal_point"]),
         model_units_per_metre=np.array(cfg["model_scale"]),frame_index=np.arange(len(plan)))
    checks_ok = [c["reason"]=="ok" for c in checks]
    traces = diag["target_tracks"]
    reasons = {k:dict(Counter(t["reason"] for t in traces if t["kind"]==k)) for k in ("weak","hidden")}
    candidate_losses = []
    if len(read["weak_xyz"]):
        candidate_losses = np.median(abs(read["weak_xyz"][:,2,None]-pred["weak_candidates_m"]),axis=0).tolist()
    score = audit_worlds(archive,slot,data,init,pred,cfg["input_sha256"])
    row = dict(batch=batch, slot=slot, policy=name, reader=reader, frames_sha256=digest,
               valid_poses=sum(checks_ok), frames=len(checks), first_rejected_frame=next(
                   (i for i,ok in enumerate(checks_ok) if not ok), None),
               track_reasons=reasons, weak_targets=diag["targets"], weak_points=len(read["weak_xyz"]),
               hidden_proposals=len(read["hidden_xyz"]), hidden_cells=len(pred["hidden_xyz"]),
               weak_candidate_losses_m=candidate_losses, actions=actions, scores=score,
               protected=surface_audit(data,init,pred))
    if reader=="chain":
        old = read_json(src/"readout.json")
        row["first_difference"] = dict(tracks=compare_arrays(read,load_npz(src/"tracks.npz")),
            prediction=compare_arrays(pred,load_npz(previous)),frame_reasons=next(
                (i for i,(c,d) in enumerate(zip(checks,old["frame_checks"])) if c["reason"]!=d["reason"]),None),
            valid_poses=sum(checks_ok)-old["valid_poses"])
    write_json(group/"metrics.json",row)
    outputs = ["metrics.json","prediction.npz","tracks.npz","readout.json","surface_fit.json",
               "anchor_tracks.npz","conditioning.npz"]
    write_json(receipt,dict(identity=identity,outputs={f:sha(group/f) for f in outputs}))
    event(group,"complete")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--batch",choices=BATCH_NAMES,required=True)
    parser.add_argument("--reader",choices=READERS,required=True)
    parser.add_argument("--slots",nargs="+",type=int,choices=range(4),default=list(range(4)))
    args=parser.parse_args()
    cv2.setNumThreads(1)
    rows=[]
    for slot in dict.fromkeys(args.slots):
        for name in ("fixed","active"):
            try:
                row=replay(args.archive,args.out,args.batch,slot,name,args.reader)
            except Exception as exc:
                folder=args.out/args.batch/args.reader/f"slot{slot}-{name}"
                folder.mkdir(exist_ok=True,parents=True)
                event(folder,"failure",error=repr(exc))
                raise
            rows.append(row)
            print(args.batch,args.reader,slot,name,row["valid_poses"],row["weak_points"],
                  row["hidden_cells"],row.get("first_difference"),flush=True)
    if len(rows)==8:
        write_json(args.out/args.batch/args.reader/"summary.json",dict(rows=rows,clips=len(rows),
            unique_clips=len({r["frames_sha256"] for r in rows}),frames=sum(r["frames"] for r in rows),
            valid_poses=sum(r["valid_poses"] for r in rows), weak_points=sum(r["weak_points"] for r in rows),
            hidden_cells=sum(r["hidden_cells"] for r in rows)))


if __name__=="__main__":
    main()
