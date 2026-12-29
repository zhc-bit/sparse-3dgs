"""DP-GS diagnostics after the pinned R173 capture (Linux, one GPU).

Export Q and CAP to the pinned r173_queue.py and r174_replay.py paths.
    python -Bu r174_replay_pair.py audit 122 65 83 110 40
    python -Bu r174_replay_pair.py replay 122 65 83 110 40
    python -Bu r174_replay_pair.py seed 122 65 40 110
The replay gate is conservative. It requires a recorded first empty-mask
failure, exact pre-step state and batch reproduction on the original branch,
and independent one-term gradient checks before invoking the guarded branch.
Traces, unscored meshes and DTU metrics are separate pieces of evidence.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import traceback

FILE = Path(__file__).absolute()
DRIVER = "e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db"
SCREENS = (122, 65, 83, 110, 40)
SENSITIVITY = (122, 65, 40, 110)


def require(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def init():
    global r, j, dp, q, m
    job = Path(os.environ["J"])
    cap = Path(os.environ["CAP"])
    for p in (cap, FILE):
        require(p.is_absolute() and job in p.parents and p.resolve(strict=True) == p, p)
    with cap.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == DRIVER, "capture SHA256")
    spec = importlib.util.spec_from_file_location(cap.stem, cap)
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    j, dp, q, m = r.configure()


def trace(path, target=0, last=10000):
    """Stream a trace without loading every tensor statistic into host RAM."""
    info = dict(steps=0, last=0, first=None, empty=0, skips=0, active=0, bad_steps=0,
                first_bad_by_stage={}, after_bad=0, after_steps=0, singletons=0,
                isolation={}, events=str(path), early={}, end=None)
    start = 0
    with path.open("rb") as f:
        for line in f:
            e = json.loads(line)
            kind, i = e["event"], e["step"]
            info["end"] = kind
            if kind in ("launch", "setup", "r174", "replay", "restored", "batch", "fork",
                        "bad_initial", "first_nonfinite", "complete", "error"):
                require(kind not in info, f"duplicate event {kind}")
                info[kind] = e
                if kind == "replay":
                    start = i
                if kind in ("first_nonfinite", "bad_initial"):
                    info["first"] = i
            elif kind == "empty_final":
                info["empty"] += 1
            elif kind == "isolation":
                require(e["name"] not in info["isolation"], "duplicate isolated loss")
                info["isolation"][e["name"]] = e
            elif kind == "step":
                info["steps"] += 1
                require(i == start+info["steps"], f"step gap at {i}")
                info["last"] = i
                v = e["metrics"]
                if v.get("pre", 0) > 0:
                    require(len(e["counts"]) == 10 and e["counts"][-1] == v["denom"], "mask history")
                    info["active"] += 1
                    info["singletons"] += v["denom"] == 1
                require(e["skipped"] == (v.get("denom") == 0 and info["launch"]["mode"] == "D2"),
                        f"unexpected branch at {i}")
                info["skips"] += e["skipped"]
                if e["bad"]:
                    info["bad_steps"] += 1
                    for key in e["bad"]:
                        info["first_bad_by_stage"].setdefault(key.split(".")[0], i)
                if i == target or (not target and i == info["first"]):
                    info["trigger"] = e
                if target < i <= min(target+100, last) and target:
                    info["after_steps"] += 1
                    info["after_bad"] += bool(e["bad"])
                if i <= 100:
                    info["early"][str(i)] = [e["view"], e["n"], v["image_loss"], v["loss"]]
    info["full"] = info["last"] == last and info["end"] == "complete"
    info["finite"] = info["full"] and not info["bad_steps"] and info["first"] is None
    if target:
        info["after_expected"] = min(100, last-target)
        info["after_finite"] = (info["after_steps"] == info["after_expected"] and
                                info["after_bad"] == 0) if target < last else None
    return info


def empty_fault(t):
    e = t.get("trigger", {})
    v = e.get("metrics", {})
    bad = set(e.get("bad", []))
    suspects = ("depth", "depth_pred", "normal", "rgb", "image_loss", "ncc_loss", "gt_normal_loss",
                "normal_loss", "scale_delta", "depth_smooth_loss", "ncc_conf", "numer", "denom")
    return bool(t.get("first_nonfinite") and t["first"] == e.get("step") and
                v.get("pre", 0) > 0 and v.get("numer") == v.get("denom") == 0 and
                len(e.get("counts", [])) == 10 and e["counts"][-1] == 0 and
                {"normal_guided_depth_loss", "loss"} <= bad and not bad.intersection(suspects)
                and not e["skipped"] and "batch" in t)


def same_input(origin, test):
    a, b = origin.get("batch"), test.get("batch")
    restored = test.get("restored")
    if not (a and b and restored and restored["matches"] and "fork" in origin):
        return False
    return (origin["fork"]["state"] == restored["actual"] == restored["expected"]
            and origin["fork"]["sha256"] == test["replay"]["sha256"]
            and origin["first"] == a["step"] == b["step"] == restored["step"]+1
            and origin["setup"]["args"] == test["setup"]["args"]
            and origin["setup"]["cameras"] == test["setup"]["cameras"]
            and all(a[k] == b[k] for k in ("view", "near", "n", "inputs", "rng")))


def isolation_ok(t):
    terms = t["isolation"]
    wanted = {"loss", "normal_guided_depth_loss"}
    bad = {k for k, e in terms.items() if e["active"] and any(e["bad"].values())}
    nonfinite = {k for k, e in terms.items() if e["active"] and not math.isfinite(float(e["scalar"]))}
    return (t["end"] == "complete" and t["steps"] == 0 and bad == nonfinite == wanted and
            {"image_loss", "normal_loss", "ncc_loss", "depth_smooth_loss", "gt_normal_loss"} <= set(terms))


def pair_test(origin, base, protected):
    trigger = protected.get("trigger", {})
    m1 = base["trigger"]["metrics"]
    m2 = trigger.get("metrics", {})
    nonprop = ("image_loss", "normal_loss", "ncc_loss", "scale_delta", "gt_normal_loss", "depth_smooth_loss")
    same_terms = all(k in m1 and m1[k] == m2.get(k) for k in nonprop)
    batch_equal = same_input(origin, base) and same_input(origin, protected)
    corrected = bool(batch_equal and same_terms and empty_fault(base) and trigger.get("skipped")
                     and trigger["counts"] == base["trigger"]["counts"] and not trigger["bad"]
                     and m2.get("normal_guided_depth_loss") == 0 and m2.get("denom") == 0)
    return dict(batch_equal=batch_equal, other_loss_terms_equal=same_terms, step_corrected=corrected,
                subsequent_steps=protected["after_steps"], subsequent_expected=protected["after_expected"],
                subsequent_finite=protected["after_finite"], full_trajectory_finite=protected["finite"])


def progress(path):
    # tqdm writes an immediate set_postfix before update(10) and often redraws
    # the previous postfix on update. The final row at n belongs to n+10.
    result = {}
    for line in path.read_bytes().decode(errors="replace").replace("\r", "\n").splitlines():
        hit = re.search(r"(\d+)/10000\s+\[", line)
        if hit and "Loss=" in line and int(hit[1]) < 10000:
            data = dict(re.findall(r"(Loss|Points|gt_normal|depth_smooth|depth_prop)=([^,\]\s]+)", line))
            if len(data) == 5:
                result[int(hit[1])+10] = data
    return result


def progress_comparison(d0, d1, events):
    a, b, truth = progress(d0), progress(d1), {}
    names = dict(Loss="image_loss", depth_prop="normal_guided_depth_loss",
                 gt_normal="gt_normal_loss", depth_smooth="depth_smooth_loss")
    with events.open("rb") as stream:
        for line in stream:
            e = json.loads(line)
            if e["event"] == "step" and e["step"] % 10 == 0:
                truth[e["step"]] = dict(Points=str(e["n"]),
                                        **{k: f"{float(e['metrics'][v]):.5f}" for k, v in names.items()})
    valid = sorted(i for i in a.keys() & b.keys() & truth.keys() if b[i] == truth[i])
    diff = [i for i in valid if a[i] != b[i]]
    first = diff[0] if diff else None
    return dict(d0_rows=len(a), d1_rows=len(b), comparable_rows=len(valid),
                comparable_first100=[i for i in valid if i <= 100], rounded_mismatches=len(diff),
                first_observed_difference=first, first_pair=[a[first], b[first]] if first else None,
                missing_from_validation=[i for i in range(10, 10001, 10) if i not in valid],
                camera_match=None, caveat="D0 logs rounded components every 10 steps; camera and total loss unavailable.")


def inferred_camera_control(path, t):
    # Pinned Scene builds cameras.json in test-then-train order before
    # shuffling train then test. Python's next 100 draws select training
    # cameras. The secondary-view sampler is inactive before step 3001.
    names = [row["img_name"] for row in read(path)]
    train, test = names[-3:], names[:-3]
    rng = random.Random(0)
    rng.shuffle(train)
    rng.shuffle(test)
    queue, expected = [], []
    for _ in range(100):
        if not queue:
            queue = train.copy()
        expected.append(queue.pop(rng.randint(0, len(queue)-1)))
    observed = [t["early"][str(i)][0] for i in range(1, len(t["early"])+1)]
    return dict(predicted_train_order=train, setup_matches=train == t["setup"]["cameras"],
                predicted=expected, compared=len(observed), d1_matches=observed == expected[:len(observed)],
                d0_observed=False, caveat="D0 schedule inferred from pinned logic, not recorded.")


def identity(wd, state, n, h, mode):
    require(state["mode"] == mode and state["scan"] == n and state["attempt"] == str(wd) and
            state["source"] == h and state["queue"] == r.QUEUE and state["commit"] == q.DP_PIN and
            state["monitor"] == (q.MONITOR if mode == "D1" else None), "R173 provenance")
    if mode == "D1":
        require(state["r174"] == r.receipt("capture", seed=0), "expected exact-capture driver")
    return state


def get_origin(n, h, attempt=None):
    root = r.safe(j/f"out/D1/scan{n}", j)
    if attempt:
        wd = r.safe(attempt, root)
        require(wd.parent == root and re.fullmatch(r"attempt-\d+", wd.name), "attempt path")
        state = read(r.safe(wd/"status.json", wd))
    else:
        state = read(r.safe(root/"complete.json", root))
        wd = r.safe(Path(state["attempt"]), root)
        require(wd.parent == root and state == read(r.safe(wd/"status.json", root)), "receipt")
    identity(wd, state, n, h, "D1")
    events = r.safe(wd/"events.jsonl", wd)
    t = trace(events)
    require(t["launch"]["mode"] == "D1" and t["launch"]["monitor"] == q.MONITOR
            and t["launch"]["train"] == q.TRAIN and t["setup"]["seed"] == 0 and
            t["r174"]["sha256"] == DRIVER and t["r174"]["role"] == "capture", "origin trace")
    if not attempt:
        require(t["full"] and state["status"] == "exported_unscored", "incomplete D1")
    if "fork" in t:
        e = t["fork"]
        ck = r.safe(wd/"events.jsonl.fork.pt", wd)
        require(e["step"] == t["first"] == e["previous"]+1 and e["path"] == str(ck)
                and r.sha(ck) == e["sha256"] == r.safe(ck.with_suffix(".sha256"), wd).read_text().strip(),
                "fork integrity")
    t["event_sha256"] = r.sha(events)
    return wd, state, t


def audit(n, h, wd, state, t, dest):
    info = dict(scan=n, source=h, capture=t, field=state.get("field"), mesh=state.get("mesh"),
                empty_first_failure=empty_fault(t), exact_fork=("fork" in t))
    root = r.safe(j/f"out/D0/scan{n}", j)
    if r.safe(root/"complete.json", root).exists():
        d0 = read(root/"complete.json")
        a = r.safe(Path(d0["attempt"]), root)
        require(a.parent == root and read(r.safe(a/"status.json", root)) == d0, "D0 receipt")
        identity(a, d0, n, h, "D0")
        info.update(d0_field=d0.get("field"), d0_mesh=d0.get("mesh"),
                    d0_train_seconds=d0["train"]["seconds"], d1_train_seconds=state["train"].get("seconds"))
        eq = {}
        for name in ("input.ply", "cameras.json", "multi_view.json"):
            p, b = (r.safe(z/"model"/name, z) for z in (a, wd))
            eq[name] = r.sha(p) == r.sha(b) if p.exists() and b.exists() else None
        info["initial_artifacts_equal"] = eq
        if eq["cameras.json"]:
            info["camera_control"] = inferred_camera_control(a/"model/cameras.json", t)
        info["progress"] = progress_comparison(r.safe(a/"train.log", a), r.safe(wd/"train.log", wd),
                                               r.safe(wd/"events.jsonl", wd))
    q.save(dest, info)
    print("AUDIT", n, "first", t["first"], "active", t["active"], "empty", t["empty"],
          "finite", t["finite"], "fork", "fork" in t, "observed_delta",
          info.get("progress", {}).get("first_observed_difference"), dest, flush=True)


def run_arm(root, rec, n, h, mode):
    wd = root/("isolation" if rec["role"] == "isolate" else mode)
    wd.mkdir()
    src, model = j/f"data/small_overlap/scan{n}", wd/"model"
    state = dict(mode=mode, scan=n, source=h, start=time.time(), attempt=str(wd),
                 commit=q.DP_PIN, queue=r.QUEUE, monitor=q.MONITOR, r174=rec, status="started")
    require(shutil.disk_usage(j).free > 4*(1 << 30), "low disk")
    events = wd/"events.jsonl"
    env = r.worker_env(dict(os.environ, R173_MODE=mode, R173_LOG=str(events),
                            R173_EVERY="250" if rec["role"] == "seed" else "0"), rec)
    exe = [sys.executable, "-u", "-B"]
    try:
        q.execute(dp, wd, state, "train", exe+[str(r.SCRIPT), "_worker"]+q.train_options(src, model), env)
        log = trace(events, rec.get("target", 0))
        state["events_sha256"] = r.sha(events)
        q.save(wd/"trace.json", log)
        if rec["role"] == "isolate":
            require(log["isolation"] and log["end"] == "complete" and log["steps"] == 0, "isolation")
            state.update(status="isolation_only", end=time.time())
        else:
            require(log["full"] and log["steps"] == 10001-(rec.get("target") or 1), "trace incomplete")
            state["field"] = q.ply_status(model/"point_cloud/iteration_10000/point_cloud.ply")
            state["trace"] = {k: log[k] for k in ("steps", "empty", "first", "skips", "finite")}
            q.execute(dp, wd, state, "extract", exe+["render_and_mesh_extract.py"]+q.mesh_options(n, model), env)
            state["mesh"] = q.ply_status(model/"train/ours_10000/fuse_post.ply")
            require(state["mesh"]["faces"] and not state["mesh"]["bad"], "bad native mesh")
            state.update(status="exported_unscored", end=time.time())
        q.save(wd/"status.json", state)
        q.save(wd/"complete.json", state)
        print("ARM", n, rec["role"], mode, state["status"], state.get("trace"), wd, flush=True)
        return log, state
    except Exception as exc:
        state.update(status="failed", end=time.time(), error=repr(exc))
        q.save(wd/"status.json", state)
        traceback.print_exc()
        if events.is_file() and rec["role"] == "replay":
            # An unusable native mesh does not invalidate an observed first-step event.
            return trace(events, rec["target"]), state
        raise


def perform(root, n, h, origin, request):
    rec = request["r174"]
    report = dict(request=request, started=time.time(), status="started", arms={})

    def arm(role, mode):
        result, s = run_arm(root, dict(rec, role=role), n, h, mode)
        report["arms"][role+"_"+mode] = dict(path=s["attempt"], status=s["status"],
                                             trace=s.get("trace"), field=s.get("field"), mesh=s.get("mesh"))
        if s["status"] == "failed":
            report["export_failures"] = report.get("export_failures", 0)+1
        q.save(root/"report.json", report)
        return result

    def finish(label):
        report.update(status=label, end=time.time())
        q.save(root/"report.json", report)
        print("RESULT", n, label, report.get("test"), root, flush=True)
        require(not report.get("export_failures"), "one or more replay arms incomplete")

    if rec["role"] == "seed":
        arm("seed", "D1")
        return finish("seed_exported_unscored")
    base = arm("replay", "D1")
    if base["first"] != origin["first"] or not same_input(origin, base):
        return finish("not_reproduced_no_D2")
    iso = arm("isolate", "D1")
    if not (empty_fault(origin) and empty_fault(base)):
        return finish("other_first_failure_no_D2")
    if not same_input(origin, iso) or not isolation_ok(iso):
        return finish("isolation_inconclusive_no_D2")
    protected = arm("replay", "D2")
    report["test"] = pair_test(origin, base, protected)
    return finish("paired_diagnostics" if report["test"]["batch_equal"] else "batch_mismatch_no_attribution")


def reserve(n, request):
    parent = r.safe(j/f"out/R174/scan{n}", j)
    parent.mkdir(parents=True, exist_ok=True)
    for p in parent.glob("attempt-*/request.json"):
        r.safe(p, parent)
        if read(p) == request:
            summary = r.safe(p.with_name("report.json"), parent)
            if summary.exists():
                report = read(summary)
                if report["status"] != "started" and not report.get("export_failures"):
                    for meta in report["arms"].values():
                        wd = r.safe(Path(meta["path"]), p.parent)
                        state = read(r.safe(wd/"complete.json", wd))
                        require(state == read(r.safe(wd/"status.json", wd)) and
                                state["events_sha256"] == r.sha(r.safe(wd/"events.jsonl", wd)), "old attempt")
                        for k in ("mesh", "field"):
                            if k in state:
                                require(r.sha(r.safe(Path(state[k]["path"]), wd)) == state[k]["sha256"], k)
                    print("CACHED", n, report["status"], summary, flush=True)
                    return None
            raise RuntimeError(f"existing interrupted attempt, inspect before retry: {p.parent}")
    root = parent/f"attempt-{time.time_ns()}"
    root.mkdir()
    q.save(root/"request.json", request)
    return root


def run_one(a, n, seed):
    src = r.safe(j/f"data/small_overlap/scan{n}", j)
    h = q.verify_data(src, n)
    origin = None
    if a.action == "seed":
        rec = r.receipt("seed", seed=seed)
    else:
        wd, state, origin = get_origin(n, h, a.attempt)
        if a.action == "audit":
            dest = r.safe(j/f"out/R174/scan{n}/audit-{time.time_ns()}.json", j)
            dest.parent.mkdir(parents=True, exist_ok=True)
            return audit(n, h, wd, state, origin, dest)
        if "first_nonfinite" not in origin or "fork" not in origin:
            print("SKIP", n, "first", origin["first"], "empty", origin["empty"],
                  "no recorded first-step fork; no D2", flush=True)
            return
        rec = r.receipt("replay", target=origin["first"], checkpoint=origin["fork"]["path"],
                        checkpoint_sha256=origin["fork"]["sha256"], origin_events=origin["event_sha256"])
    rec.update(pair=str(FILE), pair_sha256=r.sha(FILE))
    request = dict(scan=n, source=h, commit=q.DP_PIN, queue=r.QUEUE, monitor=q.MONITOR, r174=rec)
    if a.verify:
        print("VERIFIED", request, flush=True)
        return
    root = reserve(n, request)
    if root is None:
        return
    with (root/"gpu.csv").open("x") as stream:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,name,memory.used,utilization.gpu,power.draw",
                              "--format=csv", "-l", "15"], stdout=stream, stderr=subprocess.STDOUT)
        try:
            perform(root, n, h, origin, request)
        finally:
            p.terminate()
            p.wait()


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "replay", "seed"))
    parser.add_argument("scans", type=int, nargs="*")
    parser.add_argument("--attempt", type=Path, help="explicit R173 D1 attempt for a single interrupted scene")
    parser.add_argument("--seed", type=int, choices=(1, 2))
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    init()
    scans = a.scans or (SENSITIVITY if a.action == "seed" else SCREENS)
    require(len(set(scans)) == len(scans) and all(str(n) in q.SCANS for n in scans), "scans")
    require(a.action != "seed" or set(scans) <= set(SENSITIVITY), "pre-registered seed scenes")
    require(not a.attempt or (len(scans) == 1 and a.action != "seed"), "explicit source")
    require(a.seed is None or a.action == "seed", "seed action only")
    seeds = ([a.seed] if a.seed else [1, 2]) if a.action == "seed" else [0]
    errors = []
    with r.safe(j/"logs/r173.lock", j).open("a") as lock:
        if a.action != "audit" and not a.verify:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in seeds:
            for n in scans:
                try:
                    run_one(a, n, seed)
                except Exception as ex:
                    errors.append((n, seed, repr(ex)))
                    traceback.print_exc()
    if errors:
        raise SystemExit(str(errors))


if __name__ == "__main__":
    main()
