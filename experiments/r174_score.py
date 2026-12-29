"""Independent scores for R174 forks, seed runs and the pre-filter TSDF.

Export Q, GT173, SCORE173 pointing to checked R173 scripts. Set
R174_DRIVER_SHA and R174_PAIR_SHA to the trusted SHA256 of the two R174
launchers for seed/replay inputs. Run with --complete /.../complete.json.
Default: fixed23. --raw selects fuse.ply for a cluster sensitivity check.
R173 post-filter outputs must be scored with r173_score.py, not here.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

FILE = Path(__file__).absolute()
BASE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def base_module():
    j = Path(os.environ["J"])
    f = Path(os.environ.get("SCORE173", FILE.with_name("r173_score.py")))
    for p in (f, FILE):
        need(j in p.parents and p.is_absolute() and p.resolve(strict=True) == p, p)
    with f.open("rb") as stream:
        need(hashlib.file_digest(stream, "sha256").hexdigest() == BASE, "R173 evaluator")
    spec = importlib.util.spec_from_file_location(f.stem, f)
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    return s


def trace(path, rec):
    first, last, count, event = None, None, 0, None
    for line in path.open("rb"):
        row = json.loads(line)
        kind = row["event"]
        if kind == "r174":
            need(event is None, "duplicate R174 provenance")
            event = row
        if kind == "step":
            if first is None:
                first = row["step"]
            need(row["step"] == first+count, "missing step")
            last = row["step"]
            count += 1
    need(event and event["role"] == rec["role"] and event["sha256"] == rec["sha256"] and
         event["driver"] == rec["driver"] and event["seed"] == rec.get("seed", 0) and
         event["target"] == rec.get("target", 0), "training log identity")
    need(kind == "complete" and last == 10000 and first == (rec.get("target") or 1), "incomplete trajectory")
    return dict(first=first, last=last, steps=count)


def provenance(j, g, q, s, wd, state):
    rec = state["r174"]
    n, mode = state["scan"], state["mode"]
    need(wd.parent.parent == j/f"out/R174/scan{n}" and re.fullmatch(r"attempt-[0-9]+", wd.parent.name)
         and mode in ("D1", "D2") and wd.name == mode, "R174 folder")
    driver = g.safe(Path(rec["driver"]), j)
    pair = g.safe(Path(rec.get("pair") or state["pair"]), j)
    need(s.sha(driver) == rec["sha256"] == os.environ["R174_DRIVER_SHA"], "R174 driver SHA mismatch")
    need(s.sha(pair) == (rec.get("pair_sha256") or state["pair_sha256"]) == os.environ["R174_PAIR_SHA"],
         "R174 pairing SHA mismatch")
    need(s.sha(g.safe(Path(q.__file__).with_name("r173_monitor.py"), j)) == q.MONITOR, "monitor source")
    if rec["role"] == "replay":
        ck = g.safe(Path(rec["checkpoint"]), j/f"out/D1/scan{n}")
        need(ck.name == "events.jsonl.fork.pt" and 1 <= rec["target"] <= 10000, "fork identity")
        need(s.sha(ck) == rec["checkpoint_sha256"] == g.safe(ck.with_suffix(".sha256"), j).read_text().strip(),
             "fork SHA mismatch")
        origin = s.read(g.safe(ck.parent/"status.json", j))
        need(origin["source"] == state["source"] and origin["mode"] == "D1" and origin["scan"] == n and
             origin["commit"] == q.DP_PIN and origin["monitor"] == q.MONITOR, "capture mismatch")
    else:
        need(rec["role"] == "seed" and mode == "D1" and rec["seed"] in (1, 2), "unsupported seed run")
    log = g.safe(wd/"events.jsonl", j)
    return dict(driver=rec, pair=str(pair), pair_sha256=s.sha(pair), events=s.sha(log), steps=trace(log, rec))


def request(j, dp, g, q, s, complete, raw, protocol):
    receipt = g.safe(complete, j/"out")
    need(receipt.name == "complete.json", "supply a completion record")
    state = s.read(receipt)
    n, mode = state["scan"], state["mode"]
    need(type(n) == int and str(n) in q.SCANS and mode in ("D0", "D1", "D2"), "scan or mode")
    wd = g.safe(Path(state["attempt"]), j/"out")
    need(s.read(g.safe(wd/"status.json", j)) == state, "attempt state")
    need(state["commit"] == q.DP_PIN and state["queue"] == s.QUEUE and
         state["monitor"] == (None if mode == "D0" else q.MONITOR) and
         state["status"] == "exported_unscored" and state["train"]["rc"] == state["extract"]["rc"] == 0,
         "invalid export")
    src = g.safe(j/f"data/small_overlap/scan{n}", j)
    need(state["source"] == q.verify_data(src, n), "data")
    for key, rel in (("field", "point_cloud/iteration_10000/point_cloud.ply"),
                     ("mesh", "train/ours_10000/fuse_post.ply")):
        path = g.safe(wd/"model"/rel, j)
        need(str(path) == state[key]["path"] and s.sha(path) == state[key]["sha256"], key)
    args = q.mesh_options(n, wd/"model")
    need(state["extract"]["command"][-len(args):] == args, "native extraction command")
    if receipt.parent == j/f"out/{mode}/scan{n}":
        need(raw and mode in ("D0", "D1") and wd.parent == receipt.parent, "R173 raw mesh only")
        role = "native"
        info = dict(capture=state.get("r174"))
    else:
        need(wd == receipt.parent, "R174 complete path")
        info = provenance(j, g, q, s, wd, state)
        role = state["r174"]["role"]
    mesh = state["mesh"]
    if raw:
        need(protocol == "fixed23", "pre-filter diagnostic uses fixed23")
        mesh = q.ply_status(g.safe(wd/"model/train/ours_10000/fuse.ply", j))
    need(mesh["bad"] == 0 and mesh["faces"] > 0, "invalid mesh")
    kind = "raw" if raw else "post"
    stamp = s.sha(receipt)
    label = f"R174-{role}-{mode}-{kind}-{stamp[:16]}"
    req = dict(scan=n, mode=mode, label=label, protocol=protocol, seed=None if protocol=="author" else 23,
               source=state["source"], field=state["field"], mesh=mesh, native_post=state["mesh"]["sha256"],
               mesh_stage=kind, receipt=stamp, complete=str(receipt), run=info, truth=g.check(j, n),
               commit=q.DP_PIN, scripts=s.SCRIPTS, queue=s.QUEUE, gt_script=s.TRUTH, score_script=BASE,
               adapter=s.sha(FILE), density_mm=.2, truncation_mm=20, patch_mm=60, mask_cull=False,
               workers=2, threads=1, gpu=False)
    return req


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", type=Path)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--protocol", choices=("author", "fixed23"), default="fixed23")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("label", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("scan", type=int, nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    s = base_module()
    j, dp, g, q = s.configure()
    if args.worker:
        complete = Path(os.environ["R174_SCORE_INPUT"])
        raw = os.environ["R174_SCORE_RAW"] == "1"
    else:
        need(args.complete and args.label is None and args.scan is None, "use --complete")
        complete, raw = args.complete, args.raw
        os.environ.update(R174_SCORE_INPUT=str(complete), R174_SCORE_RAW=str(int(raw)))
    req = request(j, dp, g, q, s, complete, raw, args.protocol)
    label, n = req["label"], req["scan"]
    if args.verify:
        print("VERIFIED", label, n, req["mesh"]["sha256"], flush=True)
        return
    # Both the launcher and the new CPU process independently check the complete
    # input. Reuse R173's resource controls, logs and score equations unchanged.
    with patch.object(s, "inputs", lambda *unused: req), patch.object(s, "SCRIPT", FILE):
        if args.worker:
            need(args.label == label and args.scan == n, "worker identity")
            wd = g.safe(args.worker, j/f"out/scores/{label}/{args.protocol}/scan{n}")
            s.measure(j, dp, g, q, wd, n, label, args.protocol)
            return
        with g.safe(j/"logs/dtu-score.lock", j).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            s.score(j, dp, g, q, n, label, args.protocol)


if __name__ == "__main__":
    main()
