"""R173/174 CPU evaluation and scene-level summaries.

Export Q, CAP, PAIR, GT173, SCORE173 and SCORE174 as absolute file names.
Run 'python -Bu r174_replay_stats.py --protocol fixed23 --score' to evaluate
only missing native post-cluster scores. Omit --score for a read-only scan
of existing evaluations. Training artifacts are never modified.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

FILE = Path(__file__).absolute()
PAIR = "2a583794ba1355a21c8b54d0a9efe5c75acfe34b24777e50b290a82ae6ce090a"
SCORE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"
ADAPTER = "08307985d985945f25aa098d5e50e7ccb78bab44bc1004abd66aee722940110c"
METRICS = ("overall", "mean_d2s", "mean_s2d", "F1", "F5", "cap20")


def need(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def init():
    global j, dp, g, q, p, r, s, adapter
    job, pair = Path(os.environ["J"]), Path(os.environ["PAIR"])
    for path in (FILE, pair):
        need(path.is_absolute() and job in path.parents and path.resolve(strict=True) == path, path)
    with pair.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == PAIR, pair)
    spec = importlib.util.spec_from_file_location(pair.stem, pair)
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    p.init()
    r = p.r
    os.environ.update(R174_PAIR_SHA=PAIR, R174_DRIVER_SHA=p.DRIVER)
    s = r.checked_import(r.safe(Path(os.environ["SCORE173"]), job), SCORE)
    adapter = r.checked_import(r.safe(Path(os.environ["SCORE174"]), job), ADAPTER)
    j, dp, g, q = s.configure()
    need(j == p.j and dp == p.dp and q.DP_PIN == p.q.DP_PIN, "inconsistent roots")


def validate_receipt(receipt, request):
    result = s.read(receipt)
    wd = g.safe(Path(result["attempt"]), receipt.parent)
    need(wd.parent == receipt.parent and result["scan"] == request["scan"]
         and result["mode"] == request["mode"] and result["protocol"] == request["protocol"]
         and result["mesh"] == request["mesh"]["sha256"], "score identity")
    for name in ("request.json", "commands.json", "process.json", "evaluate.log",
                 "results.json", "distances.json", "exit.json"):
        need(s.sha(g.safe(wd/name, wd)) == result["files"][name], name)
    need(s.read(wd/"request.json") == request and s.read(wd/"exit.json")["rc"] == 0
         and s.read(wd/"results.json") == result["results"], "evaluation mismatch")
    stat = s.read(wd/"distances.json")["metrics"]
    s.validate(result["results"], stat)
    need(all(stat[k] == result[k] for k in ("F1", "F5", "cap20")), "distance summary")
    return dict(**result["results"], **{k: result[k] for k in ("F1", "F5", "cap20")},
                completion=str(receipt), receipt_sha256=s.sha(receipt), seconds=(
                    s.read(wd/"exit.json")["stop"]-s.read(wd/"exit.json")["start"]))


def collect(n, mode, role, seed, file, args):
    wd = g.safe(file.parent, j)
    item = dict(scan=n, mode=mode, role=role, seed=seed, receipt=str(file), score=None,
                available=False, correct_trace=None, field_finite=None, status="pending")
    if not g.safe(file, j).is_file():
        matches = [wd/"status.json"] if role in ("seed", "replay") else sorted(wd.glob("attempt-*/status.json"))
        item["attempts"] = [dict(path=str(f), status=s.read(g.safe(f, wd))["status"])
                            for f in matches if f.is_file()]
        if item["attempts"] and item["attempts"][-1]["status"] == "failed":
            item["status"] = "failed"
        return item
    state = s.read(file)
    need(state["scan"] == n and state["mode"] == mode, "scan/arm mismatch")
    if role in ("baseline", "capture"):
        if role == "capture":
            need(state["r174"] == r.receipt("capture", seed=0), "unexpected capture")
        request = s.inputs(j, dp, g, q, n, mode, args.protocol)
        command = [str(s.SCRIPT), mode, str(n)]
    else:
        request = adapter.request(j, dp, g, q, s, file, False, args.protocol)
        need(state["r174"]["role"] == role and state["r174"].get("seed", 0) == seed,
             "unexpected sensitivity arm")
        command = [str(adapter.FILE), "--complete", str(file)]
    scan = request["mode"]
    done = g.safe(j/f"out/scores/{scan}/{args.protocol}/scan{n}/complete.json", j)
    field, mesh = state["field"], state["mesh"]
    item.update(available=True, status="exported_unscored", attempt=state["attempt"],
                field_finite=field["bad"] == 0, field_bad=field["bad"], field_rows=field["vertices"],
                mesh_faces=mesh["faces"], mesh_sha256=mesh["sha256"], train_s=state["train"]["seconds"],
                extract_s=state["extract"]["seconds"])
    if mode != "D0":
        t = p.trace(g.safe(Path(state["attempt"])/"events.jsonl", j), state["r174"].get("target", 0))
        need(t["full"] and all(state["trace"][k] == t[k] for k in ("steps", "first", "empty")),
             "trace disagrees with training receipt")
        item.update(correct_trace=t["finite"], first=t["first"], active=t["active"], empty=t["empty"],
                    singletons=t["singletons"], bad_steps=t["bad_steps"], skips=t["skips"],
                    first_by_stage=t["first_bad_by_stage"])
    if args.score and not done.is_file():
        cmd = [sys.executable, "-Bu", *command, "--protocol", args.protocol]
        with (args.output/f"{scan}-{n}.log").open("xb") as f:
            job = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        item.update(score_command=cmd, score_rc=job.returncode)
        if job.returncode:
            item["status"] = "score_failed"
            return item
    if done.is_file():
        item.update(status="scored", score=validate_receipt(done, request))
    return item


def sensitivity(rows):
    # Only the matched diagnostic code path for seeds 0, 1 and 2. D0 remains
    # an independent reference and is never a fourth seed.
    trials = [x for x in rows if x["role"] in ("capture", "seed")]
    groups = [[x for x in trials if x["seed"] == i] for i in (0, 1, 2)]
    ambiguous = [i for i, subset in enumerate(groups) if len(subset) > 1]
    unique = [subset[0] for subset in groups if len(subset) == 1]
    scored = [x for x in unique if x["score"]]
    status = {str(i): ([x["status"] for x in arm] or ["pending"]) for i, arm in enumerate(groups)}
    summary = dict(expected=3, status=status, ambiguous=ambiguous, scored=len(scored),
                   exported=sum(x["available"] for x in unique),
                   trace_finite=sum(x["correct_trace"] is True for x in unique),
                   field_finite=sum(x["field_finite"] is True for x in unique),
                   first={str(x["seed"]): x.get("first") for x in unique},
                   valid_triplet=len(scored) == 3, metrics=None)
    if len(scored) == 3:
        summary["metrics"] = {}
        for k in METRICS:
            v = [x["score"][k] for x in scored]
            summary["metrics"][k] = dict(seed_values=v, mean=statistics.fmean(v),
                                         median=statistics.median(v), range=max(v)-min(v))
    return summary


def differences(a, b):
    if not (a and b and a.get("score") and b.get("score")):
        return None
    return {k: b["score"][k]-a["score"][k] for k in METRICS}


def scene(n, args):
    rows, comparisons, errors = [], [], []

    def add(mode, role, seed, file):
        try:
            x = collect(n, mode, role, seed, file, args)
            if x["status"] == "score_failed":
                errors.append(dict(receipt=str(file), error="score worker failed"))
        except Exception as ex:
            traceback.print_exc()
            errors.append(dict(receipt=str(file), error=repr(ex)))
            x = dict(scan=n, mode=mode, role=role, seed=seed, receipt=str(file), status="unverified",
                     available=False, score=None, field_finite=None, correct_trace=None)
        rows.append(x)
        print(n, role, mode, seed, x["status"], x.get("first"), x.get("field_bad"),
              x["score"]["overall"] if x["score"] else None, flush=True)
        return x

    d0 = add("D0", "baseline", 0, j/f"out/D0/scan{n}/complete.json")
    d1 = add("D1", "capture", 0, j/f"out/D1/scan{n}/complete.json")
    root = g.safe(j/f"out/R174/scan{n}", j)
    for req in sorted(root.glob("attempt-*/request.json")):
        src = s.read(g.safe(req, root))
        rec = src["r174"]
        need(src["scan"] == n and rec["pair_sha256"] == PAIR and rec["sha256"] == p.DRIVER
             and src["source"] == q.SCANS[str(n)] and src["commit"] == q.DP_PIN, "R174 request")
        path = req.parent
        if rec["role"] == "seed":
            need(rec["seed"] in (1, 2), "seed")
            add("D1", "seed", rec["seed"], path/"D1/complete.json")
        else:
            need(rec["role"] == "replay", "role")
            base = add("D1", "replay", 0, path/"D1/complete.json")
            item = dict(run=str(path), trigger=rec["target"], status="pending", corrected_step=None,
                        delta_D2_minus_D1=None, comparable_scores=False)
            report = g.safe(path/"report.json", root)
            if report.exists():
                parent = s.read(report)
                need(parent["request"] == src, "pair request")
                item["status"] = parent["status"]
            if (path/"D2").exists():
                guard = add("D2", "replay", 0, path/"D2/complete.json")
                if base["available"] and guard["available"] and item["status"] == "paired_diagnostics":
                    _, _, t = p.get_origin(n, src["source"], Path(rec["checkpoint"]).parent)
                    need(t["event_sha256"] == rec["origin_events"], "origin mismatch")
                    a, iso, b = [p.trace(g.safe(path/k/"events.jsonl", root), rec["target"])
                                 for k in ("D1", "isolation", "D2")]
                    test = p.pair_test(t, a, b)
                    need(p.empty_fault(t) and p.same_input(t, iso) and p.isolation_ok(iso)
                         and parent["test"] == test, "replay attribution checks")
                    item.update(corrected_step=test["step_corrected"], test=test)
                    delta = differences(base, guard)
                    if delta is not None and test["step_corrected"]:
                        item.update(delta_D2_minus_D1=delta, comparable_scores=True)
            comparisons.append(item)
    return dict(scan=n, rows=rows, errors=errors, pairs=comparisons,
                observed_D1_minus_D0=differences(d0, d1),
                seeds=sensitivity(rows) if n in p.SENSITIVITY else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=int, nargs="*")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--protocol", choices=["author", "fixed23"], default="fixed23")
    args = parser.parse_args()
    init()
    scans = args.scans or list(p.SCREENS)
    need(len(scans) == len(set(scans)) and set(scans) <= set(p.SCREENS+(69,)), "screening set")
    args.output = g.safe(j/f"out/R174/summary-{args.protocol}-{time.time_ns()}", j)
    args.output.mkdir(parents=True)
    report = dict(start=time.time(), file=str(FILE), sha256=r.sha(FILE), protocol=args.protocol,
                  requested=scans, score_missing=args.score, scenes=[], errors=[],
                  units="CD and directional distances in mm; F1/F5 in percent",
                  notes=["D1-D0 is a same-input comparison of distinct trajectories.",
                         "Only seeds 0, 1, 2 from D1 enter the sensitivity triplet.",
                         "A matched D2-D1 comparison describes this checkpoint only."])
    dest = args.output/"summary.json"
    q.save(dest, report)
    for n in scans:
        try:
            result = scene(n, args)
            q.save(args.output/f"scan{n}.json", result)
            report["scenes"].append(result)
            report["errors"].extend(result["errors"])
            diag = result["seeds"]
            if diag is not None:
                print("SEEDS", n, diag["scored"], "/3", "field_finite", diag["field_finite"],
                      "range", diag["metrics"]["overall"]["range"] if diag["metrics"] else None, flush=True)
        except Exception as exc:
            traceback.print_exc()
            report["errors"].append(dict(scan=n, error=repr(exc)))
        q.save(dest, report)
    report["end"] = time.time()
    q.save(dest, report)
    print("SUMMARY", dest, len(report["errors"]), "errors", flush=True)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
