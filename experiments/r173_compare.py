"""Post-hoc audit of D0 and D1. CPU only. Export Q and GT173 from R173.

python -Bu r173_compare.py 122 65 83 110 40 [--detail] [--strict]
Each call creates a new timestamped folder under J/out/compare. By default
incomplete runs are labelled previews. --strict additionally requires all
1000 displayed rows, D1 event provenance, scores, meshes and source views.

The author's tqdm postfix labels image_loss as Loss. It is rounded to 5
decimal places and printed every 10 steps, before structural updates. The
plain D0 progress log has neither per-step camera selection nor total loss.
If a matching R174 audit is present, compare the two independent summaries.
"""
import argparse
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

FILE = Path(__file__).absolute()
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
GT = "9e96f60d28f605adc3f9da34ae90c9bec405ce3a736f99d47ffe8137cff77982"
CAP = "e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db"
SCORE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"
STAGE = "1182797580145124227c622633d7ad21ca23c2bd9e9eb2e4c6197e97e4381563"
KEYS = {"Loss": "image_loss", "depth_prop": "normal_guided_depth_loss",
        "gt_normal": "gt_normal_loss", "depth_smooth": "depth_smooth_loss", "Points": None}
EXPECTED = set(range(10, 10001, 10))
HEADER = re.compile(r"Training progress:\s*[^\r\n]*?(?<![0-9])([0-9]+)/10000\s*\[")
VALUE = re.compile(r"(?<!\w)("+"|".join(KEYS)+r")=([^,\s\]]+)")
NUMBER = re.compile(r"[-+]?(?:[0-9]+\.[0-9]{5}|inf|nan)", re.I)
VIEWS = [22, 25, 28]


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def load(j, key, want):
    p = Path(os.environ[key])
    need(p.resolve(strict=True) == p and j in p.parents and sha(p) == want, key)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def progress(raw, ended):
    """Read the last postfix displayed *before* each update(10).

    tqdm may redraw the old postfix immediately after update. Thus the first
    row at a new position may still report the previous ten-step checkpoint.
    The current position is provisional until a later position is visible.
    """
    text = raw.decode(errors="replace")
    init = re.findall(r"Number of points at initialisation\s*:\s*([0-9]+)", text)
    need(len(init) <= 1, "mixed training logs")
    last, highest, seen, malformed = {}, -1, {}, 0
    for line in text.splitlines():
        token = HEADER.search(line)
        if not token:
            continue
        pos = int(token[1])
        need(0 <= pos <= 10000 and pos % 10 == 0 and pos >= highest, "tqdm step sequence")
        highest = pos
        body = line[token.end():]
        if "Loss=" not in body or pos == 10000:
            continue
        vals = VALUE.findall(body)
        d = dict(vals)
        if not (len(vals) == len(KEYS) and set(d) == set(KEYS) and "]" in body
                and d["Points"].isdigit() and all(NUMBER.fullmatch(d[k]) for k in KEYS if k != "Points")):
            malformed += 1
            continue
        last[pos+10] = d
        seen[pos] = seen.get(pos, 0)+1
    if highest < 10000:
        last.pop(highest+10, None)
    missing = sorted(i for i in EXPECTED if i <= highest and i not in last)
    first_bad = {k:next((i for i, d in last.items() if not math.isfinite(float(d[k]))), None) for k in KEYS}
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), initial=int(init[0]) if init else None,
                final_bar=highest, rows=len(last), missing_through_bar=missing, malformed=malformed,
                redrawn_positions=sum(x > 1 for x in seen.values()), first_nonfinite_display=first_bad,
                confirmed=set(last) == EXPECTED and highest == 10000 and len(init) == 1 and not malformed
                and ended and "Training complete." in text, display=last)


def display(e):
    return {key: (str(e["n"]) if col is None else f"{float(e['metrics'][col]):.5f}")
            for key, col in KEYS.items()}


def d1_events(path, wd, info, g, q, dp, ended):
    """Snapshot a growing JSONL once. Ignore only an unfinished final write."""
    t = dict(steps=0, active=0, empty=[], empty_count=0, first=None,
             first_bad_name={}, bad_steps=0, checkpoints=0, early=[], display={}, views={},
             truncated_tail=False, end=None, initialization_checked=False, full=False, path=str(path))
    if not path.is_file():
        need(not ended, "D1 trace missing")
        return t
    h = hashlib.sha256()
    empty_steps, expected_empty, ckpt_steps = [], [], []
    first_bad, last_n, ckpts = None, None, {}
    args = info["train"]["command"]
    with path.open("rb") as stream:
        length = os.fstat(stream.fileno()).st_size
        while stream.tell() < length:
            line = stream.readline(length-stream.tell())
            if not line.endswith(b"\n"):
                need(not ended, "D1 event log ends mid-record")
                t["truncated_tail"] = True
                break
            h.update(line)
            e = json.loads(line)
            kind, i = e["event"], e["step"]
            need(t["end"] != "complete", "records after completion")
            t["end"] = kind
            if kind in ("launch", "setup", "r174", "fork", "bad_initial", "first_nonfinite",
                        "batch", "post_failure_inputs", "complete", "error"):
                need(kind not in t, f"duplicate event {kind}")
                t[kind] = e
            if kind == "launch":
                need(e["mode"] == "D1" and e["train"] == q.TRAIN and e["monitor"] == q.MONITOR and
                     e["every"] == 250 and e["cwd"] == str(dp) and e["command"] == [args[3], *args[5:]],
                     "D1 launch")
                if "pid" in info["train"]:
                    need(e["pid"] == info["train"]["pid"], "D1 process ID")
            elif kind == "r174":
                need(e["role"] == "capture" and e["sha256"] == CAP and e["seed"] == e["target"] == 0
                     and e["driver"] == args[3] and e["command"] == t["launch"]["command"], "D1 wrapper")
            elif kind == "setup":
                need(e["seed"] == 0 and sorted(map(int, e["cameras"])) == VIEWS and e["model"] == str(wd/"model"),
                     "D1 setup")
                spec = e["args"]
                need(spec["source_path"] == args[args.index("-s")+1] and spec["sfm_type"] == "mast3r_sfm"
                     and spec["dataset_name"] == "DTU"
                     and spec["resolution"] == 2 and spec["iterations"] == 10000 and
                     spec["depth_propagation_iters"] == 10 and spec["opacity_decay"] and
                     spec["depth_smooth_weight"] == .03, "D1 effective arguments")
                t["initialization_checked"] = "r174" in t and "launch" in t
                last_n = e["points"]
            elif kind == "checkpoint":
                need(e["path"] == str(wd/f"events.jsonl.{len(ckpt_steps)%2}.pt"), "checkpoint sequence")
                ckpt_steps.append(i)
                ckpts[e["path"]] = e
                t["checkpoints"] += 1
            elif kind in ("bad_initial", "first_nonfinite"):
                need(t["first"] is None, "multiple first failures")
                t["first"] = i
                if kind == "bad_initial":
                    first_bad = i
            elif kind == "empty_final":
                empty_steps.append(i)
                t["empty"].append(e)
            elif kind in ("replay", "restored", "isolation"):
                raise ValueError("replay is not a D1 capture")
            elif kind == "step":
                need(t["initialization_checked"] and i == t["steps"]+1 <= 10000, "D1 discontinuity")
                need(e["n"] == last_n and int(e["view"]) in VIEWS and not e["skipped"], "D1 step identity")
                last_n = e["n_after"]
                t["steps"] = i
                t["views"][e["view"]] = t["views"].get(e["view"], 0)+1
                m = e["metrics"]
                if float(m.get("pre", 0)) > 0:
                    need(len(e["counts"]) == 10 and e["counts"][-1] == m["denom"], "propagation history")
                    t["active"] += 1
                if m.get("denom") == 0:
                    expected_empty.append(i)
                    need(empty_steps == expected_empty and all(e[k] == t["empty"][-1][k] for k in
                         ("step", "view", "near", "counts", "skipped")) and m["pre"] == t["empty"][-1]["pre"],
                         "empty event identity")
                    if len(expected_empty) == 1:
                        t["first_empty_step"] = e
                need(set(e["bad"]) == {key for key, val in m.items() if not math.isfinite(float(val))},
                     "non-finite metric names")
                if e["bad"]:
                    t["bad_steps"] += 1
                    if first_bad is None:
                        first_bad = i
                        t["trigger"] = e
                    for name in e["bad"]:
                        t["first_bad_name"].setdefault(name, i)
                if i <= 100:
                    t["early"].append([i, e["view"], e["n"], m["image_loss"], m["loss"]])
                if not i % 10:
                    t["display"][i] = display(e)
    t.update(sha256=h.hexdigest(), snapshot_bytes=length, empty_count=len(empty_steps),
             full=t["steps"] == 10000 and t["end"] == "complete", last_n=last_n)
    need(empty_steps[:len(expected_empty)] == expected_empty, "empty mask log mismatch")
    if ended or t["full"]:
        need(t["full"] and empty_steps == expected_empty and
             t["first"] == first_bad == t["complete"]["first_nonfinite"], "D1 end or first failure")
        need(ckpt_steps == list(range(0, 10000 if first_bad is None else first_bad, 250)),
             "checkpoint schedule")
        if "trace" in info:
            need(info["trace"] == dict(steps=10000, first=t["first"], empty=len(empty_steps)), "trace receipt")
        if "first_nonfinite" in t:
            trigger = t["trigger"]
            failure = t["first_nonfinite"]
            need(all(trigger[k] == failure[k] for k in ("step", "view", "near", "counts", "metrics"))
                 and set(trigger["bad"]) == set(failure["bad"]), "failure event identity")
            need("fork" in t and t["fork"]["step"] == t["first"] == t["fork"]["previous"]+1, "fork step")
            f = g.safe(wd/"events.jsonl.fork.pt", wd)
            need(str(f) == t["fork"]["path"] and sha(f) == t["fork"]["sha256"]
                 == g.safe(f.with_suffix(".sha256"), wd).read_text().strip(), "fork SHA")
        for name, entry in ckpts.items():
            f = g.safe(Path(name), wd)
            need(f.parent == wd and f.name in ("events.jsonl.0.pt", "events.jsonl.1.pt")
                 and sha(f) == entry["sha256"] == g.safe(f.with_suffix(".sha256"), wd).read_text().strip(),
                 "rolling checkpoint")
        t["verified_slots"] = list(ckpts.values())
    t["first_is_empty"] = bool(first_bad is not None and first_bad in expected_empty)
    t["finite_trace"] = (t["first"] is None and t["bad_steps"] == 0) if t["full"] else None
    return t


def compare(d0, d1, events):
    a, b, exact = d0["display"], d1["display"], events["display"]
    overlap = sorted(a.keys() & b.keys() & exact.keys())
    rejected = [k for k in sorted(b.keys() & exact.keys()) if b[k] != exact[k]]
    valid = [k for k in overlap if b[k] == exact[k]]
    changed = [k for k in valid if a[k] != b[k]]
    first_by_key = {}
    for name in KEYS:
        different = [k for k in valid if a[k][name] != b[k][name]]
        first_by_key[name] = None
        if not different:
            continue
        start = different[0]
        finite = {k:Decimal(b[k][name])-Decimal(a[k][name]) for k in valid
                  if all(math.isfinite(float(d[k][name])) for d in (a,b))}
        peak = max(finite, key=lambda k: abs(finite[k])) if finite else None
        first_by_key[name] = dict(first=start, d0=a[start][name], d1=b[start][name],
            differing_rows=len(different), last=different[-1],
            delta_at_first=float(finite[start]) if start in finite else None,
            peak_finite_abs=float(abs(finite[peak])) if peak else None, peak_step=peak,
            finite_rows=len(finite), first_gt_one_display_unit=next(
                (k for k, v in finite.items() if abs(v) > (1 if name == "Points" else Decimal("0.00001"))), None))
    early = [i for i in valid if i <= 100]
    initial = (d0["initial"] == d1["initial"] == events["setup"]["points"]
               if d0["initial"] is not None and d1["initial"] is not None and "setup" in events else None)
    first = changed[0] if changed else None
    fault = events["first"]
    return dict(initial_count_match=initial, valid_rows=len(valid), early_rows=len(early),
                first100_match=(not any(i in changed for i in early) if len(early) == 10 else None),
                first100={i:dict(d0=a[i], d1=b[i]) for i in early},
                rejected_d1_display=rejected, not_compared=sorted(EXPECTED-set(valid)),
                first_display_drift=first, differing_rows=len(changed),
                first_pair=[a[first], b[first]] if first else None,
                all_earlier_samples_checked=(all(k in valid for k in range(10, first, 10)) if first else None),
                drift_steps_before_d1_fault=([k for k in changed if k < fault] if fault is not None else None),
                d1_fault_window=({i:dict(d0=a[i], d1=b[i]) for i in valid if abs(i-fault) <= 20}
                                 if fault is not None else None),
                first_by_key=first_by_key, camera_match=None, total_loss_match=None,
                comparison_complete=len(valid) == 1000 and d0["confirmed"] and d1["confirmed"] and
                                    events["full"] and initial is True)


def verify_extra(j, g, n, mode, state, receipt, name):
    score = name in ("author", "fixed23")
    root = g.safe(j/("out/scores" if score else "out/stage")/mode/name/f"scan{n}", j)
    done = g.safe(root/"complete.json", j)
    if not done.is_file():
        return None
    record = read(done)
    wd = g.safe(Path(record["attempt"]), root)
    need(wd.parent == root, "supplemental attempt path")
    files = record["files"]
    for rel, want in files.items():
        need(Path(rel).name == rel and sha(g.safe(wd/rel, wd)) == want, f"{name} file {rel}")
    need("request.json" in files, "missing supplementary request")
    req = read(wd/"request.json")
    need(req["scan"] == n and req["mode"] == mode and req["source"] == state["source"] and
         req["receipt"] == receipt and req["queue"] == QUEUE, "supplemental provenance")
    if score:
        need({"results.json", "distances.json", "exit.json", "evaluate.log", "commands.json",
              "process.json"} <= files.keys() and read(wd/"exit.json")["rc"] == 0, "score proof")
        need(req["score_script"] == SCORE and req["gt_script"] == GT and req["truth"] == g.check(j, n)
             and req["mesh"] == state["mesh"] and req["field"] == state["field"]
             and req["commit"] == state["commit"] and req["protocol"] == record["protocol"] == name and
             req["seed"] == (None if name == "author" else 23) and not req["mask_cull"], "score protocol")
        need(record["mesh"] == state["mesh"]["sha256"] and record["scan"] == n and record["mode"] == mode
             and record["field_bad"] == state["field"]["bad"], "score record identity")
        metric = read(wd/"results.json")
        dist = read(wd/"distances.json")["metrics"]
        need(req["density_mm"] == .2 and req["truncation_mm"] == 20 and req["patch_mm"] == 60 and
             req["workers"] == 2 and req["threads"] == 1 and not req["gpu"], "score settings")
        need(metric == record["results"] and abs(metric["overall"]-dist["keep"]) < 1.e-10 and
             all(abs(metric["mean_"+k]-dist[k]["keep"]) < 1.e-10 for k in ("d2s", "s2d")) and
             all(math.isfinite(v) and 0 <= v < 20 for v in metric.values()) and
             abs(metric["overall"]-(metric["mean_d2s"]+metric["mean_s2d"])/2) < 1e-10, "score equations")
        need(all(dist[k] == record[k] for k in ("F1", "F5", "cap20")), "distance summary")
        return dict(metrics=metric, F1=dist["F1"], F5=dist["F5"], cap20=dist["cap20"], distributions=dist,
                    seconds=read(wd/"exit.json")["stop"]-read(wd/"exit.json")["start"], sha256=sha(done))
    need(req == record["request"] and req["program"] == STAGE and req["stage"] == name
         and req["author"] == state["commit"] and req["monitor"] == state["monitor"], "stage protocol")
    for k in ("field", "mesh"):
        need(req["hashes"][k] == state[k]["sha256"] and req["paths"][k] == state[k]["path"], k)
    for k in ("raw", "cfg", "cameras"):
        need(sha(g.safe(Path(req["paths"][k]), j)) == req["hashes"][k], k)
    need("result.json" in files and read(wd/"result.json") == record["result"], "stage result")
    result = record["result"]
    if name == "source":
        need([e["camera"] for e in result["views"]] == VIEWS, "stage camera order")
        for i in VIEWS:
            need({f"view{i}.npz", f"view{i}.json"} <= files.keys(), "missing source data")
        need([read(wd/f"view{i}.json") for i in VIEWS] == result["views"], "source summary")
    else:
        need(result["post"]["vertices"] == state["mesh"]["vertices"] and
             result["post"]["faces"] == state["mesh"]["faces"], "post-filter counts")
    return dict(result=result, sha256=sha(done), seconds=record["seconds"])


def arm(j, dp, g, q, source, n, mode):
    src = j/f"data/small_overlap/scan{n}"
    root = g.safe(j/f"out/{mode}/scan{n}", j)
    complete = g.safe(root/"complete.json", root)
    attempts = sorted(p.name for p in root.glob("attempt-*") if re.fullmatch(r"attempt-\d+", p.name))
    result = dict(status="unavailable", attempts=attempts, exported=False, extras={}, mode=mode)
    if complete.is_file():
        state = read(complete)
        wd = g.safe(Path(state["attempt"]), root)
        need(wd.name in attempts and wd.parent == root and read(g.safe(wd/"status.json", wd)) == state
             and state["status"] == "exported_unscored", "export receipt")
        result.update(exported=True, receipt=sha(complete))
    else:
        if not attempts:
            return result
        wd = g.safe(root/attempts[-1], root)
        f = g.safe(wd/"status.json", wd)
        if not f.is_file():
            return result
        state = read(f)
    need(state["attempt"] == str(wd) and state["source"] == source and state["scan"] == n
         and state["mode"] == mode and state["commit"] == q.DP_PIN and state["queue"] == QUEUE
         and state["monitor"] == (q.MONITOR if mode == "D1" else None), "training provenance")
    model = wd/"model"
    train = state["train"]
    cmd = train["command"]
    need(len(cmd) >= 5 and cmd[1:3] == ["-u", "-B"] and train["log"] == str(wd/"train.log"), "trainer")
    if mode == "D1":
        cap = g.safe(Path(state["r174"]["driver"]), j)
        need(state["r174"] == dict(driver=str(cap), sha256=CAP, role="capture", seed=0)
             and sha(cap) == CAP, "D1 requires pinned R174 capture, not a plain monitor")
        entry = [str(cap), "_worker"]
        result["capture"] = state["r174"]
    else:
        need("r174" not in state, "D0 driver")
        entry = ["train.py"]
    need(cmd[3:] == entry + q.train_options(src, model), "trainer arguments")
    if "extract" in state:
        need(state["extract"]["command"][1:] == ["-u", "-B", "render_and_mesh_extract.py"]+
             q.mesh_options(n, model), "extraction command")
    train_ok = train.get("rc") == 0
    if result["exported"]:
        need(train_ok and state["extract"]["rc"] == 0 and state["mesh"]["bad"] == 0 and
             state["mesh"]["faces"] > 0 and (mode == "D0" or "trace" in state), "export checks")
    log = g.safe(wd/"train.log", wd)
    raw = log.read_bytes() if log.exists() else b""
    parsed = progress(raw, train_ok)
    result.update(status=state["status"], attempt=str(wd), progress=parsed, train=train,
                  extract=state.get("extract"), error=state.get("error"))
    if mode == "D1":
        result["events"] = d1_events(g.safe(wd/"events.jsonl", wd), wd, state, g, q, dp, train_ok)
    init = {}
    for rel in ("input.ply", "cameras.json"):
        f = g.safe(model/rel, wd)
        if f.is_file() and (train_ok or parsed["initial"]):
            init[rel] = sha(f)
    if train_ok:
        need(set(init) == {"input.ply", "cameras.json"} and init["input.ply"] == sha(src/"mast3r/points.ply"),
             "initial cloud")
        cams = read(model/"cameras.json")
        need(sorted(int(cam["img_name"]) for cam in cams[-3:]) == VIEWS, "last 3 cameras are training views")
        result["camera_file_names"] = [cam["img_name"] for cam in cams]
        result["tensorboard_files_unparsed"] = {p.name:sha(g.safe(p, wd))
                                                for p in model.glob("events.out.tfevents.*")}
        with (model/"input.ply").open("rb") as stream:
            match = re.search(rb"element vertex (\d+)", stream.read(4096))
        need(match and int(match[1]) == parsed["initial"], "initial count")
    result["initial_files"] = init
    for key, rel in (("field", "point_cloud/iteration_10000/point_cloud.ply"),
                     ("mesh", "train/ours_10000/fuse_post.ply")):
        if key not in state and not result["exported"]:
            continue
        f = g.safe(model/rel, wd)
        need(str(f) == state[key]["path"] and sha(f) == state[key]["sha256"], key)
        result[key] = state[key]
    if result["exported"]:
        need(parsed["display"].get(10000, {}).get("Points", str(state["field"]["vertices"])) ==
             str(state["field"]["vertices"]), "last pre-edit count vs saved field")
        for name in ("author", "fixed23", "mesh", "source"):
            try:
                extra = verify_extra(j, g, n, mode, state, result["receipt"], name)
                if extra is not None:
                    result["extras"][name] = extra
            except Exception as ex:
                result.setdefault("invalid_extras", {})[name] = str(ex)
    return result


def cross_check(j, g, result):
    """Use only a separate pair.audit output for this exact capture and log."""
    n = result["scan"]
    a, b, c = result["D0"], result["D1"], result["comparison"]
    t = b["events"]
    root = g.safe(j/f"out/R174/scan{n}", j)
    if not (a["exported"] and b["exported"] and t.get("full")):
        return None
    for p in sorted(root.glob("audit-*.json"), reverse=True):
        other = read(g.safe(p, root))
        u = other["capture"]
        if (u["events"] != t["path"] or u["event_sha256"] != t["sha256"] or
                other.get("d0_field") != a["field"]):
            continue
        x = other["progress"]
        checks = dict(scan=n == other["scan"], data=result["source"] == other["source"],
            field=b["field"] == other["field"], mesh=b["mesh"] == other["mesh"],
            d0_mesh=a["mesh"] == other["d0_mesh"],
            d0=a["progress"]["rows"] == x["d0_rows"], d1=b["progress"]["rows"] == x["d1_rows"],
            missing=c["not_compared"] == x["missing_from_validation"], valid=c["valid_rows"] == x["comparable_rows"],
            drift=c["first_display_drift"] == x["first_observed_difference"] and c["first_pair"] == x["first_pair"],
            changed=c["differing_rows"] == x["rounded_mismatches"],
            early={str(i):v for i,*v in t["early"]} == u["early"], first=t["first"] == u["first"],
            active=t["active"] == u["active"], empty=t["empty_count"] == u["empty"],
            bad=t["bad_steps"] == u["bad_steps"], finite=t["finite_trace"] == u["finite"])
        return dict(file=str(p), sha256=sha(p), agrees=all(checks.values()), checks=checks)
    return None


def scan(j, dp, g, q, n):
    src = g.safe(j/f"data/small_overlap/scan{n}", j)
    h = q.verify_data(src, n)
    result = dict(scan=n, source=h, program=sha(FILE), taken=time.time(), complete=False,
                  d0_limits="Compare the input cloud, camera set, every tenth rounded image_loss, depth_prop, "
                            "gt_normal, depth_smooth and pre-edit count. D0 progress does not show per-step "
                            "camera, total loss, unrounded losses or intermediate drift. A one-unit change in "
                            "the last printed decimal can occur at a rounding boundary. D1 fault timing is "
                            "observational. The optional TensorBoard files are inventoried only.")
    for mode in ("D0", "D1"):
        try:
            result[mode] = arm(j, dp, g, q, h, n, mode)
        except Exception:
            result[mode] = dict(status="invalid", exported=False, extras={}, error=traceback.format_exc())
    a, b = result["D0"], result["D1"]
    if "progress" in a and "events" in b:
        comparison = compare(a["progress"], b["progress"], b["events"])
        comparison["initial_artifacts"] = {k:(a["initial_files"][k] == b["initial_files"][k]
            if k in a["initial_files"] and k in b["initial_files"] else None) for k in ("input.ply", "cameras.json")}
        result["comparison"] = comparison
        if "author" in a["extras"] and "author" in b["extras"]:
            comparison["d1_minus_d0_mm"] = {k:b["extras"]["author"]["metrics"][k]-v
                                            for k, v in a["extras"]["author"]["metrics"].items()}
        if a["exported"] and b["exported"]:
            comparison["same_final_bytes"] = {k:a[k]["sha256"] == b[k]["sha256"] for k in ("field", "mesh")}
        result["audit"] = cross_check(j, g, result)
        if result["audit"] and not result["audit"]["agrees"]:
            result["audit_conflict"] = True
        result["complete"] = bool(comparison["comparison_complete"] and
            not result.get("audit_conflict") and all(comparison["initial_artifacts"].values()) and all(
                x["exported"] and not x.get("invalid_extras") and {"author", "mesh", "source"} <= x["extras"].keys()
                and all("bad" in v for v in x["extras"]["source"]["result"]["views"]) for x in (a,b)))
    return result


def brief(result, detail=False):
    lines = []
    n = result["scan"]
    for mode in ("D0", "D1"):
        row = result[mode]
        if "progress" not in row:
            lines.append(f"{n:3} {mode} {row['status']}")
            if row.get("error"):
                lines.append(row["error"].splitlines()[-1][:76])
            continue
        p = row["progress"]
        f = row.get("field", {})
        t = row.get("events", {})
        extras = row["extras"]
        m = extras.get("author", {}).get("metrics")
        score = f"{m['overall']:.6f}" if m else "-"
        bad = f"{f['bad']}/{f['vertices']}" if f else "-"
        drift = min((x for x in p["first_nonfinite_display"].values() if x is not None), default="-")
        flags = "".join(k[0].upper() for k in ("author", "mesh", "source") if k in extras)
        lines.append(f"{n:3} {mode} rows={p['rows']} nan={drift} bad={bad} CD={score} {flags}")
        if t:
            lines.append(f"  step={t['steps']} first={t['first']} prop={t['active']} empty={t['empty_count']} "
                         f"fork={int('fork' in t)}")
        if row.get("invalid_extras"):
            for k, v in row["invalid_extras"].items():
                lines.append(f"  INVALID {k} {v}"[:76])
        if not detail:
            continue
        seconds = row["train"].get("seconds")
        elapsed = f"{seconds:.1f}" if seconds is not None else "-"
        tb = len(row.get("tensorboard_files_unparsed", {}))
        lines.append(f"  init={p['initial']} train_s={elapsed} done={int(p['confirmed'])} TB={tb}")
        if m:
            lines.append(f"  d2s={m['mean_d2s']:.6f} s2d={m['mean_s2d']:.6f} F1={extras['author']['F1']:.4f}")
        if "mesh" in extras:
            geo = extras["mesh"]["result"]
            for kind in ("raw", "post"):
                w = geo[kind]
                lines.append(f"  {kind} V={w['vertices']} F={w['faces']} C={w['clusters']} mm2={w['area_mm2']:.1f}")
        if "source" in extras:
            for x in extras["source"]["result"]["views"]:
                mass = x.get("bad", {}).get("fg_weight_sum")
                mass = "-" if mass is None else f"{mass:.2f}"
                lines.append(f"  v{x['camera']} z={x['valid']}/{x['valid_after_mask']}/{x['valid_after_trunc']} "
                             f"miss={x['fg_no_alpha']} badW={mass}")
        if t.get("first_empty_step"):
            e = t["first_empty_step"]
            lines.append(f"  empty @{e['step']} v={e['view']} pre={e['metrics']['pre']} num={e['metrics']['numer']}")
            lines.append("  counts=" + ",".join(map(str,e["counts"])))
        if t.get("trigger"):
            e = t["trigger"]
            bad = ",".join(sorted({k.split(".")[0] for k in e["bad"]}))
            lines.append(f"  first @{e['step']} v={e['view']} empty={int(t['first_is_empty'])}")
            lines.append("  bad=" + bad)
    if "comparison" in result:
        c = result["comparison"]
        lines.append(f"{n:3} paired={c['valid_rows']} early={c['early_rows']} match={c['first100_match']} "
                     f"drift={c['first_display_drift']} ready={int(result['complete'])}")
        if detail:
            for key, x in c["first_by_key"].items():
                if x:
                    lines.append(f"  {key} @{x['first']} {x['d0']}->{x['d1']} n={x['differing_rows']}"
                                 f" max={x['peak_finite_abs']}")
            if c["rejected_d1_display"]:
                lines.append(f"  D1 unconfirmed rows={len(c['rejected_d1_display'])}")
            audit = result.get("audit")
            paired = "-" if audit is None else ("OK" if audit["agrees"] else "CONFLICT")
            delta = c.get("d1_minus_d0_mm", {}).get("overall")
            cd = "-" if delta is None else f"{delta:+.6f}"
            before = c["drift_steps_before_d1_fault"]
            count = "-" if before is None else len(before)
            lines.append(f"  audit={paired} dCD={cd} diff_before_D1_fault={count}")
    return [s[i:i+72] for s in lines for i in range(0, len(s), 72)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scans", type=int, nargs="*", default=[122, 65, 83, 110, 40])
    p.add_argument("--detail", action="store_true")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    j = Path(os.environ["J"])
    need(FILE.resolve(strict=True) == FILE and j in FILE.parents and j.resolve(strict=True) == j, "script path")
    g, q = load(j, "GT173", GT), load(j, "Q", QUEUE)
    need(g.roots()[1] == j and sha(g.safe(Path(q.__file__).with_name("r173_monitor.py"), j)) == q.MONITOR,
         "R173 paths")
    dp = g.safe(Path(os.environ["DP"]), j)
    need(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dp, text=True).strip() == q.DP_PIN,
         "author checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=dp, check=True)
    need(sha(g.safe(dp/"train.py", j)) == q.TRAIN and sha(g.safe(dp/"render_and_mesh_extract.py", j)) == q.MESH,
         "author scripts")
    need(len(set(a.scans)) == len(a.scans), "repeated scan")
    dest = g.safe(j/f"out/compare/{time.time_ns()}", j)
    dest.mkdir(parents=True)
    index = dict(program=sha(FILE), start=time.time(), folder=str(dest), scans=a.scans,
                 files={}, incomplete=[], invalid=[], command=sys.argv)
    print("COMPARE", dest, flush=True)
    with (dest/"brief.txt").open("x") as summary:
        for n in a.scans:
            try:
                r = scan(j, dp, g, q, n)
                lines = brief(r, a.detail)
                if not r["complete"]:
                    index["incomplete"].append(n)
                if r.get("audit_conflict") or any(r[k].get("invalid_extras") or r[k]["status"] == "invalid"
                                                   for k in ("D0", "D1")):
                    index["invalid"].append(n)
            except Exception:
                r = dict(scan=n, complete=False, error=traceback.format_exc())
                lines = [f"{n:3} INVALID {r['error'].splitlines()[-1]}"[:76]]
                index["invalid"].append(n)
                index["incomplete"].append(n)
            f = dest/f"scan{n}.json"
            q.save(f, r)
            index["files"][f.name] = sha(f)
            for line in lines:
                print(line, flush=True)
                print(line, file=summary, flush=True)
            q.save(dest/"index.json", index)
    index.update(end=time.time(), brief=sha(dest/"brief.txt"))
    q.save(dest/"index.json", index)
    print("PREVIEW" if index["incomplete"] else "COMPLETE", dest.name, flush=True)
    if index["invalid"] or (a.strict and index["incomplete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
