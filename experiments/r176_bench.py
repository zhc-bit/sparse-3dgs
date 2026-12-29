"""R176 single-device timing and telemetry, independent of the algorithm.

    python -Bu r176_bench.py plan --method Pile --mode cold
    python -Bu r176_bench.py run --method Pile --mode cold [--limit 1]
    python -Bu r176_bench.py summary --method Pile --mode cold [--cd-json /.../scores.json]

Source run.env and export V, J, WORKER176 (absolute) and WORKER176_SHA.
Compile separately first. 'cold' launches a fresh process per job. Other
modes use one process per invocation. No ground-truth code runs here.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics as stats
import subprocess
import sys
import threading
import time

THIS = Path(__file__).absolute()
SCANS = (24, 37, 40, 106, 55, 63, 65, 69, 83, 97, 105, 110, 114, 118, 122)
SIX = (55, 63, 65, 69, 83, 97)
ADAPTER = "538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b"
INVENTORY = "7bd6ed555f496cf874e530e3168d2ae6476ca1967ab23c71bde8dc6a0e0d4b39"
PROTOCOL = "R176-Native-1600x1200-v1"
MIB = 1 << 20
GIB = 1 << 30
INTERVAL = .5


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def local(root, p):
    need(root in p.parents and p.is_absolute() and p.resolve() == p, p)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False)


def save(p, data):
    # Publish by hard link. Never replace a receipt, even on recovery.
    pending = p.with_name(f".write-{time.time_ns()}-{p.name}")
    with pending.open("xb") as f:
        f.write((encode(data)+"\n").encode())
        f.flush()
        os.fsync(f.fileno())
    os.link(pending, p)
    pending.unlink()


def jobs(method, mode):
    need(method == "Pile" or (method, mode) == ("K5", "cold"), "K5: cold only")
    seq = SCANS if method == "Pile" else SIX
    out = []
    for i in range(3 if mode in ("cold", "resident") else 1):
        k = i * (len(seq)//3)
        out.extend(dict(scan=n, repeat=i+1) for n in seq[k:]+seq[:k])
    return out


def key(job):
    return f"scan{job['scan']}-r{job['repeat']}"


def input_seal(j):
    d = local(j, j/"pile/inputs176")
    seal = local(d, d/"sealed.json")
    s = load(seal)
    need(s["inventory"] == INVENTORY == sha(local(j, j/"mirror-inventory.json"))
         and s["protocol"] == PROTOCOL and s["script"] == ADAPTER
         and set(s["scans"]) == set(map(str, SCANS)), "input seal")
    for n in SCANS:
        p = local(d, d/f"scan{n}.checks.json")
        q = load(p)
        need(s["scans"][str(n)] == sha(p) and q["scan"] == n and q["protocol"] == PROTOCOL
             and q["views"] == [22, 25, 28] and q["native"] == [1600, 1200]
             and q["manifest"] == sha(local(d, d/f"scan{n}.json"))
             and q["inventory"] == INVENTORY and q["script"] == ADAPTER, f"scan{n} proof")
    return sha(seal)


def workspace():
    v, j = Path(os.environ["V"]), Path(os.environ["J"])
    need(__debug__ and v.name == "VRLab" and v.is_absolute() and v == v.resolve(strict=True)
         and j.parent == v and local(v, j).is_dir(), "workspace")
    if os.name == "nt":
        need(v.drive.upper() == "D:", "D drive only")
    local(j, THIS)
    for name in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR"):
        local(j, Path(os.environ[name]))
    worker = local(j, Path(os.environ["WORKER176"]))
    need(sha(worker) == os.environ["WORKER176_SHA"], "worker digest")
    return j, worker


def identity(j, worker):
    return dict(benchmark=sha(THIS), worker=sha(worker), protocol=PROTOCOL,
                inputs=input_seal(j), run_env=sha(local(j, j/"run.env")),
                python=sys.version, interpreter=sys.executable, precompiled=True,
                gpu_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                thread_env={k: os.environ.get(k) for k in
                            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})


@contextlib.contextmanager
def locks(j):
    import fcntl
    with contextlib.ExitStack() as stack:
        files = []
        for name in ("r173.lock", "dtu-score.lock"):
            f = stack.enter_context(local(j, j/"logs"/name).open("a"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            files.append(f.fileno())
        yield tuple(files)


def size(p):
    total = 0
    for folder, subdirs, names in os.walk(p):
        for name in names:
            try:
                total += (Path(folder)/name).lstat().st_size
            except FileNotFoundError:
                pass  # transient scratch file
    return total


def budget(j, a, count):
    used = size(local(j, j/"out/R176"))
    free = shutil.disk_usage(j).free
    reserve = int(a.reserve_gib*GIB)
    cap = int(a.capacity_gib*GIB)
    projected = count * (min(32, a.per_job_mib) if a.mode == "fps" else a.per_job_mib) * MIB
    return dict(used=used, free=free, cap=cap, reserve=reserve, projected=projected,
                ok=min(cap-used, free) >= reserve+projected)


def smi(kind, fields):
    raw = subprocess.check_output(["nvidia-smi", "--query-"+kind+"="+fields,
                                   "--format=csv,noheader,nounits"], timeout=8, text=True)
    return list(csv.reader(raw.strip().splitlines(), skipinitialspace=True))


def device():
    rows = smi("gpu", "uuid,name,driver_version,memory.total")
    need(len(rows) == 1 and len(rows[0]) == 4, "one GPU required")
    return dict(zip(("uuid", "model", "driver", "total_MiB"), rows[0]))


def number(v):
    try:
        n = float(v)
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def sample(j, folder, scratch, uuid):
    start = time.monotonic_ns()
    rows = smi("gpu", "uuid,memory.used,utilization.gpu,clocks.current.sm,clocks.current.memory,power.draw")
    need(len(rows) == 1 and len(rows[0]) == 6 and rows[0][0] == uuid, "GPU changed")
    info = dict(zip(("device_mib", "busy_pct", "sm_mhz", "memory_mhz", "watts"), map(number, rows[0][1:])))
    gpu_ns = time.monotonic_ns()
    procs = smi("compute-apps", "gpu_uuid,pid,used_memory")
    pid_mib = {}
    for gid, pid, used in procs:
        need(gid == uuid and pid.isdigit(), "GPU process identity")
        pid_mib[pid] = number(used)
    usage = shutil.disk_usage(j).free
    return dict(begin_ns=start, gpu_ns=gpu_ns, ts_ns=time.monotonic_ns(), unix_ns=time.time_ns(),
                free=usage, attempt_bytes=size(folder), tmp_bytes=size(scratch),
                pid_mib=pid_mib, **info)


def watch(j, folder, scratch, uuid, limits, proc, stop, samples, errors):
    with (folder/"samples.jsonl").open("x", encoding="utf8") as f:
        while not stop.is_set():
            try:
                snap = sample(j, folder, scratch, uuid)
                samples.append(snap)
                print(encode(snap), file=f, flush=True)
                if min(snap["free"], limits["cap"]-limits["used"]-snap["attempt_bytes"]) < limits["reserve"]:
                    errors.append("space reserve reached")
                    proc.terminate()
                    return
            except Exception as ex:
                errors.append(repr(ex))
                print(encode(dict(unix_ns=time.time_ns(), error=repr(ex))), file=f, flush=True)
            stop.wait(INTERVAL)


def sample_stats(rows, pid, baseline):
    def peak(name):
        return max((s[name] for s in rows if s[name] is not None), default=None)
    pids = sorted({p for s in rows for p in s["pid_mib"]})
    mem = [v for s in rows for v in s["pid_mib"].values() if v is not None]
    return dict(count=len(rows), pids=pids, same_pid=pids == [str(pid)],
                process_mib_peak=max(mem, default=None) if len(pids) == 1 else None,
                device_mib_peak=peak("device_mib"), sm_mhz_peak=peak("sm_mhz"),
                tmp_bytes_peak=peak("tmp_bytes"), attempt_bytes_peak=peak("attempt_bytes"),
                fs_delta_peak=max([0]+[baseline-s["free"] for s in rows]))


def receipt(folder, method, mode, job, refs):
    p = local(folder, folder/"products"/key(job)/"receipt.json")
    info = load(p)
    for k, v in dict(job, mode=mode, method=method).items():
        need(k not in info or info[k] == v, ("receipt identity", k))
    def positive(x):
        return type(x) in (int, float) and math.isfinite(x) and x > 0
    need(positive(info["seconds"]) and all(type(info[k]) is int and info[k] >= 0
         for k in ("allocated", "reserved", "model_bytes")), "receipt metrics")
    need(info["reserved"] >= info["allocated"], "allocator values")
    if mode == "fps":
        ref = refs[str(job["scan"])]
        need(all(info[k] == ref[k] for k in ("field_sha", "mesh_sha")), "FPS reference changed")
        t = info["render_seconds"]
        need(len(t) == 3 and all(positive(x) for x in t) and positive(info["fps"])
             and math.isclose(75/sum(t), info["fps"], rel_tol=1e-5), "FPS protocol")
        asset = ref["path"]
    else:
        d = local(p.parent, p.parent/method)
        asset = str(d)
        need(info["mesh_sha"] == sha(local(d, d/"surface.ply"))
             and info["field_sha"] == sha(local(d, d/"field.json")), "product SHA")
        f = load(d/"field.json")
        need(f["files"] == {k: sha(local(d, d/k)) for k in ("geometry.npz", "angles.bin")},
             "field data SHA")
        need(info["model_bytes"] == sum((d/k).stat().st_size for k in
             ("geometry.npz", "angles.bin", "field.json")), "field bytes")
    return dict(receipt=str(p), receipt_sha=sha(p), data=info, asset=asset)

def event(line, received, t, folder):
    parts = line.strip().split()
    if not parts or parts[0] not in (b"READY176", b"DONE176"):
        return None
    if parts[0] == b"READY176":
        need(len(parts) == 1 and not t["done"] and not t.get("ready_ns"), "unexpected READY176")
        t["ready_ns"] = received
        return dict(ready_ns=received)
    need(len(parts) == 4, "malformed DONE176")
    n, r, ts = map(int, parts[1:])
    prev = t["done"][-1]["finish_ns"] if t["done"] else t["start_ns"]
    idx = len(t["done"])
    need(idx < len(t["jobs"]) and dict(scan=n, repeat=r) == t["jobs"][idx], "wrong order")
    need(prev < ts <= received, "worker timestamp is not monotonic")
    need(t["mode"] != "resident" or "ready_ns" in t, "resident model was not ready")
    p = folder/"products"/key(t["jobs"][idx])/"receipt.json"
    need(local(folder, p).is_file(), "receipt not written before DONE176")
    row = dict(scan=n, repeat=r, finish_ns=ts, received_ns=received)
    t["done"].append(row)
    return row


def launch(j, worker, a, folder, group, ids, gpu, limits, refs, fds):
    output = folder/"products"
    scratch = folder/"scratch"
    for d in (output, scratch):
        d.mkdir()
    job_file = folder/"jobs.json"
    save(job_file, group)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    env.pop("R176_REFERENCE_JSON", None)
    if refs:
        save(folder/"references.json", refs)
        env["R176_REFERENCE_JSON"] = str(folder/"references.json")
    cmd = [sys.executable, "-Bu", str(worker), "--mode", a.mode, "--method", a.method,
           "--root", str(output), "--jobs", str(job_file)]
    need(sha(worker) == ids["worker"] and sha(THIS) == ids["benchmark"], "code changed")
    baseline = sample(j, folder, scratch, gpu["uuid"])
    need(not baseline["pid_mib"], "occupied GPU, see nvidia-smi")
    record = dict(jobs=group, mode=a.mode, method=a.method, gpu=gpu, ids=ids,
                  budget=limits, command=cmd, baseline=baseline, started_unix_ns=time.time_ns())
    save(folder/"request.json", record)
    t = dict(record, done=[], errors=[], telemetry_errors=[])
    stop, samples = threading.Event(), []
    print("LAUNCH", a.method, a.mode, key(group[0]), len(group), folder, flush=True)
    with (folder/"stdout.log").open("xb") as out, (folder/"stderr.log").open("xb") as err, \
            (folder/"events.jsonl").open("x", encoding="utf8") as events:
        t["start_ns"] = time.monotonic_ns()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                env=env, cwd=j, pass_fds=fds)
        t["pid"] = proc.pid
        thread = threading.Thread(target=watch, daemon=True, args=(
            j, folder, scratch, gpu["uuid"], limits, proc, stop, samples, t["telemetry_errors"]))
        thread.start()
        try:
            with proc.stdout:
                for raw in proc.stdout:
                    observed = time.monotonic_ns()
                    out.write(raw)
                    out.flush()
                    for line in raw.splitlines():
                        item = event(line, observed, t, folder)
                        if item is not None:
                            print(encode(item), file=events, flush=True)
                            print("EVENT", item, flush=True)
        except BaseException as exc:
            t["errors"].append(repr(exc))
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        finally:
            t["rc"] = proc.wait()
            t["exit_ns"] = time.monotonic_ns()
            stop.set()
            thread.join()
            t["sample_digest"] = sha(folder/"samples.jsonl")
            t["events_digest"] = sha(folder/"events.jsonl")
            t["sampled"] = sample_stats(samples, proc.pid, baseline["free"])
            if len(t["sampled"]["pids"]) > 1:
                t["telemetry_errors"].append("multiple GPU process IDs")
            if t["rc"] or len(t["done"]) != len(group):
                t["errors"].append(f"incomplete process rc={t['rc']} markers={len(t['done'])}/{len(group)}")
            t["scratch_final_bytes"] = size(scratch)
            save(folder/"status.json", t)
    return t, samples


def validated_rows(folder, t, samples, refs):
    previous = t["start_ns"]
    digest = sha(folder/"status.json")
    for pos, done in enumerate(t["done"]):
        job = t["jobs"][pos]
        need(job == {k: done[k] for k in ("scan", "repeat")}, "observation mismatch")
        proof = receipt(folder, t["method"], t["mode"], job, refs)
        end = done["finish_ns"]
        need(previous < end <= done["received_ns"] <= t["exit_ns"], "marker order")
        cold = t["mode"] == "cold"
        inner = proof["data"]["seconds"]
        need(inner <= (end-previous)/1e9+.01, "worker seconds outside process interval")
        begin = t["start_ns"] if cold else max(previous, end-round(inner*1e9))
        use = [s for s in samples if begin <= s["gpu_ns"] <= end]
        yield dict(**job, **proof, attempt=str(folder), status_sha=digest, rc=t["rc"],
                   finish_ns=end, measured_seconds=(end-begin)/1e9 if cold else inner,
                   exit_tail_seconds=(t["exit_ns"]-end)/1e9 if pos+1 == len(t["done"]) else None,
                   marker_delay_seconds=(done["received_ns"]-end)/1e9, pid=t["pid"],
                   sampled=sample_stats(use, t["pid"], t["baseline"]["free"]),
                   issues=t["errors"]+t["telemetry_errors"])
        previous = end


def commit(d, folder, t, samples, refs, seq, rows, write):
    need(t["jobs"] == seq[len(rows):len(rows)+len(t["jobs"])], "attempt order")
    if t["mode"] == "cold":
        need(len(t["jobs"]) == 1, "multiple cold scenes")
    if refs:
        need(load(local(folder, folder/"references.json")) == refs, "FPS source mapping")
    for row in validated_rows(folder, t, samples, refs):
        dst = local(d, d/"records"/(key(row)+".json"))
        if write and not dst.exists():
            save(dst, row)
        need(load(dst) == row, f"changed receipt or timing {dst}")
        rows.append(row)


def history(d, ids, gpu, method, mode, refs, write):
    seq, rows, interrupted = jobs(method, mode), [], []
    for folder in sorted(d.glob("attempt-*")):
        path = local(d, folder/"status.json")
        if not path.is_file():
            interrupted.append(str(folder))
            continue
        t = load(path)
        need(t["mode"] == mode and t["method"] == method and t["gpu"] == gpu
             and t["ids"] == ids and load(local(folder, folder/"jobs.json")) == t["jobs"]
             and t["events_digest"] == sha(local(folder, folder/"events.jsonl"))
             and t["sample_digest"] == sha(local(folder, folder/"samples.jsonl")), "history changed")
        if t["errors"]:
            interrupted.append(str(folder))
        samples = [q for line in (folder/"samples.jsonl").read_bytes().splitlines()
                   if "error" not in (q := json.loads(line))]
        commit(d, folder, t, samples, refs, seq, rows, write)
    need({p.stem for p in (d/"records").glob("*.json")} == set(map(key, rows)), "orphan records")
    return rows, interrupted


def references(base, ids, gpu, mode):
    if mode != "fps":
        return {}
    d = local(base, base/"Pile/cold")
    rows, _ = history(d, ids, gpu, "Pile", "cold", {}, False)
    refs = {str(q["scan"]): dict(path=q["asset"], mesh_sha=q["data"]["mesh_sha"],
                                field_sha=q["data"]["field_sha"]) for q in rows if q["repeat"] == 1}
    need(set(refs) == set(map(str, SCANS)), "finish the first cold pass before FPS")
    return refs

def percentile(values, p):
    values = sorted(values)
    x = (len(values)-1)*p
    i = int(x)
    return values[i] + (x-i)*(values[math.ceil(x)]-values[i])


def timing(values):
    by_scan = {}
    for (scan, repeat), v in values.items():
        by_scan.setdefault(str(scan), []).append(v)
    groups = {n: dict(values=v, mean=stats.mean(v), median=stats.median(v))
              for n, v in by_scan.items()}
    slow = max(values, key=values.get)
    return dict(by_scan=groups, mean_scene_medians=stats.mean(x["median"] for x in groups.values()),
                mean_scene_means=stats.mean(x["mean"] for x in groups.values()),
                mean_repeats=stats.mean(values.values()), p90_repeats=percentile(values.values(), .90),
                slowest_repeat=dict(scan=slow[0], repeat=slow[1], seconds=values[slow]),
                slowest_median_scan=int(max(groups, key=lambda k: groups[k]["median"])))


def geometry(path, rows):
    scores = load(path)
    need(isinstance(scores, list) and len(scores) == len(rows), "need one CD per cold run")
    expected = {(q["scan"], q["repeat"]): q["data"]["mesh_sha"] for q in rows}
    values = {}
    for rec in scores:
        k = rec["scan"], rec["repeat"]
        cd = rec["cd_mm"]
        need(k in expected and rec["mesh_sha"] == expected[k] and k not in values
             and type(cd) in (int, float) and math.isfinite(cd) and cd >= 0, "CD identity")
        values[k] = cd
    groups = {str(n): [values[n, r] for r in (1, 2, 3)] for n in SCANS}
    ranges = {n: max(v)-min(v) for n, v in groups.items()}
    r = percentile(ranges.values(), .95)
    return dict(sha=sha(path), cd_mm=groups, first_pass_mean_mm=stats.mean(x[0] for x in groups.values()),
                ranges_mm=ranges, r_mm=r, delta_mm=max(.005, r))


def report(a, rows, interrupted, gpu):
    seq = jobs(a.method, a.mode)
    need(list(map(key, rows)) == list(map(key, seq[:len(rows)])), "selection changed")
    complete = len(seq) == len(rows)
    sessions = sorted({q["attempt"] for q in rows})
    flags = {key(q): q["issues"] for q in rows if q["issues"]}
    res = dict(method=a.method, mode=a.mode, gpu=gpu, done=len(rows), expected=len(seq),
               complete=complete, interrupted=interrupted, issues=flags, processes=len(sessions),
               missing=list(map(key, seq[len(rows):])), precompiled=True,
               sampling="nominal 0.5s plus probe latency, sampled peaks only",
               quantile="linear interpolation at (n-1)*p", records=[
                   dict(job=key(q), receipt=q["receipt"], seconds=q["measured_seconds"],
                        mesh_sha=q["data"]["mesh_sha"], field_sha=q["data"]["field_sha"],
                        model_bytes=q["data"]["model_bytes"], allocated=q["data"]["allocated"],
                        reserved=q["data"]["reserved"], sampled=q["sampled"]) for q in rows])
    if a.mode == "resident":
        res["single_resident_session"] = len(sessions) == 1 and complete
    if a.cd_json is not None:
        need(complete and a.method == "Pile" and a.mode == "cold", "CD requires 45 Pile cold runs")
        res["geometry"] = geometry(a.cd_json, rows)
    if not complete:
        return res
    if a.mode in ("cold", "resident"):
        scores = {(q["scan"], q["repeat"]): q["measured_seconds"] for q in rows}
        res["seconds"] = timing(scores)
        res["distinct_digests"] = {str(n): {k: len({q["data"][k] for q in rows if q["scan"] == n})
                                           for k in ("mesh_sha", "field_sha")}
                                   for n, _ in scores}
        if (a.method, a.mode) == ("Pile", "cold"):
            res["below_30s_by_scene_means"] = res["seconds"]["mean_scene_means"] < 30
    elif a.mode == "fps":
        times = {str(q["scan"]): q["data"]["render_seconds"] for q in rows}
        rates = {n: 75/sum(v) for n, v in times.items()}
        res["render"] = dict(render_seconds=times, fps=rates, mean_scan_fps=stats.mean(rates.values()),
                             pooled_fps=len(rows)*75/sum(map(sum, times.values())),
                             resolution=[1600, 1200], views=25, warmups=2, synchronized_passes=3)
    # Profile timings stay in the worker's own receipts for separate stage analysis.
    return res


def run(a, j, worker, ids, fds):
    base = local(j, j/"out/R176"/a.cohort)
    d = local(base, base/a.method/a.mode)
    p = local(base, base/"identity.json")
    if a.action == "run":
        local(d, d/"records").mkdir(parents=True, exist_ok=True)
        gpu = device()
        if not p.exists():
            save(p, dict(gpu=gpu, ids=ids))
        need(load(p) == dict(gpu=gpu, ids=ids), "cohort identity changed")
    else:
        plan = load(p)
        need(plan["ids"] == ids and d.is_dir(), "wrong cohort")
        gpu = plan["gpu"]
    refs = references(base, ids, gpu, a.mode)
    rows, interrupted = history(d, ids, gpu, a.method, a.mode, refs, a.action == "run")
    if a.action == "summary":
        print(encode(report(a, rows, interrupted, gpu)))
        return 0
    seq = jobs(a.method, a.mode)
    pending = seq[len(rows):][:a.limit]
    groups = [[q] for q in pending] if a.mode == "cold" else ([pending] if pending else [])
    for group in groups:
        folder = local(d, d/f"attempt-{len(rows):03}-{time.time_ns()}")
        folder.mkdir()
        limits = budget(j, a, len(group))
        save(folder/"space.json", limits)
        need(limits["ok"], f"insufficient space, split with --limit or check quota: {limits}")
        t, samples = launch(j, worker, a, folder, group, ids, gpu, limits, refs, fds)
        commit(d, folder, t, samples, refs, seq, rows, True)
        need(not t["errors"], (folder, t["errors"]))
        if t["telemetry_errors"]:
            print("REVIEW TELEMETRY", folder, t["telemetry_errors"], flush=True)
    print("PROGRESS", len(rows), "/", len(seq), "attempt issues", len(interrupted), d, flush=True)
    return 0


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "summary"))
    p.add_argument("--method", choices=("Pile", "K5"), default="Pile")
    p.add_argument("--mode", choices=("cold", "resident", "profile", "fps"), required=True)
    p.add_argument("--cohort", default="main")
    p.add_argument("--limit", type=int, help="run only the next N jobs in the fixed order")
    p.add_argument("--capacity-gib", type=float, default=80, help="total space assigned to R176 including reserve")
    p.add_argument("--reserve-gib", type=float, default=8)
    p.add_argument("--per-job-mib", type=int, default=384, help="estimated peak per retained export")
    p.add_argument("--cd-json", type=Path, help="array of {scan,repeat,mesh_sha,cd_mm} from independent scoring")
    a = p.parse_args(argv)
    need(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", a.cohort), "cohort")
    need(a.limit is None or (a.action == "run" and a.limit > 0), "--limit")
    need(a.cd_json is None or a.action == "summary", "--cd-json")
    need(0 < a.reserve_gib < a.capacity_gib < math.inf and a.per_job_mib > 0, "space limits")
    jobs(a.method, a.mode)
    return a


def main():
    a = parse()
    if a.action == "plan":
        seq = jobs(a.method, a.mode)
        print(encode(dict(method=a.method, mode=a.mode, jobs=seq, count=len(seq),
                          estimated_mib=len(seq)*(min(32, a.per_job_mib) if a.mode == "fps" else a.per_job_mib),
                          precompiled=True)))
        return 0
    j, worker = workspace()
    ids = identity(j, worker)
    if a.cd_json is not None:
        local(j, a.cd_json)
    if a.action == "summary":
        return run(a, j, worker, ids, ())
    with locks(j) as fds:
        return run(a, j, worker, ids, fds)


if __name__ == "__main__":
    sys.exit(main())
