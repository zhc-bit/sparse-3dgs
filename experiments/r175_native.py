"""R175: fresh DP-GS D0, original 15-scene order and unmodified author CLI.

Source run.env and export Q, GT173, SCORE173 as pinned absolute script paths.
    python -Bu r175_native.py verify
    python -Bu r175_native.py run
    python -Bu r175_native.py score [24 37 ...] [--protocol fixed23]

'run' queues the author's CPU metric after each native export. Repeat 'run'
after a job interruption. Reuse only verified R175 stages. There is no
iteration resume: DP-GS's optional checkpoint omits RNG/occlusion/camera
state. No monitor, repair, change to the seed or extra training arguments.
"""
import argparse
import ast
import csv
from functools import partial
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).absolute()
SCORE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"
BATCH = "e25f69283ff3c1e3d682bc91f890b9498a67abc4dd3692212f6c29c53110d67e"
RNG = "6bf010659a0118efb2248870a9f50114e0752571a9b9941be67a09e3e34d89c5"
ORDER = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
LABEL = "R175-D0"
FIELD = "point_cloud/iteration_10000/point_cloud.ply"
MESH = "train/ours_10000/fuse_post.ply"


def need(value, reason):
    if not value:
        raise ValueError(str(reason))


def configure():
    global s, q, g, j, dp, root, plan, plan_id
    job, scorer = Path(os.environ["J"]), Path(os.environ["SCORE173"])
    for f in (SCRIPT, scorer):
        need(job in f.parents and f.resolve(strict=True) == f, f)
    with scorer.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == SCORE, "score code")
    spec = importlib.util.spec_from_file_location(scorer.stem, scorer)
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    j, dp, g, q = s.configure()
    need([int(k) for k in q.SCANS] == ORDER, "unexpected scan order")
    for name, digest in (("train.py", q.TRAIN), ("render_and_mesh_extract.py", q.MESH),
                         ("scripts/run_dtu_sparse_parallel.py", BATCH), ("utils/general_utils.py", RNG)):
        need(s.sha(g.safe(dp/name, j)) == digest, name)
    root = g.safe(j/"out/R175/D0", j)
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMP=str(j/"tmp"), TEMP=str(j/"tmp"), MPLBACKEND="Agg",
                      PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(g.safe(j/"cache/mpl", j)),
                      TORCH_HOME=str(g.safe(j/"cache/torch", j)),
                      NUMBA_CACHE_DIR=str(g.safe(j/"cache/numba", j)), HF_HOME=str(g.safe(j/"cache/hf", j)))
    plan = dict(round=175, mode="D0", order=ORDER, commit=q.DP_PIN, trainer=q.TRAIN, extractor=q.MESH,
                batch=BATCH, seed_script=RNG, seed_calls=[22, 0], effective_default_seed=0,
                driver=s.sha(SCRIPT), queue=s.QUEUE, scorer=SCORE, evaluator=s.SCRIPTS, gt=s.TRUTH,
                inputs=q.SCANS, camera_ids=[22, 25, 28], overlap="small_overlap",
                truth={str(n): {name: g.GT[name][-1] for name in g.names(n)} for n in ORDER},
                train=q.train_options("SOURCE", "MODEL"),
                extract={str(n): q.mesh_options(n, "MODEL") for n in ORDER},
                primary_score="author", native_mesh=MESH, recovery="validated stage boundaries only")
    plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def freeze_plan(write=False):
    path = g.safe(root/"plan.json", root)
    if write and not path.exists():
        q.save(path, plan)
    need(s.read(path) == plan, "R175 plan mismatch")


def preflight(session, truth):
    report = dict(plan=plan_id, inputs={}, truth={}, errors={}, free_bytes=shutil.disk_usage(j).free)
    for n in ORDER:
        try:
            h = q.verify_data(g.safe(j/f"data/small_overlap/scan{n}", j), n)
            report["inputs"][str(n)] = h
            if truth:
                report["truth"][str(n)] = g.check(j, n)
            print("CHECK", n, h, "truth" if truth else "training", flush=True)
        except Exception as exc:
            report["errors"][str(n)] = repr(exc)
        q.save(session/"preflight.json", report)
    need(not report["errors"], report["errors"])


def gpu_rows(fields):
    result = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields,
                                      "--format=csv,noheader,nounits"], timeout=10, text=True)
    lines = list(csv.reader(result.strip().splitlines(), skipinitialspace=True))
    need(len(lines) == 1, "expected one visible GPU")
    return lines[0]


def telemetry(dest, stop, device):
    """Two-second whole-device samples, not a process or allocator high-water mark."""
    rows, errors = [], []
    with (dest/"gpu.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unix_s", "uuid", "memory_used_MiB", "util_percent", "power_W"])
        while True:
            try:
                row = gpu_rows("uuid,memory.used,utilization.gpu,power.draw")
                need(row[0] == device, "GPU changed")
                rows.append((float(row[1]), float(row[2])))
                writer.writerow([time.time(), *row])
                f.flush()
            except Exception as exc:
                errors.append([time.time(), repr(exc)])
            if stop.wait(2):
                break
    q.save(dest/"gpu.json", dict(samples=len(rows), errors=errors,
           peak_sampled_device_MiB=max((x[0] for x in rows), default=None),
           mean_util_percent=sum(x[1] for x in rows)/len(rows) if rows else None))


def command(n, wd, phase):
    model = wd/"model"
    prefix = [sys.executable, "-u", "-B"]
    if phase == "train":
        return prefix+["train.py"]+q.train_options(j/f"data/small_overlap/scan{n}", model)
    return prefix+["render_and_mesh_extract.py"]+q.mesh_options(n, model)


def state_of(n, wd, phase, folder):
    path = g.safe(folder/"status.json", wd)
    if not path.is_file():
        return None
    state = s.read(path)
    entry = state[phase]
    need(state["plan"] == plan_id and state["scan"] == n and state["attempt"] == str(wd)
         and entry["command"] == command(n, wd, phase)
         and entry["log"] == str(folder/(phase+".log")), "stage mismatch")
    return entry


def stage(n, wd, phase, folder, lock, device, session):
    folder.mkdir()
    state = dict(scan=n, plan=plan_id, attempt=str(wd), session=str(session), device=device)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("R173_", "R174_"))}
    stop = threading.Event()
    sampler = threading.Thread(target=telemetry, args=(folder, stop, device), daemon=True)
    sampler.start()
    try:
        # The subprocess inherits the same flock. If the manager is killed,
        # the GPU remains locked until the real author process also exits.
        process = SimpleNamespace(Popen=partial(subprocess.Popen, pass_fds=(lock.fileno(),),
                                               stdin=subprocess.DEVNULL), STDOUT=subprocess.STDOUT)
        with patch.object(q, "subprocess", process):
            q.execute(dp, folder, state, phase, command(n, wd, phase), env)
    finally:
        stop.set()
        sampler.join()
    return state_of(n, wd, phase, folder)


def validate_cfg(model, n):
    # The unmodified author extractor later calls eval on cfg_args.
    tree = ast.parse(g.safe(model/"cfg_args", model).read_text(), mode="eval").body
    need(isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name)
         and tree.func.id == "Namespace" and not tree.args and all(k.arg for k in tree.keywords), "cfg_args")
    args = {k.arg: ast.literal_eval(k.value) for k in tree.keywords}
    need(args["model_path"] == str(model) and args["source_path"] == str(j/f"data/small_overlap/scan{n}")
         and args["dataset_name"] == "DTU" and args["sfm_type"] == "mast3r_sfm"
         and args["resolution"] == 2 and args["iterations"] == 10000 and args["opacity_decay"]
         and args["depth_smooth_weight"] == 0.03 and args["depth_propagation_iters"] == 10
         and args["start_checkpoint"] is None, "unexpected training configuration")
    need([x.name for x in g.safe(model/"point_cloud", model).iterdir()] == ["iteration_10000"],
         "unexpected additional field iteration")
    cameras = s.read(g.safe(model/"cameras.json", model))
    need(sorted(int(row["img_name"]) for row in cameras) == [22, 25, 28], "camera set")


def trained(n, wd, train):
    model = g.safe(wd/"model", wd)
    need(train["rc"] == 0 and train["command"] == command(n, wd, "train"), "training incomplete")
    validate_cfg(model, n)
    files = ["cfg_args", "input.ply", "cameras.json", "app_model/iteration_10000/app.pth"]
    hashes = {k: s.sha(g.safe(model/k, model)) for k in files}
    need(hashes["input.ply"] == s.sha(g.safe(j/f"data/small_overlap/scan{n}/mast3r/points.ply", j)),
         "initial cloud differs from verified MASt3R input")
    receipt = g.safe(wd/"trained.json", wd)
    field = g.safe(model/FIELD, model)
    if receipt.is_file():
        saved = s.read(receipt)
        need(saved["hashes"] == hashes and saved["plan"] == plan_id and saved["train"] == train
             and saved["field"]["path"] == str(field) and s.sha(field) == saved["field"]["sha256"],
             "sealed training outputs changed")
        return saved["field"]
    info = q.ply_status(field)
    q.save(receipt, dict(plan=plan_id, hashes=hashes, field=info, train=train))
    return info


def validate(n):
    parent = g.safe(root/f"scan{n}", root)
    receipt = g.safe(parent/"complete.json", parent)
    state = s.read(receipt)
    wd = g.safe(Path(state["attempt"]), parent)
    need(wd.parent == parent and wd.name.startswith("attempt-") and
         s.read(g.safe(wd/"status.json", wd)) == state and state["plan"] == plan_id and
         state["round"] == 175 and state["mode"] == "D0" and state["scan"] == n and
         state["monitor"] is None and state["queue"] == s.QUEUE and state["commit"] == q.DP_PIN and
         state["source"] == q.SCANS[str(n)] and state["status"] == "exported_unscored", "R175 receipt")
    for key in ("train", "extract"):
        folder = g.safe(Path(state[key]["log"]), wd).parent
        need(folder.parent == wd and state[key]["rc"] == 0 and state_of(n, wd, key, folder) == state[key]
             and s.sha(folder/(key+".log")) == state["logs"][key], key)
    need(g.safe(wd/"trained.json", wd).is_file() and trained(n, wd, state["train"]) == state["field"],
         "training receipt")
    mesh = g.safe(wd/"model"/MESH, wd)
    need(str(mesh) == state["mesh"]["path"] and s.sha(mesh) == state["mesh"]["sha256"]
         and state["mesh"]["bad"] == 0 and state["mesh"]["faces"] > 0, "native mesh")
    return state


def gpu_record(entry):
    folder = Path(entry["log"]).parent
    summary, table = g.safe(folder/"gpu.json", root), g.safe(folder/"gpu.csv", root)
    return dict(samples=s.read(summary) if summary.exists() else None,
                csv=str(table), sha256=s.sha(table) if table.exists() else None)


def run_one(n, lock, device, session, retry_failed=False):
    parent = g.safe(root/f"scan{n}", root)
    parent.mkdir(exist_ok=True)
    q.verify_data(g.safe(j/f"data/small_overlap/scan{n}", j), n)
    done = g.safe(parent/"complete.json", parent)
    if done.is_file():
        result = validate(n)
        print("CACHED_R175", n, result["attempt"], flush=True)
        return result
    need(shutil.disk_usage(j).free > (4 << 30), "low disk")
    history = sorted(parent.glob("attempt-*"))
    wd = g.safe(history[-1], parent) if history else None
    train = None
    if wd:
        need(not any(f.is_symlink() for f in wd.rglob("*")), "symlink in previous run")
        train = state_of(n, wd, "train", wd/"train")
        if train and train.get("rc", 0) > 0:
            need(retry_failed, f"explicit train failure retained at {wd}")
    if train is None or train.get("rc") != 0:
        prior = str(wd) if wd else None
        wd = g.safe(parent/f"attempt-{time.time_ns()}", parent)
        wd.mkdir()
        q.save(wd/"start.json", dict(plan=plan_id, scan=n, time=time.time(),
               prior=prior, retry_failed=retry_failed, source=q.SCANS[str(n)], command=command(n, wd, "train")))
        train = stage(n, wd, "train", wd/"train", lock, device, session)
    field = trained(n, wd, train)
    exports = sorted(wd.glob("extract-*"))
    extract = state_of(n, wd, "extract", exports[-1]) if exports else None
    if extract is None or extract.get("rc") != 0:
        if extract and extract.get("rc", 0) > 0:
            need(retry_failed, f"explicit extraction failure retained at {wd}")
        # Preserve partial extraction products before the author writes the
        # same filenames. The source, trained model and logs stay in place.
        old = g.safe(wd/"model/train", wd)
        if old.exists():
            old.rename(g.safe(wd/f"partial-mesh-{time.time_ns()}", wd))
        extract = stage(n, wd, "extract", wd/f"extract-{time.time_ns()}", lock, device, session)
    mesh = q.ply_status(g.safe(wd/"model"/MESH, wd))
    need(mesh["faces"] and mesh["bad"] == 0, "unusable author mesh")
    state = dict(round=175, plan=plan_id, mode="D0", scan=n, source=q.SCANS[str(n)], commit=q.DP_PIN,
                 monitor=None, queue=s.QUEUE, attempt=str(wd), train=train, extract=extract,
                 field=field, mesh=mesh, status="exported_unscored", start=train["start"], end=extract["end"],
                 gpu=dict(train=gpu_record(train), extract=gpu_record(extract)),
                 logs={key: s.sha(g.safe(Path(st["log"]), wd)) for key, st in (("train", train), ("extract", extract))})
    need(trained(n, wd, train) == field, "field changed during extraction")
    q.save(wd/"status.json", state)
    q.save(done, state)
    print("EXPORTED_R175", n, "field_bad", field["bad"], "faces", mesh["faces"], done, flush=True)
    return state


def score_request(n, protocol):
    state = validate(n)
    need(q.verify_data(g.safe(j/f"data/small_overlap/scan{n}", j), n) == state["source"], "input changed")
    return dict(scan=n, mode=LABEL, protocol=protocol, seed=None if protocol == "author" else 23,
                source=state["source"], field=state["field"], mesh=state["mesh"],
                receipt=s.sha(root/f"scan{n}/complete.json"), plan=plan_id, truth=g.check(j, n),
                commit=q.DP_PIN, scripts=s.SCRIPTS, queue=s.QUEUE, gt_script=s.TRUTH,
                score_script=SCORE, adapter=s.sha(SCRIPT), density_mm=0.2, truncation_mm=20,
                patch_mm=60, mask_cull=False, workers=2, threads=1, gpu=False)


def score_one(n, protocol, worker=None):
    import fcntl
    req = score_request(n, protocol)
    with patch.object(s, "inputs", lambda *unused: req), patch.object(s, "SCRIPT", SCRIPT):
        if worker:
            wd = g.safe(worker, j/f"out/scores/{LABEL}/{protocol}/scan{n}")
            return s.measure(j, dp, g, q, wd, n, LABEL, protocol)
        with g.safe(j/"logs/dtu-score.lock", j).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            s.score(j, dp, g, q, n, LABEL, protocol)


def submit_score(n, session):
    cmd = [sys.executable, "-Bu", str(SCRIPT), "score", str(n), "--protocol", "author"]
    log = session/f"score-{n}.log"
    with log.open("xb") as f:
        proc = subprocess.Popen(cmd, cwd=dp, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"))
    q.save(session/f"score-{n}.json", dict(pid=proc.pid, command=cmd, log=str(log), start=time.time()))
    return proc


def run(session, retry_failed):
    import fcntl
    jobs, errors = {}, []
    status = dict(session=str(session), plan=plan_id, start=time.time(), pid=os.getpid(),
                  argv=sys.argv, exported=[], scored=[], errors=errors)
    q.save(session/"run.json", status)
    with g.safe(j/"logs/r173.lock", j).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze_plan(write=True)
        preflight(session, False)
        gpu = gpu_rows("uuid,name,memory.total,driver_version")
        status.update(gpu=gpu, python=sys.version, torch=importlib.metadata.version("torch"),
                      run_env=s.sha(g.safe(j/"run.env", j)))
        q.save(session/"run.json", status)
        for n in ORDER:
            try:
                run_one(n, lock, gpu[0], session, retry_failed)
                status["exported"].append(n)
                jobs[n] = submit_score(n, session)
            except Exception as ex:
                errors.append([n, repr(ex)])
                traceback.print_exc()
            q.save(session/"run.json", status)
    for n, proc in jobs.items():
        rc = proc.wait()
        path = session/f"score-{n}.json"
        q.save(path, dict(s.read(path), rc=rc, observed_end=time.time()))
        if rc:
            errors.append([n, "score", rc])
        else:
            status["scored"].append(n)
        q.save(session/"run.json", status)
    status.update(end=time.time(), rc=int(bool(errors)))
    q.save(session/"run.json", status)
    print("R175", len(status["exported"]), "exports", len(status["scored"]), "author scores",
          "failures", errors, session, flush=True)
    return status["rc"]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action", choices=("verify", "run", "score", LABEL))
    a.add_argument("scans", type=int, nargs="*")
    a.add_argument("--protocol", choices=("author", "fixed23"), default="author")
    a.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    a.add_argument("--retry-failed", action="store_true",
                   help="retry diagnosed infrastructure failures only; never replaces a valid result")
    args = a.parse_args()
    need(len(set(args.scans)) == len(args.scans) and set(args.scans) <= set(ORDER), "scene list")
    need((args.action == LABEL) == bool(args.worker), "worker context")
    need(args.action == "run" or not args.retry_failed, "invalid retry")
    configure()
    if args.action in ("score", LABEL):
        freeze_plan()
        if args.worker:
            n, = args.scans
            score_one(n, args.protocol, args.worker)
            return 0
        failed = []
        for n in args.scans or ORDER:
            try:
                score_one(n, args.protocol)
            except Exception:
                traceback.print_exc()
                failed.append(n)
        if failed:
            raise SystemExit(f"failed scores {failed}")
        return 0
    need(not args.scans and args.protocol == "author", "fixed original R175 sequence")
    session = g.safe(root/f"{args.action}-{time.time_ns()}", root)
    session.mkdir()
    print("R175", args.action, plan_id, session, flush=True)
    rc = 1
    try:
        if args.action == "verify":
            q.save(session/"candidate.json", plan)
            preflight(session, True)
            rc = 0
        else:
            rc = run(session, args.retry_failed)
        return rc
    finally:
        q.save(session/"exit.json", dict(pid=os.getpid(), time=time.time(), rc=rc))


if __name__ == "__main__":
    raise SystemExit(main())
