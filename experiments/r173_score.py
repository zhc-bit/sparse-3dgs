"""CPU-only, post-export DP-GS evaluation. Preserve the author's mesh and sampling.

After run.env, set Q to the verified queue file and GT173 to r173_score_truth.py.
    python -Bu r173_score.py D0 122 65 83 110 40 --wait 7200
    python -Bu r173_score.py D1 122 --protocol fixed23

The default is one unseeded author evaluation per scan. The optional fixed23
run uses the same author code with seed 23 for a separate sensitivity check.
It is not the validated historical GPU evaluator. Both paths cap the CPU pool
at two workers and keep BLAS/OpenMP threads at one. No training code is run.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from unittest.mock import patch


SCRIPT = Path(__file__).absolute()
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
TRUTH = "9e96f60d28f605adc3f9da34ae90c9bec405ce3a736f99d47ffe8137cff77982"
SCRIPTS = {
    "evaluate_single_scene.py": "b87b74679cd8c601e8f855f113f864ecf232b876464480ca2928edf255ae0227",
    "render_utils.py": "7c13e8787bf87de8c4d9d94a0d4d0bd7852ebe3e2eb10ce7b8ac30c6664af4c9",
    "eval.py": "dd7ebac8d34799e81afb72892db9d81cc736ec807630ed3598c9222a0a436596",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def load(j, key, name, h):
    p = Path(os.environ.get(key, SCRIPT.with_name(name)))
    require(p.is_absolute() and j in p.parents and p.resolve(strict=True) == p and sha(p) == h, p)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def configure():
    j = Path(os.environ["J"])
    require(j.resolve(strict=True) == j and j in SCRIPT.parents and SCRIPT.resolve(strict=True) == SCRIPT,
            "script location")
    g = load(j, "GT173", "r173_score_truth.py", TRUTH)
    require(g.roots()[1] == j, "job mismatch")
    q = load(j, "Q", "r173_queue.py", QUEUE)
    dp = g.safe(Path(os.environ["DP"]), j)
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dp, text=True).strip() == q.DP_PIN,
            "DP-GS checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=dp, check=True)
    for name, h in SCRIPTS.items():
        require(sha(g.safe(dp / "scripts/dtu_eval" / name, j)) == h, name)
    return j, dp, g, q


def inputs(j, dp, g, q, n, mode, protocol):
    source = j / f"data/small_overlap/scan{n}"
    root = j / f"out/{mode}/scan{n}"
    receipt = g.safe(root / "complete.json", j)
    state = read(receipt)
    require(state["status"] == "exported_unscored" and state["scan"] == n and state["mode"] == mode and
            state["queue"] == QUEUE and state["commit"] == q.DP_PIN and
            state["monitor"] == (q.MONITOR if mode == "D1" else None), "incorrect run identity")
    require(state["train"]["rc"] == state["extract"]["rc"] == 0 and state["mesh"]["bad"] == 0 and
            state["mesh"]["faces"] > 0, "incomplete training or extraction")
    require(state["source"] == q.verify_data(source, n), "input digest")
    attempt = g.safe(Path(state["attempt"]), root)
    require(attempt.parent == root and read(g.safe(attempt/"status.json", root)) == state, "attempt")
    for key, rel in (("field", "point_cloud/iteration_10000/point_cloud.ply"),
                     ("mesh", "train/ours_10000/fuse_post.ply")):
        p = g.safe(attempt/"model"/rel, root)
        require(str(p) == state[key]["path"] and sha(p) == state[key]["sha256"], p)
    return dict(scan=n, mode=mode, protocol=protocol, seed=None if protocol == "author" else 23,
                source=state["source"], field=state["field"], mesh=state["mesh"], receipt=sha(receipt),
                truth=g.check(j, n), commit=q.DP_PIN, scripts=SCRIPTS, queue=QUEUE, gt_script=TRUTH,
                score_script=sha(SCRIPT), density_mm=0.2, truncation_mm=20, patch_mm=60, mask_cull=False,
                workers=2, threads=1, gpu=False)


def statistics(a, b):
    import numpy as np
    row = {}
    for name, v in [("d2s", a.ravel()), ("s2d", b.ravel())]:
        require(v.size > 0 and np.isfinite(v).all() and v.min() >= 0 and (v < 20).any(), name)
        row[name] = dict(total=len(v), below20=int((v < 20).sum()), keep=float(v[v < 20].mean()),
                         mean=float(v.mean()), cap20=float(np.minimum(v, 20).mean()),
                         hits1=float((v <= 1).mean()), hits5=float((v <= 5).mean()),
                         sha256=hashlib.sha256(np.ascontiguousarray(v)).hexdigest())
    for key in ("keep", "mean", "cap20"):
        row[key] = (row["d2s"][key]+row["s2d"][key])/2
    for k in ("1", "5"):
        p, r = row["d2s"]["hits"+k], row["s2d"]["hits"+k]
        row["F"+k] = 200*p*r/max(p+r, 1e-12)
    return row


def validate(scores, stat):
    require(set(scores) == {"mean_d2s", "mean_s2d", "overall"}, "missing metric")
    for key, value in (("mean_d2s", stat["d2s"]["keep"]), ("mean_s2d", stat["s2d"]["keep"]),
                       ("overall", stat["keep"])):
        x = scores[key]
        require(math.isfinite(x) and 0 <= x < 20 and abs(x-value) < 1.e-10, key)


def measure(j, dp, g, q, wd, n, mode, protocol):
    # Separate worker process. Only the two resource controls and optional
    # diagnostic seed are patched. The checked evaluator scripts are read-only.
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU-only worker")
    cpus = sorted(os.sched_getaffinity(0))[-2:]
    os.sched_setaffinity(0, cpus)
    require(len(os.sched_getaffinity(0)) <= 2, "CPU affinity")
    import numpy as np
    import torch
    import cv2
    import sklearn
    import open3d
    import joblib
    import trimesh
    from threadpoolctl import threadpool_limits
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    require(joblib.effective_n_jobs(-1) <= 2, "sklearn worker count")
    req = read(wd/"request.json")
    require(req == inputs(j, dp, g, q, n, mode, protocol), "request changed")
    mesh = Path(req["mesh"]["path"])
    base = dp/"scripts/dtu_eval"
    script, core = base/"evaluate_single_scene.py", base/"eval.py"
    sys.path.insert(0, str(base))
    import render_utils
    require(Path(render_utils.__file__).resolve() == base/"render_utils.py", "renderer import")
    dataset, truth = j/"data/small_overlap", j/"data/dtu_mesh_eval"
    with __import__("tempfile").TemporaryDirectory(dir=j/"tmp", prefix=f"score-{n}-") as tmp:
        out = Path(tmp)
        copy = out/"fuse_post.ply"
        shutil.copyfile(mesh, copy)
        require(sha(copy) == req["mesh"]["sha256"], "scratch copy mismatch")
        argv = [str(script), "--input_mesh", str(copy), "--scan_id", str(n),
                "--dataset_dir", str(dataset), "--DTU", str(truth), "--data_type", "small_overlap"]
        metric = [str(core), "--data", str(out/"culled_mesh.ply"), "--scan", str(n),
                  "--mode", "mesh", "--dataset_dir", str(truth), "--vis_out_dir", str(out)]
        q.save(wd/"commands.json", dict(author=argv, metric=metric, cpus=cpus,
               python=sys.version, numpy=np.__version__, torch=torch.__version__, sklearn=sklearn.__version__,
               open3d=open3d.__version__, trimesh=trimesh.__version__, joblib=joblib.__version__))
        # The author's os.system call does not propagate its child's return
        # code. Check the exact arguments and run the same script explicitly.
        calls = []
        with patch.object(sys, "argv", argv), patch.object(os, "system", lambda c: calls.append(shlex.split(c)) or 0):
            runpy.run_path(str(script), run_name="__main__")
        require(calls == [["python", *metric]], "unexpected evaluation command")
        converted = q.ply_status(out/"culled_mesh.ply")
        require(converted["bad"] == 0 and converted["faces"] > 0, "invalid metric mesh")
        pool = mp.get_context("fork").Pool
        rng = np.random.default_rng
        def seeded(seed=None):
            return rng(23 if seed is None else seed)
        with threadpool_limits(limits=1), patch.object(mp, "Pool", lambda: pool(processes=2)), \
                patch.object(sys, "argv", metric), \
                patch.object(np.random, "default_rng", seeded if protocol == "fixed23" else rng):
            result = runpy.run_path(str(core), run_name="__main__")
        stat = statistics(result["dist_d2s"], result["dist_s2d"])
        scores = read(out/"results.json")
        validate(scores, stat)
        artifacts = {f.name: [f.stat().st_size, sha(f)] for f in out.glob("*.ply")}
        require(set(artifacts) == {"culled_mesh.ply", "fuse_post.ply", f"vis_{n:03d}_d2s.ply",
                                  f"vis_{n:03d}_s2d.ply"}, "missing author outputs")
        require(sha(mesh) == sha(copy) == req["mesh"]["sha256"], "mesh changed")
        q.save(wd/"distances.json", dict(metrics=stat, artifacts=artifacts,
               downsampled=len(result["data_down"]), converted=converted))
        shutil.copyfile(out/"results.json", wd/"results.json")
        print("METRICS", n, scores, stat, flush=True)


def score(j, dp, g, q, n, mode, protocol):
    req = inputs(j, dp, g, q, n, mode, protocol)
    root = g.safe(j/f"out/scores/{mode}/{protocol}/scan{n}", j)
    root.mkdir(exist_ok=True, parents=True)
    done = g.safe(root/"complete.json", j)
    if done.exists():
        record = read(done)
        wd = g.safe(Path(record["attempt"]), root)
        for name in ("request.json", "commands.json", "distances.json", "results.json", "evaluate.log", "exit.json"):
            require(sha(g.safe(wd/name, wd)) == record["files"][name], "existing score hash mismatch")
        require(read(wd/"request.json") == req and read(wd/"results.json") == record["results"],
                "existing score identity mismatch")
        validate(record["results"], read(wd/"distances.json")["metrics"])
        print("CACHED", mode, protocol, n, record["results"], flush=True)
        return
    require(shutil.disk_usage(j).free > 2 << 30, "low disk")
    wd = root/("attempt-"+str(time.time_ns()))
    wd.mkdir()
    q.save(wd/"request.json", req)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               LOKY_MAX_CPU_COUNT="2", OMP_THREAD_LIMIT="1", BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               JOBLIB_TEMP_FOLDER=str(j/"tmp"), MPLCONFIGDIR=str(j/"cache/mpl"), MPLBACKEND="Agg",
               TORCH_HOME=str(j/"cache/torch"), XDG_CACHE_HOME=str(j/"cache"), NUMBA_CACHE_DIR=str(j/"cache/numba"),
               TMP=str(j/"tmp"), TEMP=str(j/"tmp"))
    cmd = [sys.executable, "-Bu", str(SCRIPT), mode, str(n), "--protocol", protocol, "--worker", str(wd)]
    print("START_SCORE", time.time(), mode, protocol, n, wd, flush=True)
    with (wd/"evaluate.log").open("xb") as log:
        start = time.time()
        proc = subprocess.Popen(cmd, env=env, cwd=dp, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
        q.save(wd/"process.json", dict(start=start, pid=proc.pid, command=cmd))
        rc = proc.wait()
    q.save(wd/"exit.json", dict(start=start, stop=time.time(), rc=rc))
    if rc:
        print((wd/"evaluate.log").read_text(errors="replace")[-1400:], flush=True)
        raise RuntimeError(f"score worker returned {rc}, see {wd}")
    files = {name:sha(wd/name) for name in ("request.json", "commands.json", "process.json", "evaluate.log",
                                            "results.json", "distances.json", "exit.json")}
    scores = read(wd/"results.json")
    stat = read(wd/"distances.json")["metrics"]
    validate(scores, stat)
    q.save(done, dict(scan=n, mode=mode, protocol=protocol, attempt=str(wd), files=files, results=scores,
                      field_bad=req["field"]["bad"], field_total=req["field"]["vertices"],
                      mesh=req["mesh"]["sha256"], F1=stat["F1"], F5=stat["F5"], cap20=stat["cap20"]))
    print("SCORED", mode, protocol, n, scores, "bad", req["field"]["bad"], "F1", stat["F1"], done, flush=True)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("D0", "D1"))
    p.add_argument("scans", nargs="*", type=int, default=[122, 65, 83, 110, 40])
    p.add_argument("--protocol", choices=("author", "fixed23"), default="author")
    p.add_argument("--wait", type=float, default=0, help="seconds to wait for pending exports")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    j, dp, g, q = configure()
    for n in a.scans:
        g.names(n)
    if a.worker:
        n, = a.scans
        wd = g.safe(a.worker, j / f"out/scores/{a.mode}/{a.protocol}/scan{n}")
        measure(j, dp, g, q, wd, n, a.mode, a.protocol)
        return
    pending, failed = list(dict.fromkeys(a.scans)), []
    until = time.monotonic()+a.wait
    while pending:
        for n in pending.copy():
            if not g.safe(j/f"out/{a.mode}/scan{n}/complete.json", j).is_file():
                continue
            with g.safe(j/"logs/dtu-score.lock", j).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    score(j, dp, g, q, n, a.mode, a.protocol)
                except Exception:
                    traceback.print_exc()
                    failed.append(n)
            pending.remove(n)
        if pending:
            if time.monotonic() >= until:
                break
            time.sleep(15)
    if pending or failed:
        raise SystemExit(f"unscored={pending} failed={failed}")
    print("SCORES_DONE", a.mode, a.protocol, a.scans, flush=True)


if __name__ == "__main__":
    main()
