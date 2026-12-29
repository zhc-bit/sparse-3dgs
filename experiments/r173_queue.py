"""Run DP-GS D0 or D1 on verified small_overlap scans, one GPU serially.

Run after sourcing run.env. J is the local run folder below V (a VRLab
directory), DP is the clean DP-GS checkout under J. Each attempt is retained.
D0 uses the author's unmodified trainer. No automatic numerical fixes.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

DP_PIN = "dc1ce835ea3c6bb7887333c50df7a13497a45c09"
TRAIN = "473bc983627b67783febeb0114dc1b5d9591abfd82c6c8eabfadf8e9b0a6e298"
MESH = "b1cd9781be469d337ea160ebbc092b3edd8cd1d731ac15a574cff1c63db588a7"
MONITOR = "593a42ce246ef500b9deca7123d246f9c8055db5b2c806a760bf5a20b95fb164"
SCANS = {
    "24": "011dce86edf96111fd86be09e84cda13799cc0573dec3b015165865c808e2dd9",
    "37": "8349a67b5bac8dcf8b8bcda3a668d01913365c25682901a815f336a7f3c10137",
    "40": "853e2f856d13bb784a9b02ffc25c0d7c273fa859be794b90cc2d6b24edeb4726",
    "55": "082195fac921fef84e2fcb7522596a4b7093ae5d98060fffc86f8869d3b0b2db",
    "63": "f46dd5a9344312bd98e1cec04679851709537e5e90d407adace77aa857211a8e",
    "65": "4a6c207e92932a22121ded6343e2d2c9b7df9b41e219400a1cf1e09132dfd018",
    "69": "246e8c44daaece4308646b0acc31fe7b41747b63ec55409531c7bea3b5c37b2a",
    "83": "37ba96f966c642b7fc9b83fe5e808162c055e15ddaa0a3e45182ec98630d864b",
    "97": "5dd67871627006cc7a3ca52b694b844dc5ca2aa06bd4a814d7b0ef992f0949ac",
    "105": "cd8310c7abc9cea43384761a49448708d7ec9daf50c486bb33c1b9cf233ca9cb",
    "106": "3acd909582cd279b4028ae77cec25e13243a1689627110e46803a9cf587faa8c",
    "110": "27ab0794e627ab45ac09203cc5667dfed14c0c72a9dd899d335b02ff27a9746c",
    "114": "7035809d58e8142c46b8442e0e8c7adc314c660a601157855dba9a283919e7a1",
    "118": "993466c502a88030abbbdbcfb19dc3c73ab047a2154a895a59de7caec560add7",
    "122": "993c50d3281361674bd9f5f568e0420fcdaeba4ee2f86a0bba68251f61c0a944"
}


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_data(path, n):
    require(path.is_dir() and path.resolve() == path, str(path))
    files = {}
    for f in path.rglob("*"):
        require(not f.is_symlink(), str(f))
        if f.is_file():
            files[f.relative_to(path).as_posix()] = digest(f)
    h = hashlib.sha256(json.dumps(files, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
    require(h == SCANS[str(n)], f"scan {n}: unexpected inputs {h}")
    return h


def save(path, obj):
    temp = path.with_suffix(".json.partial")
    with temp.open("w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def train_options(src, model):
    return ["-s", str(src), "-m", str(model), "--dataset_name", "DTU", "--resolution", "2",
            "--iterations", "10000", "--sfm_type", "mast3r_sfm", "--opacity_decay",
            "--depth_smooth_weight", "0.03", "--depth_propagation_iters", "10"]


def mesh_options(n, model):
    return ["--model_path", str(model), "--dataset_name", "DTU", "--skip_test",
            "--skip_train", "--num_cluster", "4" if n in [37, 55, 63, 97] else "1",
            "--voxel_size", "0.002"]


def execute(dp, wd, state, entry, command, env):
    log = wd / (entry + ".log")
    stage = dict(start=time.time(), command=command, log=str(log))
    state[entry] = stage
    save(wd / "status.json", state)
    print(entry, *command, flush=True)
    start = time.monotonic()
    with log.open("xb") as out:
        proc = subprocess.Popen(command, cwd=dp, env=env, stdout=out, stderr=subprocess.STDOUT)
        stage["pid"] = proc.pid
        save(wd / "status.json", state)
        stage["rc"] = proc.wait()
        os.fsync(out.fileno())
    stage.update(seconds=time.monotonic()-start, end=time.time())
    save(wd / "status.json", state)
    print(entry, stage["rc"], round(stage["seconds"], 3), flush=True)
    if stage["rc"]:
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size-1500))
            print(f.read().decode(errors="replace"), flush=True)
        raise RuntimeError(entry + " failed")


def ply_status(f):
    from plyfile import PlyData
    import numpy as np
    p = PlyData.read(str(f))
    v = p["vertex"].data
    require(len(v) > 0, f"empty file {f}")
    bad = np.zeros(len(v), dtype=bool)
    counts = {}
    for key in v.dtype.names:
        idx = ~np.isfinite(v[key])
        bad |= idx
        if idx.any():
            counts[key] = int(idx.sum())
    return dict(path=str(f), sha256=digest(f), vertices=len(v), bad=int(bad.sum()),
                columns=counts, faces=len(p["face"].data) if "face" in p else None)


def run_one(j, dp, n, mode, action, monitor):
    src = j / "data" / "small_overlap" / ("scan%d" % n)
    root = j / "out" / mode / ("scan%d" % n)
    require(root.resolve() == root and src.resolve() == src, "symlink")
    h = verify_data(src, n)
    if action == "verify":
        print("checked", n, h, flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    done = root / "complete.json"
    if done.exists():
        prior = json.loads(done.read_text())
        require(prior["source"] == h and prior["commit"] == DP_PIN, "old run metadata")
        for k in ("field", "mesh"):
            p = Path(prior[k]["path"])
            require(root in p.resolve().parents and digest(p) == prior[k]["sha256"], "old artifact")
        print("already recorded", mode, n, prior["field"]["bad"], flush=True)
        return
    require(shutil.disk_usage(j).free > 4*(1 << 30), "low disk")
    wd = root / ("attempt-%d" % time.time_ns())
    wd.mkdir()
    model = wd / "model"
    state = dict(scan=n, mode=mode, source=h, commit=DP_PIN, start=time.time(),
                 attempt=str(wd), queue=digest(Path(__file__)), status="started",
                 monitor=MONITOR if mode == "D1" else None)
    env = os.environ.copy()
    env.pop("R173_REPLAY", None)
    env.update(R173_LOG=str(wd / "events.jsonl"), R173_MODE=mode, R173_EVERY="250")
    try:
        exe = [sys.executable, "-u", "-B"]
        train = "train.py" if mode == "D0" else str(monitor)
        execute(dp, wd, state, "train", exe+[train]+train_options(src, model), env)
        state["field"] = ply_status(model/"point_cloud/iteration_10000/point_cloud.ply")
        if mode == "D1":
            with (wd / "events.jsonl").open() as events:
                stat = dict(steps=0, empty=0, first=None)
                for line in events:
                    event = json.loads(line)
                    kind = event["event"]
                    stat["steps"] += kind == "step"
                    stat["empty"] += kind == "empty_final"
                    if kind in ("first_nonfinite", "bad_initial"):
                        stat["first"] = event["step"]
                require(stat["steps"] == 10000 and kind == "complete", "trace incomplete")
                state["trace"] = stat
        execute(dp, wd, state, "extract", exe+["render_and_mesh_extract.py"]+mesh_options(n,model), env)
        state["mesh"] = ply_status(model/"train/ours_10000/fuse_post.ply")
        require(state["mesh"]["faces"] and not state["mesh"]["bad"], "unusable mesh")
        state["status"] = "exported_unscored"
        state["end"] = time.time()
        save(wd / "status.json", state)
        save(done, state)
        print("exported", mode, n, "bad rows", state["field"]["bad"], "mesh faces",
              state["mesh"]["faces"], state.get("trace"), flush=True)
    except BaseException as e:
        state.update(status="failed", error=repr(e), end=time.time())
        save(wd / "status.json", state)
        raise


def main():
    import fcntl
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["D0", "D1"])
    a.add_argument("scans", type=int, nargs="*", default=[122,65,83,110,40])
    a.add_argument("--verify", action="store_true")
    opt = a.parse_args()
    v, j, dp = [Path(os.environ[k]) for k in ("V", "J", "DP")]
    require(v.name == "VRLab" and v in j.parents and j in dp.parents, "task root")
    for path in (v,j,dp,j/"logs",j/"out",j/"data",Path(__file__).absolute()):
        require(path.is_absolute() and path.resolve(strict=True)==path, str(path))
    require(j in Path(__file__).absolute().parents, "install queue in J")
    for key in ("HOME","TMPDIR","XDG_CACHE_HOME","TORCH_EXTENSIONS_DIR","CUDA_CACHE_PATH"):
        require(j in Path(os.environ[key]).resolve().parents, key)
    os.environ.update(MPLBACKEND="Agg", TORCH_HOME=str(j/"cache/torch"),
                      NUMBA_CACHE_DIR=str(j/"cache/numba"), HF_HOME=str(j/"cache/hf"))
    require(subprocess.check_output(["git","rev-parse","HEAD"],cwd=dp,text=True).strip()==DP_PIN,
            "wrong author commit")
    subprocess.run(["git","diff","--quiet","HEAD"], cwd=dp, check=True)
    require(digest(dp/"train.py")==TRAIN and digest(dp/"render_and_mesh_extract.py")==MESH,
            "wrong author scripts")
    monitor = Path(__file__).with_name("r173_monitor.py").absolute()
    if opt.mode=="D1":
        require(monitor.resolve()==monitor and digest(monitor)==MONITOR, "wrong monitor")
    if opt.verify:
        for n in opt.scans:
            run_one(j, dp, n, opt.mode, "verify", monitor)
        return
    with (j/"logs"/"r173.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        import torch
        print(time.time(),sys.version,torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flush=True)
        with (j/"logs"/("gpu-%d.csv"%time.time_ns())).open("x") as gpu:
            p = subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,name,memory.used,utilization.gpu,power.draw",
                                  "--format=csv","-l","15"],stdout=gpu,stderr=subprocess.STDOUT)
            failed = []
            try:
                for n in opt.scans:
                    try:
                        run_one(j,dp,n,opt.mode,"run",monitor)
                    except Exception as ex:
                        failed.append((n,repr(ex)))
                        traceback.print_exc()
            finally:
                p.terminate()
                p.wait()
            if failed:
                raise SystemExit(str(failed))


if __name__=="__main__":
    main()
