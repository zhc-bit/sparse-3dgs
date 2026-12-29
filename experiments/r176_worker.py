"""Full-frame Pile worker for R176. No evaluator, depth or correspondence cache.
Run via r176_bench with PYTHONPATH set to PENV and validated PORT, INPUT176.
"""
import time
START = time.monotonic_ns()
import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

PORT = "2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c"
INPUT = "538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b"
GRAPH = "a76ea725c5ff73d60bd636debb40645fbce292408a6b7f75e2b2edebdcdcf4fa"
THIS = Path(__file__).absolute()


def need(x, msg):
    if not x:
        raise ValueError(msg)


def checked(j, p):
    need(j in p.parents and p.is_absolute() and p.resolve(strict=True) == p, p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(j, p):
    return json.loads(checked(j, p).read_bytes())


def module(j, key, digest):
    f = checked(j, Path(os.environ[key]))
    need(sha(f) == digest, key)
    spec = importlib.util.spec_from_file_location(f.stem, f)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def jobs(j, cli, scans):
    root = checked(j, cli.root)
    need(root.is_dir() and not any(root.iterdir()), "fresh products directory needed")
    batch = read(j, cli.jobs)
    need(type(batch) == list and batch, "empty batch")
    if cli.mode == "cold":
        need(len(batch) == 1, "one fresh process per cold run")
    if cli.method == "K5":
        need(cli.mode == "cold", "reference arm")
        scans = (55, 63, 65, 69, 83, 97)
    seen = set()
    for q in batch:
        need(set(q) == {"scan", "repeat"} and all(type(v) == int for v in q.values()), "job fields")
        n, r = q["scan"], q["repeat"]
        need(n in scans and 1 <= r <= 3 and (n, r) not in seen, "duplicate or invalid job")
        seen.add((n, r))
    return batch


@contextlib.contextmanager
def peaks(torch):
    # Several upstream phases reset allocator counters independently. Capture
    # the old peak before each reset instead of disabling the upstream reset.
    fn = torch.cuda.reset_peak_memory_stats
    state = dict(allocated=0, reserved=0)
    def remember():
        state["allocated"] = max(state["allocated"], torch.cuda.max_memory_allocated())
        state["reserved"] = max(state["reserved"], torch.cuda.max_memory_reserved())
    def reset(*a, **kw):
        remember()
        return fn(*a, **kw)
    with patch.object(torch.cuda, "reset_peak_memory_stats", reset):
        yield state
        remember()


@contextlib.contextmanager
def profiling(C, enabled, out):
    # Timers with forced synchronizations only in the separate profile arm.
    if not enabled:
        yield
        return
    with contextlib.ExitStack() as stack:
        def watch(mod, attr, name):
            base = getattr(mod, attr)
            def timed(*a, **kw):
                t = C.A.N.sync()
                x = base(*a, **kw)
                dt = C.A.N.sync() - t
                out.append(dict(label=name, seconds=dt))
                return x
            stack.enter_context(patch.object(mod, attr, timed))
        front = C.A.N.front
        for fn, label in (("run_network39", "DA3"), ("neutral39", "RAFT"),
                          ("prepare_evidence39", "anchors_D7")):
            watch(front, fn, label)
        watch(C.k, "measure39", "window7")
        watch(C.G, "sweep", "window5_edge")
        watch(C.G, "cycle", "window5_reverse")
        watch(C.k, "refine39", "position_writeback")
        watch(C.A.D, "fetched", "field_reload")
        watch(C.A.D, "package", "field_save")
        watch(C.W, "fit_w", "extinction48")
        yield


def make(C, I, job, mode, method, out, nets, plan):
    A, B, R, k, torch, np = C.A, C.B, C.R, C.k, C.torch, C.np
    model, api, net = nets
    n = job["scan"]
    d = out / method
    log, phase = [], {}
    def mark(label):
        if mode == "profile":
            phase[label] = A.N.sync() - t0
    t0 = A.N.sync()
    k.reset39()
    k.precise()
    name, trip, meta = I.read(C, n)
    need(name == f"scan{n}" and meta["aperture"] == "rectified", "aperture")
    mark("load")
    w, _, peak = A.N.estimate(trip, api, model, net, None, out)
    need(w["z"].shape == (3, 504, 672) and w["keep"].size == 1016064, "input size")
    mark("front")
    req = dict(scan=n, program=sha(THIS), engine=plan, upstream=C.P, source=INPUT, aperture=meta,
               tag=method, control=A.VERSION if method == "Pile" else "K5",
               field=B.PROGRAM, seed=601, shape=[3,504,672], fraction=.70 if method == "Pile" else 1.,
               fit=[180,48,24], widths=[7,5] if method == "Pile" else [7],
               weights=k.base.FILES, raft=k.SHA,
               front={key:k.rawsha(w[key]) for key in ["rgb","z","center","keep","low","high","delta","basis"]})
    R.put(out/"front.json", req)
    k.reset39()
    k.precise()
    if method == "Pile":
        moves = {}
        for key in ["C", "U70"]:
            with torch.enable_grad():
                u, v = A.motion(n, w, key, out/("move-"+key), req)
            need(v["output"] == B.sig(u), "motion")
            moves[key] = v["output"]
            gc.collect()
            torch.cuda.empty_cache()
            mark("motion_" + key)
        with torch.no_grad():
            data, info = C.prep(n, w, trip, u)
        mark("measure_and_propagate")
        identity = dict(req, observations=info, moves=moves)
        proof = B.field(trip, w, data, d, identity, C.custom("Pile", d))
        need(R.read(d/"optics168.json")["program"] == C.P, "Pile")
        R.verify(d)
        field, mesh, inner = proof["field"], proof["mesh"], proof["time"]
    else:
        d.mkdir()
        with torch.enable_grad():
            motion = k.movement(w, "K", d, req)
        inner = {}
        with A.D.trajectory(lambda label: inner.update({label: A.N.sync() - t0})), A.D.points(), torch.no_grad():
            field, counts, tests = k.surface(trip, w, motion, d)
            mesh = k.export(d, w)
        R.put(d/"identity.json", dict(request=req, field=field, mesh=mesh))
    mark("field_and_mesh")
    need(field["count"] == 1016064 and field["degree"] == 3 and mesh["vertices"] > 0, "field/mesh")
    need(R.read(d/"profile.json") == A.D.identity(), "row engine")
    need(mesh["sha"] == sha(d/"surface.ply") and field["sha"] == sha(d/"field.json"), "product digest")
    z = C.load(d/"median.npz")
    need(z["z"].shape == (3,504,672) and np.isfinite(z["z"]).all()
         and np.array_equal(z["K"], w["K"]) and np.array_equal(z["E"], w["E"]), "median cameras")
    # Both paths reload the encoded field in D.grid before extracting the mesh.
    need(all(field["files"][f] == sha(d/f) for f in ("geometry.npz","angles.bin")), "encoded bytes")
    mark("verify")
    return dict(method=method, mode=mode, **job, field_sha=field["sha"], mesh_sha=mesh["sha"],
                model_bytes=sum((d/x).stat().st_size for x in A.D.PRODUCT),
                mesh_bytes=(d/"surface.ply").stat().st_size, peak_front=int(peak), points=field["count"],
                vertices=int(mesh["vertices"]), median_sha=sha(d/"median.npz"),
                upstream_times=inner, phase_end=phase, front=req["front"], native=meta)


def cameras(I, n, ids, j):
    import cv2
    import numpy as np
    f = checked(j, j/f"data/small_overlap/scan{n}/cameras.npz")
    need(sha(f) == I.catalog(j)[str(n)]["camera_sha256"], "archive change")
    need(len(set(ids)) == 25 and not set(ids).intersection((22,25,28)), "fixed cameras")
    batch = []
    with np.load(f, allow_pickle=False) as bank:
        for v in ids:
            p = bank[f"world_mat_{v}"][:3].astype(np.float64)
            need(np.isfinite(p).all() and np.linalg.det(p[:,:3]) > 0, "pose")
            k,r,c = cv2.decomposeProjectionMatrix(p)[:3]
            k /= k[2,2]
            need(abs(k[0,1]) < .01 and abs(np.linalg.det(r)-1) < 1.e-5, "calibration")
            k[0,1] = k[1,0] = 0.
            e = np.eye(4)
            e[:3,:3] = r
            e[:3,3] = -r @ (c[:3,0]/c[3,0]) * .001
            batch.append((k,e))
    return batch


def fps(C, I, job, refs, j):
    from experiments.r46_fifteen import TEST
    row, torch = C.A.D, C.torch
    n = job["scan"]
    ref = refs[str(n)]
    d = checked(j, Path(ref["path"]))
    need(d.name == "Pile" and d.parent.name == f"scan{n}-r1" and
         sha(d/"surface.ply") == ref["mesh_sha"] and sha(d/"field.json") == ref["field_sha"], "reference")
    proof = C.R.verify(d)
    need(proof["request"]["scan"] == n and proof["request"]["source"] == INPUT, "cold field")
    batch = cameras(I,n,TEST,j)
    lap = []
    with torch.no_grad():
        obj = row.fetched(d,ref["field_sha"])
        for turn in range(5):
            t = C.A.N.sync()
            for k,e in batch:
                ray = row.rays(obj,k,e,1200,1600)
                torch.cuda.synchronize()
                if turn < 2:
                    for key,shape in (("rgb",(1200,1600,3)),("z",(1200,1600)),("alpha",(1200,1600))):
                        need(ray[key].shape == shape and torch.isfinite(ray[key]).all(), key)
                del ray
            lap.append(C.A.N.sync()-t)
    return dict(method="Pile",mode="fps",**job,model_bytes=sum((d/f).stat().st_size for f in row.PRODUCT),
                field_sha=ref["field_sha"],mesh_sha=ref["mesh_sha"],warmup_with_checks=lap[:2],
                render_seconds=lap[2:],fps=75/sum(lap[2:]),views=list(TEST),size=[1600,1200],
                channels=["rgb","z","alpha"],readout="GPU, sync each camera; no encoding or host copy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("cold","resident","profile","fps"))
    parser.add_argument("--method", required=True, choices=("K5","Pile"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--jobs", required=True, type=Path)
    a = parser.parse_args()
    j = Path(os.environ["J"])
    need(j == j.resolve(strict=True) and j.parent.name == "VRLab" and __debug__, "allocation")
    need(sha(checked(j, THIS)) == os.environ["WORKER176_SHA"], "worker identity")
    P = module(j, "PORT", PORT)
    inp = checked(j, Path(os.environ["INPUT176"]))
    need(sha(checked(j, inp.with_name("r177_views.py"))) == GRAPH, "input implementation")
    sys.path.insert(0, str(inp.parent))
    I = module(j, "INPUT176", INPUT)
    batch = jobs(j, a, I.V.SCANS)
    refs, nets = {}, None
    if a.mode == "fps":
        refs = read(j, Path(os.environ["R176_REFERENCE_JSON"]))
    before = time.monotonic_ns()
    C, plan = P.runtime(j)
    need(tuple(C.SCANS) == tuple(I.V.SCANS), "scan list")
    C.torch.set_num_threads(2)
    I.cv2.setNumThreads(1)
    runtime = time.monotonic_ns()
    if a.mode != "fps":
        model, api, _ = C.k.setup()
        nets = model, api, C.k.getnet()
    C.torch.cuda.synchronize()
    ready = time.monotonic_ns()
    start_info = dict(worker_init=(before-START)/1.e9, deployment=(runtime-before)/1.e9,
                      setup=(ready-runtime)/1.e9, first_peak=C.torch.cuda.max_memory_allocated(),
                      first_reserved=C.torch.cuda.max_memory_reserved(), plan=plan, worker=sha(THIS))
    print("READY176", flush=True)
    for job in batch:
        n,r = job["scan"],job["repeat"]
        out = a.root / f"scan{n}-r{r}"
        out.mkdir()
        C.cache.clear()
        gc.collect()
        C.torch.cuda.synchronize()
        if a.mode != "cold":
            C.torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic_ns()
        events = []
        with peaks(C.torch) as memory, profiling(C, a.mode == "profile", events):
            if a.mode == "fps":
                rec = fps(C, I, job, refs, j)
            else:
                rec = make(C, I, job, a.mode, a.method, out, nets, plan)
            C.torch.cuda.synchronize()
        end = time.monotonic_ns()
        rec.update(memory, seconds=(end-begin)/1.e9, initialization=start_info, profile=events,
                   worker_ns=end-START, source_adapter=INPUT, on_disk=str(out))
        P.seal(out/"receipt.json",rec)
        print("DONE176",n,r,end,flush=True)


if __name__ == "__main__":
    main()
