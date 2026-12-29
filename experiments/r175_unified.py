"""R175 CPU DTU mesh scores, in the R170/R168 comparison protocol.

export V J EVAL175=/absolute/path/to/45b4fec/eval.py
python -Bu r175_unified.py official 24 37     # or D0, D1
python -Bu r175_unified.py Pile 24 --mesh "$J/out/pile24/p1/Pile/surface.ply"
python -Bu r175_unified.py multi 55 --mesh "$J/out/.../surface_all.ply" --views 10 --sha256 HEX
Add --verify for source, units, dependencies and completed-result checks only.
Each successful scene prints the immutable output path for GPU calibration.
The author-reported protocol, raw sensor images and held views are not scored here.
"""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

THIS = Path(__file__).absolute()
EVALUATOR = "927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
OFFICIAL = "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
CAPTURE = "e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db"
UPSTREAM = "1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0"
PORT = "2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c"
INPUT = "538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b"
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
VIEWS = [22, 25, 28]
DP = ("official", "D0", "D1")
ARRAYS = ("data_down", "dist_d2s", "dist_s2d")
SEED = 23
WORKERS = 2
R = SimpleNamespace(produce=lambda p: p.open("xb"))


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root, p):
    need(root in p.parents and p.is_absolute() and p.resolve() == p and not p.is_symlink(), p)
    return p


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        before = os.fstat(f.fileno())
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    after = Path(p).stat()
    need((before.st_size, before.st_mtime_ns, before.st_ino) ==
         (after.st_size, after.st_mtime_ns, after.st_ino), "file changed during read")
    return h.hexdigest()


def load(j, name, file, pin):
    p = safe(j, Path(os.environ.get(name, THIS.with_name(file))))
    data = p.read_bytes()
    need(hashlib.sha256(data).hexdigest() == pin, name)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(data, str(p), "exec"), mod.__dict__)
    return mod


def read_json(p):
    return json.loads(p.read_bytes())


def write_json(p, obj):
    with p.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


# Historical bodies copied verbatim, tested against the paths below. Importing
# their job-bound modules would reference retired storage and CUDA dependencies.
# r170_read.py 2d49147d07481fcc1551c0a4b3af5937c4eb9df952bb54448644347dc9ce1330
def scaled(y,out,mat):
    import open3d as o,trimesh
    mesh=trimesh.load(str(y));mesh.vertices=mesh.vertices*mat[0,0]+mat[:3,3][None]
    mm=out/'author-mm.ply';world=out/'world.ply'
    with R.produce(mm) as h:h.write(mesh.export(file_type='ply'))
    a=o.io.read_triangle_mesh(str(mm));x=np.asarray(a.vertices).copy()
    assert np.isfinite(x).all() and len(a.triangles)>0 and len(x)==len(mesh.vertices)
    assert abs(x-np.asarray(mesh.vertices)).max()<.0002
    a.scale(.001,center=(0.,0.,0.))
    assert o.io.write_triangle_mesh(str(world),a)
    b=o.io.read_triangle_mesh(str(world))
    assert np.array_equal(np.asarray(b.triangles),np.asarray(a.triangles))
    diff=float(abs(np.asarray(b.vertices)*1000.-x).max());assert diff<1.e-8
    return world,dict(sha=sha(world),vertices=len(x),faces=len(a.triangles),max_error_mm=diff,intermediate=sha(mm),trimesh=trimesh.__version__)


# matcha_mesh.py 439278dd16d92c1131fd727a04146aaf91bd089fc6a520a44e678438b22fef45
def evaluate(mesh, directory, script, scan, out, workers, *, seed=23):
    import open3d as o3d

    if sha(script) != EVALUATOR:
        raise ValueError("Require the pinned jzhangbs/DTUeval-python 45b4fec eval.py")
    files = [directory / "ObsMask" / f"ObsMask{scan}_10.mat", directory / "ObsMask" / f"Plane{scan}.mat",
             directory / "Points/stl" / f"stl{scan:03d}_total.ply"]
    inputs = dict(mesh=sha(mesh), truth={f.name:sha(f) for f in files}, evaluator=EVALUATOR,
                  scan=scan, seed=seed, metres_to_mm=1000., density_mm=.2, patch_mm=60., truncation_mm=20.)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "metrics.json"
    if done.is_file():
        if read_json(done)["inputs"] != inputs:
            raise ValueError("Scoring inputs changed; use a new output directory")
        return read_json(done)
    geom = o3d.io.read_triangle_mesh(str(mesh))
    verts = np.asarray(geom.vertices)
    if not len(geom.triangles) or not np.isfinite(verts).all():
        raise ValueError("Expected a nonempty finite triangle mesh in DTU world metres")
    geom.scale(1000., center=(0.,0.,0.))
    path = out / "mesh-in-dtu-mm.ply"
    if not o3d.io.write_triangle_mesh(str(path), geom):
        raise OSError(f"Could not write metric mesh: {path}")
    rng = np.random.default_rng
    shuffle_seed = seed
    pool = multiprocessing.Pool
    # Keep the equations and mesh sampler of the pinned implementation.
    params = [str(script), "--data",str(path),"--scan",str(scan),"--mode","mesh",
              "--dataset_dir",str(directory),"--vis_out_dir",str(out)]
    with patch.object(sys, "argv", params), patch.object(np.random, "default_rng", lambda seed=None: rng(shuffle_seed if seed is None else seed)), patch.object(multiprocessing,"Pool", lambda: pool(processes=workers)):
        z = runpy.run_path(str(script), run_name="__main__")
    d2s, s2d = float(z["mean_d2s"]), float(z["mean_s2d"])
    if not np.isfinite([d2s,s2d]).all():
        raise ValueError("No valid distances for one DTU metric")
    result = dict(inputs=inputs, accuracy_mm=d2s, completeness_mm=s2d, chamfer_mm=(d2s+s2d)/2,
                  surface_samples_down=int(len(z["data_down"])), prediction_points_in_mask=int(len(z["dist_d2s"])),
                  prediction_points_retained=int((z["dist_d2s"] < 20).sum()),
                  scan_points_above_plane=int(len(z["dist_s2d"])), scan_points_retained=int((z["dist_s2d"] < 20).sum()))
    write_json(done, result)
    return result


# dtueval_chunked.py da0c6d0ec73076d0905e15e049793eda35b2d865cb3f899b2ea3de1bdc69e4bb
def fingerprint(array):
    a = np.ascontiguousarray(array)
    return dict(shape=list(a.shape), dtype=a.dtype.str,
                sha256=hashlib.sha256(memoryview(a).cast("B")).hexdigest())


# r7_audit.py 4fc5f1a1cd712d4c82cf573bf0b71a19eba1761922504a31d884165e0f3fb5c9
def hist(v):
    return dict(n=len(v),d20=int((v>=20).sum()),bad=float((v>=20).mean()*100),
                keep=float(v[v<20].mean()),cap20=float(np.minimum(20,v).mean()),
                cap50=float(np.minimum(50,v).mean()),mean=float(v.mean()),
                med=float(np.median(v)),p90=float(np.quantile(v,.9)),
                F1=100*float((v<=1).mean()),F2=100*float((v<=2).mean()),
                F5=100*float((v<=5).mean()),F10=100*float((v<=10).mean()))


def versions(dp):
    global np
    import numpy as np
    import scipy
    import sklearn
    import open3d
    import tqdm
    import joblib
    result = dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  open3d=open3d.__version__, python=sys.version.split()[0], tqdm=tqdm.__version__,
                  joblib=joblib.__version__)
    if dp:
        import trimesh
        result["trimesh"] = trimesh.__version__
    return result


def directions(state):
    """R7 risk statistics on the evaluator's own distances, before truncation."""
    m, row = {}, {}
    for k in ("d2s", "s2d"):
        v = state["dist_"+k].ravel()
        need(len(v) and np.isfinite(v).all() and (v >= 0).all() and (v < 20).any(), k)
        m[k] = hist(v)
        need(abs(m[k]["keep"] - float(state["mean_"+k])) < 1.e-10, k)
        row.update({k+"_"+name: value for name, value in m[k].items()})
    for k in ("keep", "mean", "cap20", "cap50", "med", "bad"):
        row[k] = .5*(m["d2s"][k]+m["s2d"][k])
    for thr in ("F1", "F2", "F5", "F10"):
        p, r = m["d2s"][thr], m["s2d"][thr]
        row[thr] = float(2*p*r/max(p+r, 1.e-10))
    return row


def measure(mesh, dataset, script, n, out, software):
    """Use the untouched 45b4fec sampler, radius query and kNN on CPU."""
    need(__debug__ and not out.exists(), "fresh output directory, no -O")
    trace, row = {}, {}
    original = runpy.run_path

    def observed(*args, **kwargs):
        need(args == (str(script),) and kwargs == {"run_name": "__main__"} and not trace, "evaluation entry")
        state = original(*args, **kwargs)
        trace.update({k: fingerprint(state[k]) for k in ARRAYS})
        trace["raw_sample_count"] = len(state["data_pcd"])
        row.update(directions(state))
        return state

    with patch.object(runpy, "run_path", observed):
        score = evaluate(mesh, dataset, script, n, out, WORKERS, seed=SEED)
    need(abs(row["keep"] - score["chamfer_mm"]) < 1.e-10, "CD consistency")
    trace.update(metrics_sha256=sha(out/"metrics.json"), inputs=score["inputs"], mode="official",
                 chunk=None, radius_query={}, worker_count=WORKERS, adapter_sha256=sha(THIS),
                 versions=software)
    import open3d as o
    for key in ("d2s", "s2d"):
        vis = out/f"vis_{n:03d}_{key}.ply"
        need(vis.is_file() and vis.stat().st_size, "visual evidence")
        if key == "d2s":
            cloud = o.io.read_point_cloud(str(vis))
            need(fingerprint(np.asarray(cloud.points)) == trace["data_down"], "downsample reload")
    write_json(out/"dtueval-trace.json", trace)
    write_json(out/"risk.json", row)
    return score, row


def official(j, o, n):
    off = safe(j, j/"official-mast3r")
    src = safe(off, off/"DP-GS")
    seen, logs, rc = o.logs(off)
    facts = o.source_audit(j, off, src, logs)
    need(not facts["errors"], facts["errors"])
    index, chunks = o.log_index(j, src, logs)
    row = o.inspect(j, src, n, index, chunks, rc)
    # Author evaluation may be running, pending or absent. It is never required
    # for this protocol. The source, trainer and mesh must already be verified.
    need(row["status"]["train"] == row["status"]["mesh"] == "complete", row["issues"])
    field, mesh = row["training"]["field"], row["geometry"]["post"]
    need(not mesh["bad"] and mesh["faces"] > 0, "unusable post mesh")
    identity = dict(commit=o.COMMIT, source=o.data_signature(facts["scripts"]),
                    train=row["commands"]["train"], extract=row["commands"]["mesh"],
                    field=field["sha256"], bad=field["bad"], field_rows=field["vertices"])
    # Ignore a growing batch log when deciding if this exact scene was scored.
    evidence = dict(logs=seen, rc=rc, source=facts, observation=row)
    return mesh, identity, evidence


def d1_trace(wd, path, args, q, driver, state):
    p = safe(wd, wd/"events.jsonl")
    count = empty = 0
    first = last = None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for i, line in enumerate(f):
            h.update(line)
            e = json.loads(line)
            last = e["event"]
            if i == 0:
                need(last == "launch" and e["mode"] == "D1" and e["monitor"] == q.MONITOR and
                     e["train"] == q.TRAIN and e["command"] == [str(path), *args], "D1 launch")
            elif driver and i == 1:
                need(last == "r174" and all(e[k] == v for k, v in driver.items()) and e["target"] == 0, "capture")
            elif i == (2 if driver else 1):
                need(last == "setup" and e["seed"] == 0 and e["model"] == str(wd/"model") and
                     sorted(map(int, e["cameras"])) == VIEWS, "D1 setup")
            elif last == "step":
                count += 1
                need(e["step"] == count and not e["skipped"], "missing or skipped D1 step")
            elif last == "empty_final":
                empty += 1
            elif last in ("bad_initial", "first_nonfinite"):
                need(first is None, "duplicate fault")
                first = e["step"]
            elif last in ("launch", "setup", "r174", "restored", "isolation", "replay"):
                raise ValueError("unexpected training intervention")
    need(last == "complete" and count == 10000 and state["trace"] ==
         dict(steps=count, empty=empty, first=first), "D1 trace incomplete")
    return h.hexdigest()


def queued(j, o, n, mode):
    q = load(j, "Q", "r173_queue.py", QUEUE)
    root = safe(j, j/f"out/{mode}/scan{n}")
    done = safe(root, root/"complete.json")
    state = read_json(done)
    wd = safe(root, Path(state["attempt"]))
    need(wd.parent == root and re.fullmatch(r"attempt-\d+", wd.name) and
         read_json(safe(wd, wd/"status.json")) == state, "attempt mismatch")
    expected = dict(scan=n, mode=mode, source=o.DATA[n][0], commit=q.DP_PIN, queue=QUEUE,
                    monitor=q.MONITOR if mode == "D1" else None, status="exported_unscored")
    need(all(state[k] == v for k, v in expected.items()) and q.DP_PIN == o.COMMIT, "training identity")
    model = safe(wd, wd/"model")
    opts = q.train_options(j/f"data/small_overlap/scan{n}", model)
    cmd = state["train"]["command"]
    event_sha = None
    if mode == "D0":
        need("r174" not in state, "D0 wrapper")
        entry = ["train.py"]
    else:
        driver = state.get("r174")
        if driver is not None:
            path = safe(j, Path(driver["driver"]))
            need(driver == dict(driver=str(path), sha256=CAPTURE, role="capture", seed=0) and
                 sha(path) == CAPTURE, "D1 driver")
            entry = [str(path), "_worker"]
        else:
            path = safe(j, Path(cmd[3]))
            need(sha(path) == q.MONITOR, "D1 monitor")
            entry = [str(path)]
        event_sha = d1_trace(wd, path, opts, q, driver, state)
    need(state["train"]["rc"] == state["extract"]["rc"] == 0 and cmd[1:] == ["-u", "-B", *entry, *opts] and
         state["extract"]["command"][1:] ==
         ["-u", "-B", "render_and_mesh_extract.py", *q.mesh_options(n, model)], "training or extraction")
    records = {}
    for k, tail in (("field", "point_cloud/iteration_10000/point_cloud.ply"), ("mesh", "train/ours_10000/fuse_post.ply")):
        r = o.ply(safe(model, model/tail), k)
        need(all(r[key] == state[k][key] for key in ("path", "sha256", "vertices", "columns", "bad"))
             and r["faces"] == (state[k]["faces"] or 0), k)
        records[k] = r
    field, mesh = records["field"], records["mesh"]
    need(not mesh["bad"] and mesh["faces"] > 0, "post mesh")
    identity = dict(commit=q.DP_PIN, receipt=sha(done), events=event_sha, field=field["sha256"],
                    bad=field["bad"], field_rows=field["vertices"])
    return mesh, identity, dict(receipt=str(done), state=state, field=field)


def pile(j, n, mesh):
    d = Path(mesh["path"]).parent
    need(d.name == "Pile", "expected Pile/surface.ply")
    p = safe(d, d/"verified.json")
    proof = read_json(p)
    req, field, surface = (proof[k] for k in ("request", "field", "mesh"))
    expected = dict(scan=n, tag="Pile", upstream=UPSTREAM, seed=601, shape=[3, 504, 672],
                    fraction=.70, fit=[180, 48, 24], widths=[7, 5])
    need(all(req[k] == v for k, v in expected.items()) and req["aperture"]["aperture"] == "rectified",
         "Pile request")
    files = proof["files"]
    need({"field.json", "geometry.npz", "angles.bin", "median.npz", "surface.ply"} <= files.keys(), "Pile files")
    for name, digest in files.items():
        need(not Path(name).is_absolute() and ".." not in Path(name).parts and
             sha(safe(d, d/name)) == digest, name)
    v = read_json(d/"field.json")
    need(v["count"] == field["count"] == 1016064 and v["degree"] == field["degree"] == 3 and
         v["files"] == field["files"] == {k: files[k] for k in ("geometry.npz", "angles.bin")} and
         v["format"] == field["representation"] == "K-native-SH3/3-views/centered-differences/v1" and
         v["geometry"] == field["geometry"] and v["stat"]["literal"] == 0 and
         v["stat"]["size"] == (d/"angles.bin").stat().st_size == field["angular"] and
         field["sha"] == files["field.json"], "field identity")
    need(surface["sha"] == files["surface.ply"] == mesh["sha256"] and
         surface["vertices"] == mesh["vertices"], "surface identity")
    front = safe(d.parent, d.parent/"front.json")
    observed = read_json(front)
    need({"scan", "source", "front", "program", "aperture"} <= observed.keys() and
         all(req[k] == value for k, value in observed.items()), "front-end request")
    extra = safe(d, d/"identity.json")
    if extra.exists():
        a = read_json(extra)
        need(a["request"] == req and a["field"] == field and a["mesh"] == surface, "identity.json")
    if req["program"] == PORT:
        receipt = safe(d.parent, d.parent/"complete.json")
        rec = read_json(receipt)
        sealed = safe(j, j/"pile/inputs/scan24.sealed.json")
        need(sha(sealed) == req["source"] and read_json(sealed)["manifest"] ==
             req["aperture"]["manifest"] == sha(safe(j, j/"pile/inputs/scan24.json")), "centered inputs")
        need(n == 24 and rec["proof"] == sha(p) and rec["field"] == str(d) and rec["mesh"] == surface["sha"]
             and rec["configuration"] == req["plan"], "R173 receipt")
    else:
        receipt = safe(d.parent, d.parent/"receipt.json")
        rec = read_json(receipt)
        need(req["program"] == rec["initialization"]["worker"] == os.environ.get("WORKER176_SHA", WORKER)
             and req["engine"] == rec["initialization"]["plan"] and
             req["aperture"]["manifest"] == sha(safe(j, j/f"pile/inputs176/scan{n}.json")), "R176 source")
        need(req["source"] == rec["source_adapter"] == INPUT and rec["method"] == "Pile" and
             rec["mode"] in ("cold", "resident", "profile") and rec["scan"] == n and
             rec["field_sha"] == field["sha"] and rec["mesh_sha"] == surface["sha"] and
             rec["front"] == req["front"] and rec["median_sha"] == files["median.npz"] and
             rec["on_disk"] == str(d.parent) and d.parent.name == f"scan{n}-r{rec['repeat']}", "R176 receipt")
    identity = dict(receipt=sha(receipt), proof=sha(p), field=field["sha"], front=sha(front),
                    program=req["program"], source=req["source"], aperture=req["aperture"])
    return identity, dict(proof=str(p), receipt=str(receipt), request=req, field=field, mesh=surface)


def direct(j, o, n, mode, path, digest, views):
    path = safe(j/"out", path)
    need(path.name in (("surface.ply",) if mode == "Pile" else ("surface.ply", "surface_all.ply")), "filename")
    mesh = o.ply(path, "mesh")
    need(not mesh["bad"] and mesh["faces"] > 0, "unusable surface")
    if digest is not None or mode == "multi":
        need(mesh["sha256"] == digest, "mesh SHA256")
    if mode == "Pile":
        identity, proof = pile(j, n, mesh)
    else:
        need(views in (3, 5, 10), "source views")
        identity = dict(explicit_sha256=digest, declared_views=views,
                        mesh_sources=views if path.name == "surface_all.ply" else 3)
        proof = dict(declared_scan=n, declared_views=views, explicit_sha256=digest,
                     caveat="Caller-supplied scene and source count. No training receipt is inferred.")
        d = path.parent
        info = safe(d, d/"verification.json")
        if info.is_file():
            rec = read_json(info)
            f = safe(d, d/"field.json")
            field = read_json(f)
            v = rec["mesh"]
            q = v["all" if path.name == "surface_all.ply" else "three"]
            ids = field["camera_ids"]
            need(field["format"] == "R177-SH3-v2" and field["count"] == views*504*672 and
                 field["request"].get("scan", n) == n and
                 sha(f) == rec["field_sha"] == v["field"] and ids[:3] == VIEWS and
                 len(ids) == len(set(ids)) == views and [s["camera"] for s in v["sources"]] == ids and
                 q["sha"] == digest and q["vertices"] == mesh["vertices"] and q["faces"] == mesh["faces"],
                 "R177 verification")
            need(field["files"] == {k: sha(safe(d, d/k)) for k in ("geometry.npz", "angles.bin")},
                 "R177 field")
            identity.update(verification=sha(info), field=sha(f), camera_ids=ids)
            proof.update(mesh=v, request=field["request"])
    return mesh, identity, proof


def camera(j, n):
    f = safe(j, j/f"data/small_overlap/scan{n}/cameras.npz")
    with np.load(f, allow_pickle=False) as ar:
        mat = ar["scale_mat_0"].astype("f4")
        need(all(np.array_equal(ar[f"scale_mat_{v}"].astype("f4"), mat) for v in VIEWS),
             "inconsistent normalized coordinates")
    need(mat.shape == (4, 4) and np.isfinite(mat).all() and mat[0, 0] > 0 and
         np.array_equal(mat[:3, :3], np.eye(3) * mat[0, 0]) and
         np.array_equal(mat[3], [0, 0, 0, 1]), "camera scale")
    return mat


def units(mesh, dataset, n, mat=None):
    """Check scale plausibility without adjusting coordinates or culling."""
    import open3d as o
    from scipy.io import loadmat
    a = o.io.read_triangle_mesh(str(mesh))
    x = np.asarray(a.vertices)
    need(len(x) and len(a.triangles) and np.isfinite(x).all(), "nonfinite or empty mesh")
    bb = loadmat(dataset/f"ObsMask/ObsMask{n}_10.mat", variable_names=["BB"])["BB"].astype("f4")
    need(bb.shape == (2, 3) and np.all(bb[1] > bb[0]), "bounding box")
    mm = x*1000. if mat is None else x*mat[0, 0] + mat[:3, 3][None]
    inside = np.all((mm >= bb[:1]-60.) & (mm < bb[1:]+120.), axis=1)
    # Reject obvious mm-as-m, normalized-as-m, and malformed mixed-unit inputs
    # before the official mesh sampler. No value is selected using a score.
    med = float(np.median(mm[:, 2]))
    need(inside.any() and bb[0, 2]-2*(bb[1, 2]-bb[0, 2]) < med < bb[1, 2]+2*(bb[1, 2]-bb[0, 2])
         and np.abs(mm).max() < 10000., "implausible DTU world scale")
    return dict(input_units="normalised" if mat is not None else "metres", bounding_box_mm=bb.tolist(),
                overlap_vertices=int(inside.sum()), vertices=len(x), faces=len(a.triangles),
                min_mm=mm.min(0).tolist(), max_mm=mm.max(0).tolist(), median_z_mm=med)


def inputs(j, o, a, n, script):
    need(n in o.ORDER and sha(script) == EVALUATOR, "scan or evaluator")
    release, _ = o.scene_inputs(j, n)
    truth = o.gt_signature(j, n)
    sw = versions(a.mode in DP)
    if a.mode == "official":
        m, identity, proof = official(j, o, n)
    elif a.mode in ("D0", "D1"):
        m, identity, proof = queued(j, o, n, a.mode)
    else:
        m, identity, proof = direct(j, o, n, a.mode, a.mesh, a.sha256, a.views)
    dataset = safe(j, j/"data/dtu_mesh_eval")
    src = safe(j, Path(m["path"]))
    mat = camera(j, n) if a.mode in DP else None
    check = units(src, dataset, n, mat)
    need(m["vertices"] == check["vertices"] and m["faces"] == check["faces"], "mesh readback")
    request = dict(mode=a.mode, scan=n, views=a.views if a.mode == "multi" else 3, source=identity,
                   mesh=str(src), mesh_sha=m["sha256"], release=release, truth=truth, official=OFFICIAL,
                   evaluator=EVALUATOR, seed=SEED, workers=WORKERS, versions=sw, program=sha(THIS),
                   scale_mat=mat.tolist() if mat is not None else None)
    return request, dict(provenance=proof, mesh=m, unit_check=check), src, dataset, mat


def files(req):
    n = req["scan"]
    names = ["request.json", "source.json", "coordinates.json", "result.json", "output/metrics.json",
             "output/risk.json", "output/dtueval-trace.json", "output/mesh-in-dtu-mm.ply",
             f"output/vis_{n:03d}_d2s.ply", f"output/vis_{n:03d}_s2d.ply"]
    if req["mode"] in DP:
        names.extend(["world.ply", "author-mm.ply"])
    return names


def verify_folder(root, record, req):
    wd = safe(root, Path(record["attempt"]))
    need(wd.parent == root and re.fullmatch(r"attempt-\d+", wd.name) and
         record["request"] == req and set(record["files"]) == set(files(req)), "receipt")
    for name, digest in record["files"].items():
        need(sha(safe(wd, wd/name)) == digest, name)
    need(read_json(wd/"request.json") == req and read_json(wd/"result.json") == record["result"],
         "result changed")
    result = record["result"]
    score = read_json(wd/"output/metrics.json")
    trace = read_json(wd/"output/dtueval-trace.json")
    world = wd/"world.ply" if req["mode"] in DP else Path(req["mesh"])
    need(result["reference"] == str(wd/"output") and result["world"] == str(world) and
         sha(world) == result["world_sha"] == score["inputs"]["mesh"] and
         result["score"] == score and read_json(wd/"output/risk.json") == result["row"] and
         trace["metrics_sha256"] == record["files"]["output/metrics.json"] and
         trace["inputs"] == score["inputs"] and trace["inputs"]["seed"] == SEED and
         trace["inputs"]["evaluator"] == EVALUATOR and trace["inputs"]["scan"] == req["scan"] and
         trace["adapter_sha256"] == req["program"] and trace["versions"] == req["versions"],
         "inconsistent evidence")
    return result


def finish(root, wd, req, result):
    write_json(wd/"result.json", result)
    rec = dict(attempt=str(wd), request=req, result=result,
               files={name: sha(safe(wd, wd/name)) for name in files(req)})
    verify_folder(root, rec, req)
    staged = wd/"complete.json"
    write_json(staged, rec)
    # No replace. The score lock serializes cooperating jobs. Hard-linking
    # publishes a fully flushed JSON without exposing a partial completion.
    os.link(staged, root/"complete.json")


def run_scene(j, o, a, n, script):
    start = time.monotonic()
    req, source, src, data, mat = inputs(j, o, a, n, script)
    key = o.data_signature(req)
    root = safe(j, j/f"out/R175/unified/{a.mode}/scan{n}/{key}")
    done = safe(root, root/"complete.json")
    print("CHECK175", a.mode, n, req["mesh_sha"], key, req["versions"], flush=True)
    if done.exists():
        result = verify_folder(root, read_json(done), req)
        label = "EXISTING175"
    elif a.verify:
        print("VERIFIED175", a.mode, n, "unscored", source["unit_check"], flush=True)
        return
    else:
        need(shutil.disk_usage(j).free > 4*(1 << 30), "insufficient filesystem space")
        wd = safe(root, root/f"attempt-{time.time_ns()}")
        wd.mkdir(parents=True)
        print("ATTEMPT175", wd, flush=True)
        write_json(wd/"request.json", req)
        write_json(wd/"source.json", source)
        try:
            if mat is None:
                world, coords = src, dict(sha=req["mesh_sha"], conversion="identity")
            else:
                world, coords = scaled(src, wd, mat)
                coords["conversion"] = "R170 normalized -> float32 mm -> world metres"
                coords["world_check"] = units(world, data, n)
            write_json(wd/"coordinates.json", coords)
            t = time.monotonic()
            score, risk = measure(world, data, script, n, wd/"output", req["versions"])
            elapsed = time.monotonic()-t
            # Logs can grow while subsequent official scenes close. Re-evaluate
            # this scene's stable evidence, not the hash of the entire session.
            need(inputs(j, o, a, n, script)[0] == req, "changed source")
            result = dict(reference=str(wd/"output"), world=str(world), world_sha=coords["sha"],
                          score=score, row=risk, evaluation_seconds=elapsed,
                          seconds_before_publish=time.monotonic()-start)
            finish(root, wd, req, result)
            label = "SCORED175"
        except BaseException:
            write_json(wd/"error.json", dict(error=traceback.format_exc(), time=time.time()))
            raise
    print(label, a.mode, n, "CD_mm", result["score"]["chamfer_mm"], "bad_field_rows",
          req["source"].get("bad"), "reference", result["reference"], "receipt", done, flush=True)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=(*DP, "Pile", "multi"))
    p.add_argument("scans", nargs="+", type=int)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--sha256", type=str.lower)
    p.add_argument("--views", type=int, choices=(3, 5, 10))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args(argv)
    need(len(set(a.scans)) == len(a.scans), "duplicate scene")
    if a.mode in DP:
        need(a.mesh is a.sha256 is a.views is None, "DP paths are determined by the run")
    else:
        need(len(a.scans) == 1 and a.mesh and a.mesh.is_absolute(), "one scene and an absolute mesh path")
        if a.sha256 is not None:
            need(re.fullmatch(r"[a-f0-9]{64}", a.sha256), "mesh SHA256")
        if a.mode == "multi":
            need(a.views and a.sha256, "multi requires --views and --sha256")
        else:
            need(a.views is None, "Pile is three-source")
    return a


def main():
    a = arguments()
    import fcntl
    need(__debug__ and os.name == "posix" and sys.platform == "linux", "Linux without -O")
    j, v = Path(os.environ["J"]), Path(os.environ["V"])
    need(v.name == "VRLab" and j.parent == v and v.resolve(strict=True) == v and
         j.resolve(strict=True) == j and j.is_dir(), "job root")
    safe(j, THIS)
    script = safe(j, Path(os.environ["EVAL175"]))
    need(sha(script) == EVALUATOR, "45b4fec eval.py")
    o = load(j, "OFFICIAL175", "r175_official_read.py", OFFICIAL)
    need(all(n in o.ORDER for n in a.scans), "unsupported scan")
    tmp = safe(j, j/"tmp")
    tmp.mkdir(exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", LOKY_MAX_CPU_COUNT=str(WORKERS),
                      TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp), MPLCONFIGDIR=str(tmp),
                      JOBLIB_TEMP_FOLDER=str(tmp), XDG_CACHE_HOME=str(tmp))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-WORKERS:])
    # Each child acquires the lock itself and starts before native library
    # imports. The evaluator's Linux fork pool inherits the descriptor.
    multiprocessing.set_start_method("fork", force=True)
    failures = []
    for n in a.scans:
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            try:
                with safe(j, j/"logs/dtu-score.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    run_scene(j, o, a, n, script)
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
                os._exit(1)
            sys.stdout.flush()
            os._exit(0)
        rc = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        print("EXIT175", a.mode, n, rc, flush=True)
        if rc:
            failures.append((n, rc))
            if rc < 0:
                break
    if failures:
        raise SystemExit(f"failed scenes {failures}")


if __name__ == "__main__":
    main()
