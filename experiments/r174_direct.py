"""R174B: same-field direct-grid controls. CPU only, no new rendering.

Export Q, GT173, SCORE173 and STAGE173 to the pinned R173 scripts.
    python -Bu r174_direct.py D0 122 65 --build-only
    python -Bu r174_direct.py D0 122 65
    python -Bu r174_direct.py D1 122 --verify
    python -Bu r174_direct.py Pile 24 --pile "$J/out/pile24/p1/complete.json"

Both predictions are sealed before score evaluation. Direct triangulation
uses the R7 rule called in R170. DP's native 777x581 plane depth and Pile's
672x504 median depth use different rays. This is a native-grid sensitivity
test, not the R170 common-camera experiment or a replacement for author CD.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import time
import traceback
from unittest.mock import patch

FILE = Path(__file__).absolute()
BASE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"
STAGE = "1182797580145124227c622633d7ad21ca23c2bd9e9eb2e4c6197e97e4381563"
CAP = "e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db"
PILE = "2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c"
INPUT = "9a62c5c7aff8f2df74b59ef0885b34284fc1ea7a3aa30242f391ba40aafdf753"
CORE = "1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0"
R7 = "e0c8c8e82ddbf5fdefd3712c0be88dbcbac26c2398a90ead2004028c0420bb67"
VIEWS = [22, 25, 28]
ARMS = ("bare", "mask")
MODES = ("D0", "D1", "Pile")


def need(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def setup():
    global s, j, dp, g, q
    j = Path(os.environ["J"])
    p = Path(os.environ["SCORE173"])
    for f in (FILE, p):
        need(j in f.parents and f.resolve(strict=True) == f and j.resolve() == j, "job path")
    need(sha(p) == BASE, "score driver")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    j, dp, g, q = s.configure()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OMP_THREAD_LIMIT="1",
                      OPENBLAS_NUM_THREADS="1", BLIS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", TBB_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="2",
                      TMP=str(j/"tmp"), TEMP=str(j/"tmp"), MPLCONFIGDIR=str(j/"cache/mpl"),
                      MPLBACKEND="Agg", TORCH_HOME=str(j/"cache/torch"), NUMBA_CACHE_DIR=str(j/"cache/numba"))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    need(len(os.sched_getaffinity(0)) <= 2, "CPU affinity")


def checked_files(root, records, required):
    need(set(required) <= set(records), "missing artifact")
    for name, digest in records.items():
        f = g.safe(root/name, root)
        need(sha(f) == digest, f)


def dp_source(mode, n):
    stage = s.load(j, "STAGE173", "r173_stage.py", STAGE)
    for name, digest in dict(stage.CODE, **{"train.py":q.TRAIN, "render_and_mesh_extract.py":q.MESH}).items():
        need(sha(g.safe(dp/name, j)) == digest, name)
    req, paths, _ = stage.verify(j, dp, q, g, mode, n, "source")
    root = g.safe(j/f"out/{mode}/scan{n}", j)
    original = g.safe(root/"complete.json", root)
    state = read(original)
    wd = g.safe(Path(state["attempt"]), root)
    need(wd.parent == root and re.fullmatch(r"attempt-\d+", wd.name), "training folder")
    args = q.train_options(j/f"data/small_overlap/scan{n}", wd/"model")
    driver = state.get("r174")
    event_sha = None
    if mode == "D1":
        path = g.safe(Path(driver["driver"]), j)
        need(driver == dict(driver=str(path), sha256=CAP, role="capture", seed=0) and sha(path) == CAP
             and sha(g.safe(Path(q.__file__).with_name("r173_monitor.py"), j)) == q.MONITOR, "D1 capture")
        entry = [str(path), "_worker"]
        log = g.safe(wd/"events.jsonl", wd)
        count = empty = 0
        first = None
        h = hashlib.sha256()
        with log.open("rb") as stream:
            for index, line in enumerate(stream):
                h.update(line)
                e = json.loads(line)
                event = e["event"]
                if index == 0:
                    need(event == "launch" and e["mode"] == mode and e["monitor"] == q.MONITOR and
                         e["train"] == q.TRAIN and e["command"] == [str(path), *args], "D1 launch")
                elif index == 1:
                    need(event == "r174" and all(e[k] == v for k, v in driver.items()) and
                         e["target"] == 0, "D1 driver")
                elif index == 2:
                    need(event == "setup" and e["seed"] == 0 and e["model"] == str(wd/"model") and
                         sorted(map(int, e["cameras"])) == VIEWS, "D1 cameras")
                elif event == "step":
                    count += 1
                    need(e["step"] == count and not e["skipped"], "non-native step")
                elif event == "empty_final":
                    empty += 1
                elif event in ("bad_initial", "first_nonfinite"):
                    need(first is None, "duplicate fault")
                    first = e["step"]
                elif event in ("launch", "r174", "setup", "replay", "restored", "isolation"):
                    raise ValueError("unexpected capture event")
        need(event == "complete" and count == 10000 and
             state["trace"] == dict(steps=count, empty=empty, first=first), "D1 incomplete")
        event_sha = h.hexdigest()
    else:
        entry = ["train.py"]
        need(driver is None and "r174" not in state, "D0 wrapper")
    need(state["train"]["command"][1:] == ["-u", "-B", *entry, *args] and
         state["extract"]["command"][1:] == ["-u","-B","render_and_mesh_extract.py", *req["extraction"]],
         "run command mismatch")
    src_root = g.safe(j/f"out/stage/{mode}/source/scan{n}", j)
    source = g.safe(src_root/"complete.json", src_root)
    saved = read(source)
    d = g.safe(Path(saved["attempt"]), src_root)
    need(d.parent == src_root and saved["request"] == req and sha(original) == req["receipt"], "stage request")
    files = ["request.json", "result.json"] + [f"view{v}.{ext}" for v in VIEWS for ext in ("npz", "json")]
    checked_files(d, saved["files"], files)
    need(read(d/"request.json") == req and read(d/"result.json") == saved["result"]
         and [read(d/f"view{v}.json") for v in VIEWS] == saved["result"]["views"], "source result mismatch")
    meta = dict(original=str(original), receipt=sha(original), capture=driver, events=event_sha,
                field=state["field"], native_mesh=state["mesh"], stage=STAGE, stage_receipt=sha(source),
                stage_path=str(source), stage_files=saved["files"], attempt=str(d), source=req["source"],
                units="normalized", grid=[581,777], producer=stage.CODE, plane="native_depth",
                nonfinite_field_control=bool(state["field"]["bad"]))
    return meta


def pile_source(n, complete):
    root = g.safe(j/f"out/pile{n}", j)
    p = g.safe(complete, root)
    need(p.name == "complete.json" and p.parent.parent == root, "Pile trial")
    state = read(p)
    d = g.safe(Path(state["field"]), root)
    need(d == p.parent/"Pile", "Pile folder")
    seal = g.safe(d/"verified.json", d)
    proof = read(seal)
    files = proof["files"]
    checked_files(d, files, ["field.json","geometry.npz","angles.bin","median.npz","surface.ply","optics168.json"])
    need(sha(seal) == state["proof"] and files["surface.ply"] == state["mesh"] == proof["mesh"]["sha"] and
         files["field.json"] == proof["field"]["sha"], "Pile export")
    field = read(d/"field.json")
    optics = read(d/"optics168.json")
    need(field["count"] == 1016064 and field["degree"] == 3 and optics["label"] == "Pile"
         and optics["program"] == CORE, "Pile optics")
    a = proof["request"]
    port_sha = os.environ.get("PILE_PORT_SHA", PILE)
    input_sha = os.environ.get("PILE_INPUT_SHA", INPUT)
    need(re.fullmatch("[0-9a-f]{64}", port_sha) and re.fullmatch("[0-9a-f]{64}", input_sha), "Pile pins")
    port = g.safe(j/f"pile/port-{port_sha[:12]}", j)
    config = g.safe(port/"config.json", j)
    installation = g.safe(port/"deployment.json", j)
    need(sha(config) == state["configuration"] == a["plan"] and
         read(config)["deployment"] == sha(installation) and read(installation)["installer"] == port_sha,
         "Pile configuration")
    base = g.safe(j/"pile/inputs", j)
    sealed, check, manifest = [g.safe(base/f"scan{n}{end}", base)
                               for end in (".sealed.json", ".checks.json", ".json")]
    record, ck, photos = read(sealed), read(check), read(manifest)
    src = g.safe(j/f"data/small_overlap/scan{n}", j)
    h = q.verify_data(src, n)
    need(record["release"] == ck["release"] == h and record["scan"] == ck["scan"] == n and
         sha(check) == record["checks"] and record["script"] == ck["script"] == input_sha and
         sha(manifest) == record["manifest"] == ck["manifest"] and sha(sealed) == a["source"],
         "Pile input seals")
    need(photos["units"] == "m" and len(photos["photos"]) == 3 and
         [v["camera"] for v in ck["views"]] == VIEWS, "Pile input cameras")
    for i, row, photo, digest in zip(VIEWS, ck["views"], photos["photos"], ck["images"]):
        need(row["same_pixels"] and row["alpha_used"] is False and row["crop"] == [46,38,1554,1162] and
             row["hash"] == sha(src/f"images/{i:04d}.png") and row["ray_error"] < 1.e-12 and
             sha(g.safe(Path(photo["file"]), j/"pile")) == photo["sha256"] == digest, "Pile RGB")
    expected = dict(program=port_sha, upstream=CORE, scan=n, tag="Pile", seed=601, shape=[3,504,672],
                    fraction=.70, fit=[180,48,24], widths=[7,5],
                    aperture=dict(aperture="rectified", rgb=ck["images"], manifest=sha(manifest)))
    need(len(ck["images"]) == 3 and all(a[k] == v for k,v in expected.items()), "Pile prediction")
    return dict(original=str(p), receipt=sha(p), field=dict(path=str(d/"field.json"),
                sha256=files["field.json"], vertices=field["count"], bad=None),
                native_mesh=proof["mesh"], producer=port_sha, prediction=sha(seal), input=sha(sealed),
                attempt=str(d), plane="median.npz", depth_sha=files["median.npz"], plan=sha(config),
                source=h, units="m", grid=[504,672], nonfinite_field_control=None)


def request(mode, n, complete):
    need(mode in MODES and str(n) in q.SCANS, "invalid scene or mode")
    if mode == "Pile":
        need(complete is not None, "supply --pile /.../complete.json")
        meta = pile_source(n, complete)
    else:
        need(complete is None, "Pile receipt in DP run")
        meta = dp_source(mode, n)
    return dict(scan=n, mode=mode, program=sha(FILE), commit=q.DP_PIN, queue=s.QUEUE, base_score=BASE,
                camera_ids=VIEWS, input=meta, r7_grid_reference=R7, arms=list(ARMS),
                depth_jump_mm=6.*512/meta["grid"][0], tsdf_truncation=False, fusion=False,
                source_mask="PIL alpha.resize(native) >= 0.5", extra_alpha_test=False,
                coordinates="original K, integer u,v, world-to-camera E; scorer receives normalized XYZ",
                limits="No cross-grid ray equivalence. DP raw plane depth can come from a nonfinite field. "
                       "Pile uses its own median depth. R170 shared 672x504 and resized alpha via INTER_AREA.")


def camera_set(src, pile):
    """Validate saved K/E against the three COLMAP source cameras, no held views."""
    import numpy as np
    with np.load(src/"cameras.npz", allow_pickle=False) as bank:
        scale = bank["scale_mat_0"].astype(np.float32)
        need(all(np.array_equal(scale, bank[f"scale_mat_{v}"].astype(np.float32)) for v in VIEWS), "units")
    mm = float(scale[0,0])
    need(np.isfinite(scale).all() and mm > 0 and np.array_equal(scale[:3,:3], np.eye(3)*mm)
         and np.array_equal(scale[3], [0,0,0,1]), "scale matrix")
    origin = scale[:3,3].astype(float)
    cams = (src/"sparse/0/cameras.bin").read_bytes()
    images = (src/"sparse/0/images.bin").read_bytes()
    need(len(cams) == 176 and struct.unpack_from("<Q", cams)[0] ==
         struct.unpack_from("<Q", images)[0] == 3, "COLMAP camera count")
    lenses, poses = {}, {}
    for i in range(3):
        cid, kind, w, h, fx, fy, cx, cy = struct.unpack_from("<iiQQ4d", cams, 8+56*i)
        need((kind,w,h,cx,cy) == (1,1554,1162,777.,581.) and cid not in lenses, "pinhole")
        a, b, half = (672/w,504/h,.5) if pile else (.5,.5,0.)
        lenses[cid] = np.array([[fx*a,0,cx*a-half],[0,fy*b,cy*b-half],[0,0,1.]])
    pos = 8
    for _ in VIEWS:
        _, w,x,y,z,tx,ty,tz,cid = struct.unpack_from("<i7di", images, pos)
        stop = images.index(b"\0", pos+64)
        name = images[pos+64:stop].decode()
        i = int(Path(name).stem)
        need(name == f"{i:04d}.png" and i in VIEWS and i not in poses, "source number")
        pos = stop+9+24*struct.unpack_from("<Q", images, stop+1)[0]
        u = np.array([x,y,z])
        need(abs(w*w+u@u-1) < 1.e-8, "camera quaternion")
        cross = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        e = np.eye(4)
        e[:3,:3] = (w*w-u@u)*np.eye(3)+2*np.outer(u,u)+2*w*cross
        e[:3,3] = [tx,ty,tz]
        if pile:
            e[:3,3] = (mm*e[:3,3]-e[:3,:3]@origin)/1000.
        poses[i] = (lenses[cid], e)
    need(pos == len(images) and sorted(poses) == VIEWS, "camera records")
    return mm, origin, poses


def planes(req):
    import numpy as np
    from PIL import Image
    meta = req["input"]
    d = Path(meta["attempt"])
    pile = req["mode"] == "Pile"
    n = req["scan"]
    src = j/f"data/small_overlap/scan{n}"
    mm, origin, poses = camera_set(src, pile)
    h, w = meta["grid"]
    result = []
    if pile:
        with np.load(d/"median.npz", allow_pickle=False) as p:
            zs, ks, es = p["z"], p["K"], p["E"]
        need(zs.shape == (3,h,w) and np.isfinite(zs).all(), "Pile depth")
    for t, i in enumerate(VIEWS):
        with Image.open(src/f"images/{i:04d}.png") as im:
            need(im.mode == "RGBA" and im.size == (1554,1162), "alpha channel")
            mask = np.asarray(im.getchannel("A").resize((w,h))) >= 128
        if pile:
            z, k, e = zs[t], ks[t], es[t]
        else:
            stats = read(d/f"view{i}.json")
            with np.load(d/f"view{i}.npz", allow_pickle=False) as p:
                z, k, e = p["native_depth"], p["K"], p["E"]
                need(z.shape == (h,w), "DP grid shape")
                need(p["mask"].dtype == np.bool_ and np.array_equal(mask,p["mask"]) and
                     float(p["mm_per_unit"]) == mm, "DP mask or scale")
                valid = np.isfinite(z) & (z > 0)
                need(stats["camera"] == i and stats["valid"] == valid.sum() and
                     stats["fg"] == mask.sum() and stats["valid_after_mask"] == (valid & mask).sum(),
                     "DP source counts")
                # Stage's 'finite' also names the finite-row projection group.
                if isinstance(stats["finite"], int):
                    need(stats["finite"] == np.isfinite(z).sum(), "finite pixels")
        k0, e0 = poses[i]
        need(z.shape == (h,w) and z.dtype.kind == "f" and k.shape == (3,3) and e.shape == (4,4),
             "native grid")
        dk, de = float(abs(k-k0).max()), float(abs(e-e0).max())
        need(dk <= .0006 and de <= 1.e-5, (i, "intrinsics or pose", dk, de))
        result.append((i, z, k, e, mask, dk, de))
    return mm, origin, result


def triangulate(k, e, z, mm):
    """R7 shorter axial diagonal, same tie rule, face order and vertex indexing.

    mm is the physical size of one unit along camera z. No extra TSDF depth
    clipping, per-view alpha test, mesh fusion or component filtering.
    """
    import numpy as np
    h, w = z.shape
    ix = np.arange(z.size, dtype=np.int32).reshape(h,w)
    a,b,c,d = (x.ravel() for x in (ix[:-1,:-1],ix[:-1,1:],ix[1:,:-1],ix[1:,1:]))
    Z = z.ravel()
    valid = np.isfinite(Z) & (Z > 0)
    def dist(u,v):
        return np.where(valid[u] & valid[v], abs(Z[u]-Z[v]), np.inf)
    with np.errstate(invalid="ignore", over="ignore"):
        diag = dist(a,d) <= dist(b,c)
        tris = np.concatenate([np.stack(t,1) for t in (
            (a[diag],c[diag],d[diag]),(a[diag],d[diag],b[diag]),
            (a[~diag],c[~diag],b[~diag]),(b[~diag],c[~diag],d[~diag]))], axis=0)
        supported = valid[tris].all(1)
        limit = .006*(512/h) if mm == 1000. else (6./mm)*(512/h)
        keep = supported & (np.ptp(Z[tris],1) <= limit)
        tris = tris[keep]
        used = np.zeros(z.size, bool)
        used[tris] = True
        renum = np.cumsum(used, dtype=np.int32)-1
        jv, iv = np.indices(z.shape)
        uv = np.stack((iv.ravel(),jv.ravel(),np.ones(iv.size)), axis=1)
        k, e = k.astype(float), e.astype(float)
        x = ((uv@np.linalg.inv(k).T*z.reshape(-1,1)-e[:3,3])@e[:3,:3])[used]
    need(np.isfinite(x).all(), "non-finite vertex")
    f = renum[tris]
    counts = dict(valid=int(valid.sum()), vertices=len(x), faces=len(f), candidates=len(keep),
                  unsupported=int((~supported).sum()), jump_rejected=int(supported.sum()-len(f)))
    need(counts["candidates"] == counts["unsupported"]+counts["jump_rejected"]+len(f), "face accounting")
    return x, f, counts


def concatenate(blocks):
    import numpy as np
    xs, fs, offset = [], [], 0
    for x, f in blocks:
        if not len(f):
            continue
        need(len(x) and f.min() >= 0 and f.max() < len(x), "face index")
        xs.append(x)
        fs.append(f+offset)
        offset += len(x)
    need(xs, "no supported surface")
    return np.concatenate(xs), np.concatenate(fs)


def write_mesh(path, xyz, faces):
    import open3d as o
    import numpy as np
    need(not path.exists() and len(faces) > 0 and np.isfinite(xyz).all(), "mesh output")
    mesh = o.geometry.TriangleMesh(o.utility.Vector3dVector(xyz.astype("f8")),
                                   o.utility.Vector3iVector(faces.astype("i4")))
    need(o.io.write_triangle_mesh(str(path),mesh,write_ascii=False), path)
    check = o.io.read_triangle_mesh(str(path))
    need(np.array_equal(np.asarray(check.vertices),xyz) and
         np.array_equal(np.asarray(check.triangles),faces), "PLY round trip")
    return dict(path=str(path), sha256=sha(path), vertices=len(xyz), faces=len(faces), bad=0, columns={},
                open3d=o.__version__)


def export(req, data, d, arm):
    import numpy as np
    import PIL
    mm, origin, views = data
    pile = req["mode"] == "Pile"
    native_mm = 1000. if pile else mm
    need(arm in ARMS and [row[0] for row in views] == VIEWS, "control or views")
    blocks, rows = [], []
    t0 = time.monotonic()
    for i,z,k,e,mask,dk,de in views:
        used = z if arm == "bare" else np.where(mask,z,0)
        x, f, stats = triangulate(k,e,used,native_mm)
        blocks.append((x,f))
        stats.update(camera=i, grid=list(z.shape), pixels=z.size, finite_depth_pixels=int(np.isfinite(z).sum()),
                     nonfinite_depth_pixels=int((~np.isfinite(z)).sum()), fg_pixels=int(mask.sum()),
                     nonpositive_finite=int((np.isfinite(z) & (z <= 0)).sum()),
                     mask_removed_positive=int((~mask & np.isfinite(z) & (z>0)).sum()) if arm=="mask" else 0,
                     mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(), K=k.tolist(), E=e.tolist(),
                     delta_k=dk, delta_e=de)
        rows.append(stats)
        need(stats["valid"]+stats["mask_removed_positive"]+stats["nonpositive_finite"]+
             stats["nonfinite_depth_pixels"] == z.size, "depth accounting")
    x, f = concatenate(blocks)
    del blocks
    info = dict(arm=arm, views=rows, normalized_to_mm=mm, origin_mm=origin.tolist(),
                source_mm_per_unit=native_mm, numpy=np.__version__, pillow=PIL.__version__)
    if pile:
        if arm == "bare":
            native = write_mesh(d/"bare-meters.ply", x, f)
            need(native["sha256"] == req["input"]["native_mesh"]["sha"], "Pile original mesh differs")
            info["original_world_mesh"] = native
        xn = (x*1000.-origin)/mm
        err = float(abs(xn*mm+origin-x*1000.).max())
        need(err < 1.e-7, "normalization round trip in mm")
        info["conversion_error_mm"] = err
        x = xn
    info["mesh"] = write_mesh(d/(arm+".ply"), x, f)
    info["seconds"] = time.monotonic()-t0
    return info


def destination(req):
    kind = req["mode"]
    if kind == "Pile":
        kind += "-"+req["input"]["receipt"][:16]
    return g.safe(j/f"out/R174/direct/{kind}/scan{req['scan']}", j)


def verified(req):
    root = destination(req)
    done = g.safe(root/"complete.json", root)
    state = read(done)
    d = g.safe(Path(state["attempt"]), root)
    need(d.parent == root and re.fullmatch(r"attempt-\d+", d.name) and state["request"] == req,
         "direct receipt")
    files = ["request.json", "bare.json","mask.json","bare.ply","mask.ply"]
    if req["mode"] == "Pile":
        files.append("bare-meters.ply")
    checked_files(d, state["files"], files)
    need(read(d/"request.json") == req, "direct inputs changed")
    for arm in ARMS:
        item = read(d/(arm+".json"))
        mesh = item["mesh"]
        need(item == state["results"][arm] and item["arm"] == arm and mesh["path"] == str(d/(arm+".ply"))
             and mesh["sha256"] == state["files"][arm+".ply"] and mesh["bad"] == 0 and
             [v["camera"] for v in item["views"]] == VIEWS, "direct artifact")
        for k in ("vertices","faces"):
            need(mesh[k] > 0 and mesh[k] == sum(row[k] for row in item["views"]), "direct face or vertex count")
    if req["mode"] == "Pile":
        need(state["files"]["bare-meters.ply"] == req["input"]["native_mesh"]["sha"], "original Pile SHA")
    return state, sha(done)


def build(req, complete):
    root = destination(req)
    root.mkdir(exist_ok=True, parents=True)
    done = g.safe(root/"complete.json", root)
    if done.exists():
        return verified(req)
    need(shutil.disk_usage(j).free > 2 << 30, "low space")
    d = g.safe(root/f"attempt-{time.time_ns()}", root)
    d.mkdir()
    q.save(d/"request.json", req)
    status = dict(start=time.time(), results={}, request=req, attempt=str(d))
    print("BUILD", d, flush=True)
    try:
        data = planes(req)
        for arm in ARMS:
            item = export(req, data, d, arm)
            q.save(d/(arm+".json"), item)
            status["results"][arm] = item
        need(request(req["mode"], req["scan"], complete) == req, "changed during construction")
        files = {p.name:sha(p) for p in d.iterdir() if p.is_file()}
        q.save(done, dict(status, files=files, sealed=time.time()))
        return verified(req)
    except Exception:
        q.save(d/"failure.json", dict(status, error=traceback.format_exc(), end=time.time()))
        raise


def score_request(req, arm):
    need(arm in ARMS, "score arm")
    state, stamp = verified(req)
    meta, n = req["input"], req["scan"]
    label = f"R174-direct-{req['mode']}-{arm}-{stamp[:16]}"
    return dict(scan=n, label=label, mode=req["mode"], arm=arm, protocol="fixed23", seed=23, receipt=stamp,
                source=meta["source"], field=meta["field"], mesh=state["results"][arm]["mesh"],
                input_receipt=meta["receipt"], direct=str(destination(req)/"complete.json"),
                commit=q.DP_PIN, truth=g.check(j,n), scripts=s.SCRIPTS, queue=s.QUEUE, gt_script=s.TRUTH,
                score_script=BASE, adapter=sha(FILE), density_mm=.2, truncation_mm=20, patch_mm=60,
                mask_cull=False, workers=2, threads=1, gpu=False)


def score_check(req):
    root = g.safe(j/f"out/scores/{req['label']}/fixed23/scan{req['scan']}", j)
    done = g.safe(root/"complete.json", root)
    state = read(done)
    a = g.safe(Path(state["attempt"]), root)
    need(a.parent == root and state["mode"] == req["label"] and state["scan"] == req["scan"] and
         state["mesh"] == req["mesh"]["sha256"] and state["protocol"] == "fixed23", "score receipt")
    checked_files(a, state["files"], ["request.json","results.json","exit.json","distances.json",
                                      "evaluate.log","commands.json","process.json"])
    need(read(a/"request.json") == req and read(a/"exit.json")["rc"] == 0, "score identity")
    stat = read(a/"distances.json")
    need(stat["artifacts"]["fuse_post.ply"][1] == req["mesh"]["sha256"] and
         read(a/"results.json") == state["results"] and
         all(stat["metrics"][k] == state[k] for k in ("F1","F5","cap20")), "score results")
    s.validate(state["results"], stat["metrics"])
    return dict(complete=str(done), sha256=sha(done), metrics=stat["metrics"], converted=stat["converted"],
                results=state["results"])


def one(a, n):
    import fcntl
    mode = a.mode
    with g.safe(j/"logs/dtu-score.lock", j).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        req = request(mode,n,a.pile)
        if a.verify:
            planes(req)
            if (destination(req)/"complete.json").exists():
                verified(req)
            print("VERIFIED", mode, n, req["input"]["receipt"], flush=True)
            return
        state, stamp = build(req,a.pile)
    for arm in ARMS:
        info = state["results"][arm]
        print(mode,n,arm,"V",info["mesh"]["vertices"],"F",info["mesh"]["faces"],
              "bad_field",req["input"]["field"]["bad"],
              "bad_z",sum(v["nonfinite_depth_pixels"] for v in info["views"]),flush=True)
    print("SEALED", stamp, destination(req), flush=True)
    if a.build_only:
        return
    scores, errors = {}, {}
    for arm in ARMS:
        try:
            with g.safe(j/"logs/dtu-score.lock", j).open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                sc = score_request(req, arm)
                need(sc["receipt"] == stamp, "pairing changed")
                env = dict(DIRECT174_MODE=mode, DIRECT174_ARM=arm, DIRECT174_PILE=str(a.pile or ""))
                with patch.dict(os.environ, env), patch.object(s,"inputs",lambda *unused:sc), patch.object(s,"SCRIPT",FILE):
                    s.score(j,dp,g,q,n,sc["label"],"fixed23")
                scores[arm] = score_check(sc)
            m = scores[arm]["metrics"]
            print(f"{n} {mode} {arm} CD={m['keep']:.6f} d2s={m['d2s']['keep']:.6f} s2d={m['s2d']['keep']:.6f}",
                  flush=True)
        except Exception:
            errors[arm] = traceback.format_exc()
            traceback.print_exc()
    if errors:
        dest = g.safe(destination(req)/f"incomplete-{time.time_ns()}.json", j)
        q.save(dest,dict(direct=stamp, scores=scores, scan=n, mode=mode, errors=errors))
        raise RuntimeError(f"unscored {sorted(errors)} see {dest}")
    delta = {k:scores["mask"]["results"][k]-x for k,x in scores["bare"]["results"].items()}
    dest = g.safe(destination(req)/f"paired-{time.time_ns()}.json", j)
    q.save(dest,dict(direct=stamp, scores=scores, scan=n, mode=mode, mask_minus_bare_mm=delta))
    print("PAIRED",mode,n,"mask-bare",f"{delta['overall']:+.6f}",dest,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode")
    p.add_argument("scans",type=int,nargs="+")
    p.add_argument("--pile",type=Path)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--build-only",action="store_true")
    p.add_argument("--protocol",choices=("fixed23",),default="fixed23",help=argparse.SUPPRESS)
    p.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    a = p.parse_args()
    setup()
    if a.worker:
        n, = a.scans
        mode, arm = os.environ["DIRECT174_MODE"], os.environ["DIRECT174_ARM"]
        pile = os.environ["DIRECT174_PILE"]
        req = request(mode,n,Path(pile) if pile else None)
        sc = score_request(req,arm)
        label = sc["label"]
        root = g.safe(j/f"out/scores/{label}/fixed23/scan{n}",j)
        wd = g.safe(a.worker,root)
        need(a.mode == label and wd.parent == root and re.fullmatch(r"attempt-\d+",wd.name), "score worker")
        with patch.object(s,"inputs",lambda *unused:sc), patch.object(s,"SCRIPT",FILE):
            return s.measure(j,dp,g,q,wd,n,label,"fixed23")
    need(a.mode in MODES and len(set(a.scans)) == len(a.scans), "mode or scans")
    need((a.mode == "Pile") == bool(a.pile) and (not a.pile or len(a.scans) == 1), "Pile trial")
    failed = []
    for n in a.scans:
        try:
            one(a,n)
        except Exception:
            failed.append(n)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"unresolved scans {failed}")


if __name__ == "__main__":
    main()
