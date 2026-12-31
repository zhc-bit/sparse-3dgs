"""Post-freeze Truck geometry evaluation. Never imported by reconstruction.

The scene bundle uses Zip64 offsets. Only the published calibration tail and
the two compressed Truck files (crop, laser points) are requested. A full ZIP
response is rejected before reading. Calibration is checked before laser data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import urllib.request
import zlib
import numpy as np

ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
V100 = Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab")
REV = "97fdca8e52b9543c229b8053eda4b738a995cb39"
BASE = "/datasets/ZipW/Training_TNT/resolve/" + REV + "/trainingdata.zip"
SIZE = 6253118539
TAIL = (6253090783, SIZE - 1)
PLY = (5782822481, 6095053987)
TAIL_SHA = "c8d74475a0a3e494fd22ae4c28b0425144759bbcaa9b19a2fd3514a7fb8e6e1e"
ZIP = {  # local header offset, compressed, uncompressed, CRC32 from Zip64 directory
    "Truck_COLMAP_SfM.log": (6253090783, 22619, 63753, 489582076),
    "Truck_mapping_reference.txt": (6253113458, 739, 2120, 700638373),
    "Truck_trans.txt": (6253114260, 181, 408, 2937604904),
    "Truck.json": (5782822481, 349, 631, 3316696289),
    "Truck.ply": (5782822876, 312231067, 411666453, 2015675550),
}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def publish(tmp, dst):
    if dst.exists():
        need(not dst.is_symlink() and sha(tmp) == sha(dst), "conflicting file " + str(dst))
    else:
        os.link(tmp, dst)
    tmp.unlink()


def save(path, obj):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    publish(tmp, path)


def download(dst, interval, host):
    start, end = interval
    size = end + 1 - start
    if dst.exists():
        need(not dst.is_symlink() and dst.stat().st_size == size, "wrong preloaded range")
        return
    part = dst.with_name(dst.name + ".part")
    need(not part.is_symlink(), "unsafe temporary path")
    for attempt in range(5):
        n = part.stat().st_size if part.exists() else 0
        need(n <= size, "oversized partial download")
        if n == size:
            break
        a = start + n
        try:
            req = urllib.request.Request("https://" + host + BASE,
                  headers={"Range": f"bytes={a}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=100) as res:
                need(res.status == 206 and res.headers.get("Content-Range") ==
                     f"bytes {a}-{end}/{SIZE}", "Range ignored or mismatched")
                with part.open("ab") as f:
                    while n < size:
                        block = res.read(min(1 << 20, size - n))
                        if not block:
                            raise EOFError("range cut short")
                        f.write(block)
                        n += len(block)
                        if n % (32 << 20) == 0 or n == size:
                            print("R182_FETCH", dst.name, n, size, flush=True)
                break
        except (OSError, EOFError, ValueError) as error:
            print("R182_RETRY", attempt, type(error).__name__, n, flush=True)
            if attempt == 4:
                raise
            time.sleep(2)
    need(part.stat().st_size == size, "incomplete range")
    publish(part, dst)


def extract(base, fname, interval, host, scene="Truck", members=ZIP):
    arc = base / fname
    download(arc, interval, host)
    if interval == TAIL:
        need(sha(arc) == TAIL_SHA, "unexpected Truck metadata")
    with arc.open("rb") as f:
        for name, (off, comp, real, crc) in members.items():
            if not interval[0] <= off <= interval[1]:
                continue
            f.seek(off - interval[0])
            sig, _, flags, method, _, _, c, x, y, nl, ex = struct.unpack("<4s5H3L2H", f.read(30))
            need((sig, flags, method, c, x, y) == (b"PK\x03\x04", 0, 8, crc, comp, real),
                 "unexpected ZIP header " + name)
            need(f.read(nl).decode() == scene + "/" + name, "unexpected ZIP member")
            f.seek(ex, 1)
            dst = base / name
            if dst.is_file():
                need(not dst.is_symlink() and dst.stat().st_size == real, "wrong size " + name)
                cc = 0
                with dst.open("rb") as old:
                    for v in iter(lambda: old.read(1 << 20), b""):
                        cc = zlib.crc32(v, cc)
                need(cc == crc, "cached CRC " + name)
                continue
            tmp = dst.with_name(name + f".{os.getpid()}.tmp")
            dec = zlib.decompressobj(-15)
            left, total, cc = comp, 0, 0
            with tmp.open("xb") as out:
                while left:
                    data = f.read(min(1 << 20, left))
                    need(data, "short archive")
                    left -= len(data)
                    chunk = dec.decompress(data, min(32 << 20, real+1-total))
                    total += len(chunk)
                    need(total <= real and not dec.unconsumed_tail, "invalid deflate stream")
                    cc = zlib.crc32(chunk, cc)
                    out.write(chunk)
            need(dec.eof and not dec.unused_data and total == real and cc == crc, "CRC " + name)
            publish(tmp, dst)
            print("R182_READY", dst, real, flush=True)


def similarity(x, y):
    a, b = x.mean(0), y.mean(0)
    u, sv, vt = np.linalg.svd((y - b).T @ (x - a))
    need(sv[1] > 1.e-6 * sv[0], "degenerate trajectory")
    d = np.array([1., 1., np.sign(np.linalg.det(u @ vt))])
    rot = (u * d) @ vt
    scale = np.dot(d, sv) / np.square(x - a).sum()
    need(scale > 0 and abs(np.linalg.det(rot)-1) < 1e-7, "invalid similarity")
    tr = np.eye(4)
    tr[:3, :3] = scale * rot
    tr[:3, 3] = b - scale * rot @ a
    return tr, rot


def move(x, tr):
    return x @ tr[:3, :3].T + tr[:3, 3]


def alignment(base, photos, scene="Truck", count=251):
    ids = np.arange(0, count, count//9)
    need(len(ids) == 10, "wrong split")
    names = [f"{i+1:06}.jpg" for i in ids]
    need([p["name"] for p in photos] == names, "wrong ten input frames")
    src = np.linalg.inv(np.array([p["E"] for p in photos], float))
    lines = (base / (scene + "_COLMAP_SfM.log")).read_text().splitlines()
    need(len(lines) == count*5 and all(list(map(int, lines[5*i].split()))[:2] == [i, i]
                                    for i in range(count)), "unrecognized frame numbering")
    cam = np.array([[list(map(float, lines[i*5+j].split())) for j in range(1, 5)]
                    for i in range(count)])
    need(np.allclose(np.linalg.det(cam[:, :3, :3]), 1, atol=1e-4), "invalid reference camera")
    raw = np.loadtxt(base / (scene + "_trans.txt"))
    x, y = src[:, :3, 3], cam[:, :3, 3]
    dst = move(y, raw)
    ref = dst[ids]
    fit, rot = similarity(x, y[ids])
    tr = raw @ fit
    pred = move(x, tr)
    dist = np.linalg.norm(pred[:, None, :] - dst[None, :, :], axis=-1)
    cos = np.einsum("nij,mij->nm", rot @ src[:, :3, :3], cam[:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((cos-1)*.5, -1., 1.)))
    # Frame identity is checked against all positions AND orientations.
    joint = np.hypot(dist / .05, ang / .5)
    nearest = joint.argmin(1)
    err = dist[np.arange(10), ids]
    deg = ang[np.arange(10), ids]
    loo = []
    for i in range(10):
        m = np.arange(10) != i
        ltr = raw @ similarity(x[m], y[ids[m]])[0]
        loo.append(float(np.linalg.norm(move(x[i], ltr)-ref[i])))
    alternate = {}
    interior = (ids > 0) & (ids < count - 1)
    for shift in (-1, 0, 1):
        idx = ids[interior] + shift
        alt, _ = similarity(x[interior], y[idx])
        alternate[str(shift)] = float(np.sqrt(np.mean(
            np.sum((move(x[interior], raw @ alt) - dst[idx])**2, axis=1))))
    gates = dict(exact_nearest_10=bool(np.array_equal(nearest, ids)),
                 max_center_le_0p20m=bool(err.max() <= .2),
                 median_center_le_0p05m=bool(np.median(err) <= .05),
                 max_angle_le_2deg=bool(deg.max() <= 2.),
                 median_angle_le_0p5deg=bool(np.median(deg) <= .5),
                 loo_max_le_0p20m=bool(max(loo) <= .2),
                 no_one_frame_ambiguity=bool(2*alternate["0"] < min(alternate["1"],alternate["-1"])))
    per = [dict(name=name, log_index=int(ids[i]), nearest_joint=int(nearest[i]),
                nearest_center=int(dist[i].argmin()), center_m=float(err[i]),
                orientation_deg=float(deg[i]), loo_m=loo[i]) for i, name in enumerate(names)]
    return dict(aligned=all(gates.values()), gates=gates, frame_details=per, shift_rmse_m=alternate,
                max_center_m=float(err.max()), median_center_m=float(np.median(err)),
                max_angle_deg=float(deg.max()), median_angle_deg=float(np.median(deg)),
                original_to_official_colmap=fit.tolist(), official_to_gt=raw.tolist(),
                original_to_gt=tr.tolist(), meters_per_input_unit=float(np.linalg.norm(tr[:3,0])),
                rule="10 camera centers, fixed filename correspondence, positive Sim(3), no GT point fitting")


def evaluate(base, mesh, world, initial, scene="Truck"):
    import open3d as o
    reg = o.pipelines.registration
    t = o.io.read_triangle_mesh(str(mesh))
    need(len(t.vertices) == world["vertices"] and len(t.triangles) == world["faces"],
         "sealed counts differ")
    t.remove_unreferenced_vertices()
    src = o.geometry.PointCloud()
    src.points = o.utility.Vector3dVector(np.asarray(t.vertices))
    del t
    gt = o.io.read_point_cloud(str(base / (scene + ".ply")))
    need(len(gt.points) and len(src.points), "empty input")
    vol = o.visualization.read_selection_polygon_volume(str(base / (scene + ".json")))
    tau = {"Truck": .005, "Ignatius": .003, "Barn": .010, "Caterpillar": .005}[scene]

    def sample(cloud, mat, step):
        copy = o.geometry.PointCloud()
        copy.points = o.utility.Vector3dVector(np.asarray(cloud.points))
        if mat is not None:
            copy.transform(mat)
        pts = vol.crop_point_cloud(copy)
        n = len(pts.points)
        need(n > 0, "empty crop")
        if step:
            return pts.voxel_down_sample(step)
        if n > 4_000_000:
            return pts.uniform_down_sample(int(round(n / 4_000_000.)))
        return pts

    tr = np.array(initial)
    trajectory = []
    # DP-GS scripts/tnt_eval/registration.py passes ICPConvergenceCriteria(1e-6,20)
    # positionally. The second positional argument is relative_rmse, not max_iteration.
    for step, cutoff in [(tau, 80*tau), (.5*tau, 20*tau), (None, 2*tau)]:
        s, g = sample(src, tr, step), sample(gt, None, step)
        result = reg.registration_icp(s, g, cutoff, np.eye(4),
                    reg.TransformationEstimationPointToPoint(True),
                    reg.ICPConvergenceCriteria(1e-6, 20))
        need(result.fitness > 0 and np.isfinite(result.transformation).all(), "ICP failed")
        tr = result.transformation @ tr
        stage = dict(voxel_m=step, cutoff_m=cutoff, source=len(s.points), target=len(g.points),
                     fitness=result.fitness, inlier_rmse_m=result.inlier_rmse, transform=tr.tolist())
        trajectory.append(stage)
        print("R182_ICP", stage, flush=True)
        del result, s, g
    s, g = sample(src, tr, .5*tau), sample(gt, None, .5*tau)
    p = float(np.mean(np.asarray(s.compute_point_cloud_distance(g)) < tau))
    r = float(np.mean(np.asarray(g.compute_point_cloud_distance(s)) < tau))
    f = 2*p*r/(p+r) if p+r else 0.
    return dict(scene=scene, open3d=o.__version__, protocol="independent DP-GS-style local evaluation",
                method="same vertex/crop/ICP/F1 rules, ten calibrated centers for initial Sim(3)",
                reference="https://github.com/hanl2010/DP-GS/tree/main/scripts/tnt_eval",
                source_vertices=len(src.points), laser_points=len(gt.points), evaluated_source=len(s.points),
                evaluated_target=len(g.points), initial=initial, registrations=trajectory,
                icp_criteria=dict(relative_fitness=1e-6, relative_rmse=20, max_iteration=30),
                tau_m=tau, voxel_m=tau/2, precision=p, recall=r, f1=f,
                final_to_initial_scale=float(np.linalg.norm(tr[:3,0])/np.linalg.norm(np.asarray(initial)[:3,0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt", type=Path, help="$R/out/R182/Truck/attempt-*")
    ap.add_argument("--sha256", required=True, help="complete.json digest from DONE182")
    ap.add_argument("--host", choices=["hf-mirror.com", "huggingface.co"], default="hf-mirror.com")
    ap.add_argument("--align-only", action="store_true")
    args = ap.parse_args()
    r = Path(os.environ["R"])
    d = args.attempt
    need(r.resolve() == r and (ROOT in r.parents or V100 in r.parents) and d.resolve() == d
         and d.parent == r / "out/R182/Truck" and d.name.startswith("attempt-"), "attempt path")
    mesh = d / "Pile/surface_world.ply"
    complete, inputs = d / "complete.json", d / "inputs.json"
    inp = r / "tnt/Truck/input.json"
    for path in (mesh, complete, inputs, inp):
        need(path.resolve() == path and path.is_file(), "missing or unsafe path " + str(path))
    need(sha(complete) == args.sha256, "completion SHA")
    done = json.loads(complete.read_text())
    need(done["world"]["sources"] == 10 and done["config"]["scene"] == "Truck"
         and sha(mesh) == done["world"]["sha"] == done["files"]["Pile/surface_world.ply"]
         and sha(inputs) == done["files"]["inputs.json"], "unsealed mesh or input receipt")
    receipt = json.loads(inputs.read_text())
    need(sha(inp) == receipt["input_sha256"] and str(inp) == receipt["input"], "modified inputs")
    photos = json.loads(inp.read_text())["photos"]
    need(len(photos) == len(receipt["cameras"]) == 10, "ten cameras required")
    for p, q in zip(photos, receipt["cameras"]):
        need(p["name"] == q["name"] and p["sha256"] == q["sha256"] and
             np.array_equal(p["E"], q["original_w2c"]), "pose drift")
    base = r / "eval/R182/Truck"
    out = base / d.name / f"eval-{time.time_ns()}"
    need(out.resolve() == out, "unsafe output")
    out.mkdir(parents=True)
    print("R182_EVAL", out, flush=True)
    records = dict(attempt=str(d), complete_sha256=args.sha256, mesh_sha256=done["world"]["sha"],
                   input_sha256=receipt["input_sha256"], evaluator_sha256=sha(Path(__file__)),
                   source=BASE, host=args.host)
    save(out / "seal.json", records)
    extract(base, "tail.range", TAIL, args.host)
    status = alignment(base, photos)
    status["metadata_sha256"] = TAIL_SHA
    status["solver_unit_m"] = status["meters_per_input_unit"] * receipt["gauge"]["scale"]
    save(out / "alignment.json", status)
    print("R182_ALIGNMENT", json.dumps(status), flush=True)
    need(status["aligned"], "ambiguous camera alignment; GT point cloud and scores withheld")
    if args.align_only:
        return
    extract(base, "laser.range", PLY, args.host)
    save(out / "truth.json", dict(crc_files=ZIP, sha256={n:sha(base/n) for n in ZIP},
                                   range_sha256=sha(base / "laser.range")))
    result = evaluate(base, mesh, done["world"], status["original_to_gt"])
    need(sha(mesh) == records["mesh_sha256"] and sha(complete) == args.sha256, "changed after freeze")
    save(out / "result.json", result)
    print("R182_SCORE", result["precision"], result["recall"], result["f1"],
          out / "result.json", sha(out / "result.json"), flush=True)


if __name__ == "__main__":
    main()
