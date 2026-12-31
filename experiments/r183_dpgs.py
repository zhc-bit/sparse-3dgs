"""Score a sealed R182 mesh with unmodified DP-GS tnt_eval under Python 3.7.

Usage: R=... python -Bu r183_dpgs.py MAtCha Truck
Only express the mesh in official COLMAP coordinates. The upstream scorer
performs its own trajectory alignment into laser coordinates and all ICP.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import open3d as o

ROOTS = [Path("/UNICOMFS/sysu_xdliang_5/VRLab"),
         Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab")]
METHODS = {"MAtCha": ("R182-MAtCha", "mesh/tetra_mesh_binary_search_7.ply"),
           "Pile": ("R182", "Pile/surface_world.ply"),
           "FatesGS": ("R182-FatesGS", "mesh/surface_world.ply")}
SCENES = {"Truck": (251, .005), "Caterpillar": (383, .005),
          "Barn": (410, .010), "Ignatius": (263, .003)}


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def sha(p, expected=None):
    need(p.is_file() and p.resolve() == p, p)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    digest = h.hexdigest()
    need(expected is None or digest == expected, "digest mismatch " + str(p))
    return digest


def load(p, expected=None):
    sha(p, expected)
    return json.loads(p.read_bytes())


def save(p, item):
    with p.open("x") as f:
        json.dump(item, f, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())


def convert(mesh, dst, world, tr):
    t = o.io.read_triangle_mesh(str(mesh))
    v, f = np.asarray(t.vertices), np.asarray(t.triangles)
    need(len(v) == world["vertices"] and len(f) == world["faces"] and
         len(f) > 0 and f.min() >= 0 and f.max() < len(v), "mesh topology")
    q = v @ tr[:3, :3].T + tr[:3, 3]
    need(np.isfinite(q).all(), "nonfinite vertex")
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
              "property double x\nproperty double y\nproperty double z\n"
              "element face %d\nproperty list uchar int vertex_indices\nend_header\n")
    with dst.open("xb") as out:
        out.write((header % (len(q), len(f))).encode("ascii"))
        q.astype("<f8", copy=False).tofile(out)
        for start in range(0, len(f), 500000):
            faces = f[start:start + 500000]
            data = np.empty(len(faces), dtype=[("n", "u1"), ("indices", "<i4", (3,))])
            data["n"] = 3
            data["indices"] = faces
            data.tofile(out)
    back = o.io.read_triangle_mesh(str(dst))
    need(np.array_equal(q, np.asarray(back.vertices)) and
         np.array_equal(f, np.asarray(back.triangles)), "PLY round trip changed geometry or indexing")
    return dict(vertices=len(q), faces=len(f), roundtrip_max_error=0., sha256=sha(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=METHODS)
    ap.add_argument("scene", choices=SCENES)
    a = ap.parse_args()
    m, s = a.method, a.scene
    count, tau = SCENES[s]
    key, rel = METHODS[m]
    r = Path(os.environ["R"])
    need(r.resolve() == r and any(k in r.parents for k in ROOTS), "workspace")
    base, work = r/"eval/R182"/s, r/"protocol183"
    run = work/"tnt_eval/run.py"
    need(work.resolve() == work and run.resolve() == run and run.is_file(), "upstream path")
    # Git blobs of hanl2010/DP-GS dc1ce835ea3c6bb7887333c50df7a13497a45c09.
    pinned = {
        "config.py": "7fa48e73ede42d3c8d0e86cbd0539e922e0cdb06",
        "evaluation.py": "31d77f4f0a1e485e12b11e914dd829a760e89d14",
        "plot.py": "e24205e0482a0bdbc224453ebad30ccab98ba99d",
        "registration.py": "f4d905e825bf11d95113d578e468ab099915ccff",
        "run.py": "e9a4a34973a0da09c6ccc5a40e2b4bc4613c6701",
        "trajectory_io.py": "fdff6c8b04b81ce4a999b4c44eeb72b37e4dbf30",
        "util.py": "1d83da74be257c9e009cc8b7ba782d2edf97d319",
    }
    for filename, wanted in pinned.items():
        file = run.parent/filename
        sha(file)
        data = file.read_bytes()
        need(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == wanted, filename)
    candidates = list((base/m).glob("attempt-*/eval-*/truth.json"))
    if (m, s) == ("Pile", "Truck") and not candidates:
        candidates = list(base.glob("attempt-*/eval-*/truth.json"))
    need(candidates, "await sealed truth.json")
    dirs = sorted(p.parent for p in candidates)
    need(len({load(p/"seal.json")["complete_sha256"] for p in dirs}) == 1,
         "ambiguous completed meshes")
    src = dirs[0]
    seal, align, truth = [load(src/n) for n in ("seal.json", "alignment.json", "truth.json")]
    d = r/"out"/key/s/src.parent.name
    need(str(d) == seal["attempt"] and seal.get("method", m) == m and
         seal.get("scene", s) == s, "wrong attempt")
    complete = load(d/"complete.json", seal["complete_sha256"])
    world, cfg = complete["world"], complete["config"]
    mesh = d/rel
    need(cfg["scene"] == s and cfg["N"] == world["sources"] == 10 and
         sha(mesh, world["sha"]) == seal["mesh_sha256"] == complete["files"][rel], "mesh seal")
    rec = load(d/"inputs.json", complete["files"]["inputs.json"])
    inp = r/("tnt" if s == "Truck" else "gof/tnt")/s/"input.json"
    need(str(inp) == rec["input"] and rec["input_sha256"] == seal["input_sha256"], "input origin")
    photos = load(inp, rec["input_sha256"])["photos"]
    ids = list(range(0, count, count//9))
    need(len(photos) == len(rec["cameras"]) == 10 and align["aligned"] and
         all(align["gates"].values()) and [v["nearest_joint"] for v in align["frame_details"]] == ids,
         "invalid alignment")
    for i, p, cam in zip(ids, photos, rec["cameras"]):
        need(p["name"] == cam["name"] == "%06d.jpg" % (i+1) and
             p["sha256"] == cam["sha256"] and p["E"] == cam["original_w2c"] and
             p["K"] == cam["native_K" if m == "Pile" else "original_K"], "camera drift")
        sha(inp.parent/"images"/p["name"], p["sha256"])
    for suffix in (".ply", ".json", "_trans.txt", "_mapping_reference.txt", "_COLMAP_SfM.log"):
        name = s + suffix
        sha(base/name, truth["sha256"][name])
    tr = np.asarray(align["original_to_official_colmap"], dtype=float)
    need(np.linalg.det(tr[:3, :3]) > 0 and np.allclose(tr[3], [0, 0, 0, 1]) and
         np.allclose(np.loadtxt(base/(s+"_trans.txt")) @ tr, align["original_to_gt"]),
         "invalid coordinate transform")
    out = work/"out"/m/s/("eval-%d" % time.time_ns())
    need(out.resolve() == out, "destination")
    out.mkdir(parents=True)
    print("R183_BEGIN", m, s, out, flush=True)
    ply = out/"eval_input.ply"
    converted = convert(mesh, ply, world, tr)
    args = [sys.executable, "-B", "-u", str(run), "--dataset-dir", str(base),
            "--traj-path", str(base/(s+"_COLMAP_SfM.log")), "--ply-path", str(ply),
            "--out-dir", str(out)]
    info = dict(method=m, scene=s, tau_m=tau, source=str(src), mesh=str(mesh),
                python=sys.version, open3d=getattr(o, "__version__", "binary"), numpy=np.__version__,
                argv=args, converted=converted, original_to_official_colmap=tr.tolist(),
                seal=seal, truth_sha256=truth["sha256"], alignment_sha256=sha(src/"alignment.json"),
                upstream={p.name:sha(p) for p in sorted(run.parent.glob("*.py"))},
                driver_sha256=sha(Path(__file__).absolute()))
    save(out/"prepared.json", info)
    t = time.monotonic()
    with (out/"run.log").open("xb") as log:
        subprocess.run(args, cwd=str(out), stdout=log, stderr=subprocess.STDOUT, check=True)
    with (out/"result.csv").open(newline="") as f:
        row, = list(csv.DictReader(f))
    p, rcl, score = [float(row[k]) for k in ("precision", "recall", "fscore")]
    raw = np.loadtxt(out/(s+".prf_tau_plotstr.txt"))
    need(all(0 <= x <= 1 for x in (p, rcl, score)) and p+rcl > 0 and
         abs(score - 2*p*rcl/(p+rcl)) < 1e-12 and np.allclose(raw[:4], [p,rcl,score,tau]),
         "invalid score or tau")
    sha(mesh, world["sha"])
    sha(ply, converted["sha256"])
    info.update(precision=p, recall=rcl, f1=score, result_sha256=sha(out/"result.csv"),
                log_sha256=sha(out/"run.log"), score_seconds=time.monotonic()-t)
    save(out/"receipt.json", info)
    ply.unlink()
    print("R183_SCORE", m, s, p, rcl, score, out/"receipt.json", sha(out/"receipt.json"), flush=True)


if __name__ == "__main__":
    main()
