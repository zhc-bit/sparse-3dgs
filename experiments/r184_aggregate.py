"""Audit the R181 FatesGS run/verify receipts from both DTU input producers.

With R exported, python -Bu r184_aggregate.py [--partial].  No GPU, training,
rescoring, package installs or modifications to any previous run are needed.
The source of truth is a published per-scan receipt corroborated by a completed
session row and the matching native metric artifacts. Multiple identical
run/verify rows count once, even if a multi-scene session was interrupted.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time


ROOT = Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab/final-31184735")
ORDER = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
PILOT = (24, 40)
ORIGINAL = ("f44f2b472b28413db68955b7971c8714c71a9947562b79f13aa0a13e960cddf8",
            "9640d492806ffeb395f587ae5644743fc0d3c8d9fa4a6eb7ba05adb57785fd91")
ADAPTER = "8898e45c0fa8c1a70cf32801f2d24a40aa0f0aceda570073c7bd133a31e182bb"
ADAPTER110 = "f32035caecd214354291a48170e1b227d2029a751d465b059e7f96913e7ec734"
PRIOR = "195feeb9070372957aace3d4c134a471293ef73bb1cc3e6e0f00f49e7d1d8867"
SCORER = "ab3ae28d36653c138e5fda623dcbd37d5203a235c3013cd115f68baeb531a752"
EVAL = "927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
FATES = "a721d3181ace57f79e3e65db4a45b7501a21798e"
FIELDS = ("CD_mm", "recon_to_gt_mm", "gt_to_recon_mm", "P1_pct", "R1_pct",
          "F1_1mm_pct", "P5_pct", "R5_pct", "F1_5mm_pct", "cap20_mm")


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(base, p):
    need(base in p.parents and p.resolve() == p and not p.is_symlink(), p)
    return p


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pin(h):
    need(isinstance(h, str) and re.fullmatch("[0-9a-fA-F]{64}", h), ("invalid SHA256", h))
    return h.lower()


def doc(base, p, expected=None):
    data = safe(base, p).read_bytes()
    h = sha(data)
    need(expected is None or pin(expected) == h, ("changed artifact", p))
    return json.loads(data), h


def number(x, hi=100.):
    need(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= hi, ("metric", x))
    return float(x)


def metrics(row, m, risk):
    v = row["FatesGS"]
    a, c, cd = [number(m[k], 20.) for k in ("accuracy_mm", "completeness_mm", "chamfer_mm")]
    need(abs(cd - (a+c)/2) < 1.e-10 and max(a,c) < 20 and
         abs(cd-risk["keep"]) < 1.e-10, "directional CD")
    vals = [cd, a, c]
    for k in ("F1", "F5"):
        p, r, f = [number(risk[q+k]) for q in ("d2s_", "s2d_", "")]
        need(abs(f-2*p*r/max(p+r, 1.e-10)) < 1.e-9, ("F score", k))
        vals.extend([p, r, f])
    vals.append(number(risk["cap20"], 20.))
    need(all(abs(number(v[k])-x) < 1.e-9 for k,x in zip(
        ("CD", "A", "C", "F1", "F5", "cap"), [cd,a,c,vals[5],vals[8],vals[9]])),
        ("session disagrees with native metrics", row["n"]))
    need(all(vals[i] <= vals[i+3] + 1.e-9 for i in (3,4,5)), "nonmonotone threshold")
    return dict(zip(FIELDS, vals))


def check(base, n, row, scorer):
    root = safe(base, base/("scan%d" % n))
    cp = root/"complete.json"
    need(row["n"] == n and row["receipt"] == str(cp), ("wrong receipt", n))
    seal, stamp = doc(root, cp, row["sha256"])
    wd = safe(root, Path(seal["attempt"]))
    need(wd.parent == root and re.fullmatch(r"attempt-[0-9]+", wd.name) and
         seal["schema"] == "r181.fatesgs.1" and seal["scan"] == n and
         seal["controller"] == scorer and seal["audit"] == row["source"] and
         seal["native"] == row["native"], ("score identity", n))
    doc(wd, wd/"ready.json", stamp)
    native, _ = doc(wd, wd/"native.json", seal["native"])
    req, files, result = native["request"], native["files"], native["result"]
    src = req["source"]
    need(native["attempt"] == str(wd) and req["mode"] == "FatesGS" and
         req["scan"] == n and req["views"] == 3 and req["seed"] == 23 and req["workers"] == 2 and
         req["controller"] == scorer and req["evaluator"] == EVAL and req["program"] == UNIFIED and
         req["versions"] == row["versions"] and src["identity"] == row["source"] and
         src["iteration"] == 15000 and src["upstream"] == FATES and
         src["branch"] == "native bounded TSDF fuse_post" and
         src["field"]["sha256"] == row["field"] and src["post"]["sha256"] == row["mesh"] ==
         req["mesh_sha"] and Path(req["mesh"]).name == "fuse_post.ply" and
         row["camera"] == req["camera_file"] and result["world_sha"] == row["world"],
         ("unmatched native scoring request", n))
    scores = []
    for key, name in (("metrics", "metrics.json"), ("risk", "risk.json"), ("trace", "dtueval-trace.json")):
        rel = "output/" + name
        need(files[rel] == row[key], ("metric file identity", n, key))
        scores.append(doc(wd, wd/rel, row[key])[0])
    m, risk, trace = scores
    need(m == result["score"] and risk == result["row"] and trace["mode"] == "official" and
         trace["worker_count"] == 2 and trace["metrics_sha256"] == row["metrics"] and
         [m["inputs"][k] for k in ("density_mm","patch_mm","truncation_mm","metres_to_mm")] ==
         [.2, 60., 20., 1000.], ("wrong score protocol", n))
    return metrics(row, m, risk)


def collect(r, adapter, prior, scorer, adapter110=ADAPTER110):
    base = safe(r, r/"out/R181/FatesGS")
    sessions = safe(base, base/"sessions")
    need(sessions.is_dir(), "missing R181 score sessions")
    found = {}
    versions = None
    for path in sorted(sessions.glob("*/request.json")):
        run = path.parent
        req, request_sha = doc(sessions, path)
        if req["operation"] not in ("run", "verify"):
            continue
        for f in sorted(run.glob("scan*.json")):
            match = re.fullmatch(r"scan([0-9]+)\.json", f.name)
            need(match, ("unexpected scene filename", f))
            n = int(match[1])
            need(n in ORDER and req["scans"].count(n) == 1, ("wrong scene", f))
            pair = ORIGINAL if n in PILOT else (adapter110 if n == 110 else adapter, prior)
            need((req["adapter"],req["prior"]) == pair and scorer in req["pins"].values(),
                 ("wrong adapter, prior or evaluator", f, req["adapter"], req["prior"]))
            row, row_sha = doc(run, f)
            if versions is None:
                versions = req["versions"]
            need(row["versions"] == req["versions"] == versions, ("software drift", f))
            witness = dict(file=str(f), sha256=row_sha, operation=req["operation"],
                           request_sha256=request_sha)
            if n in found:
                need(found[n]["receipt_row"] == row, ("conflicting scores", n, f))
                found[n]["sessions"].append(witness)
            else:
                found[n] = dict(scan=n, cohort="R181" if n in PILOT else ("R184B" if n == 110 else "R184"),
                                metrics=check(base,n,row,scorer), receipt_row=row,
                                sessions=[witness], adapter=pair[0], prior=pair[1])
    return [found[n] for n in ORDER if n in found]


def write(p, data):
    with p.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    need(p.read_bytes() == data, ("failed readback", p))
    return sha(data)


def report(r, rows, partial, scorer):
    ids = [q["scan"] for q in rows]
    missing = [n for n in ORDER if n not in ids]
    need(partial or not missing, ("not all 15 verified; use --partial for progress", missing))
    tag = "partial" if missing else "full15"
    means = {k:math.fsum(x["metrics"][k] for x in rows)/len(rows) for k in FIELDS} if rows else None
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["scan","cohort",*FIELDS,"receipt_sha256","mesh_sha256"])
    for q in rows:
        v = q["receipt_row"]
        writer.writerow([q["scan"], q["cohort"], *[q["metrics"][k] for k in FIELDS],
                         v["sha256"], v["mesh"]])
    out = safe(r,r/"reports184"/("%s-%s" % (tag,time.time_ns())))
    out.mkdir(parents=True)
    csv_sha = write(out/"scenes.csv", table.getvalue().encode("utf8"))
    obj = dict(status=tag, full15=not missing, completed=len(rows), scans=ids,
               predefined=list(ORDER), missing=missing, equal_scene_mean=means,
               scope="verified subset only" if missing else "all 15 DTU scenes",
               method="FatesGS, 3 views 22/25/28, DP-GS dense/fused.ply, Marigold, 15000 steps, fuse_post",
               initialization_note="Scan110 uses the DP-GS release PLY with unknown producer and no visibility records. XYZ/RGB preserved, zero normals added. Other scans use COLMAP dense inputs.",
               metrics="CD mean of retained directions (<20 mm). P/R/F before truncation in percent. Equal scene weights.",
               scorer_sha256=scorer, aggregate_sha256=sha(Path(__file__).read_bytes()),
               csv_sha256=csv_sha, rows=rows)
    summary_sha = write(out/"summary.json",(json.dumps(obj, indent=2, allow_nan=False)+"\n").encode("utf8"))
    digest = write(out/"SHA256SUMS", ("%s  scenes.csv\n%s  summary.json\n" % (csv_sha,summary_sha)).encode())
    print("FATES184_SUBSET" if missing else "FATES184_MEAN15", ids, means, "missing", missing, flush=True)
    print("FATES184_OUTPUT", out, "summary_sha256",summary_sha,"manifest_sha256",digest,flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial", action="store_true", help="label and export a verified subset")
    ap.add_argument("--adapter-sha", type=pin, default=ADAPTER, help="R184 adapter only")
    ap.add_argument("--adapter110-sha", type=pin, default=ADAPTER110, help="R184B scan110 only")
    ap.add_argument("--predict-sha", type=pin, default=PRIOR, help="R184 Marigold producer only")
    ap.add_argument("--score-sha", type=pin, default=SCORER, help="R181 scoring entry for both cohorts")
    a = ap.parse_args()
    root = Path(os.environ["R"])
    need(root == ROOT and root.is_dir() and root.resolve() == root, "unexpected job root")
    rows = collect(root, a.adapter_sha, a.predict_sha, a.score_sha, a.adapter110_sha)
    report(root,rows,a.partial,a.score_sha)


if __name__ == "__main__":
    main()
