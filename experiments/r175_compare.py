"""R175 comparison of one sealed official audit and its unified mesh scores.

export J V OREAD UNIFIED175 REF175
python -Bu r175_compare.py --audit "$J/out/R175/official-audit/<stamp>" [--strict] [--detail]
No prediction, evaluation, network, GPU, or input-file update. The pinned
reference JSON is a separate local artifact, never part of the repository.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean, median
import sys
import time
import traceback

THIS = Path(__file__).absolute()
REF = "2aa2bb20389c49ce4561b1ff7a5354eca6527b3f5a873ff4406d4b65e1d4f00b"
OREAD = "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
SEED = 173180
NBOOT = 100000
MARGIN = .020
DEV = {24, 37, 40, 106}
METRICS = ("CD", "A", "C", "F1", "F5", "cap")
DIGEST = re.compile(r"[0-9a-f]{64}")


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root, p):
    need(p.is_absolute() and root in p.parents and p.resolve() == p and not p.is_symlink(), p)
    return p


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p, pin=None):
    data = p.read_bytes()
    if pin is not None:
        need(digest(data) == pin, f"digest mismatch {p}")
    return json.loads(data)


def save(p, value):
    with p.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def module(j, env, name, pin):
    p = safe(j, Path(os.environ.get(env, THIS.with_name(name))))
    data = p.read_bytes()
    need(digest(data) == pin, env)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(spec)
    exec(compile(data, str(p), "exec"), m.__dict__)
    return m


def audit(j, o, root, ref, pin):
    within = safe(j, j/"out/R175/official-audit")
    safe(within, root)
    need(root.parent == within and root.name.isdecimal(), "specify a single timestamped audit")
    path = safe(root, root/"manifest.json")
    stamp = o.checksum(path)
    if pin is not None:
        need(pin == stamp, "unexpected audit manifest")
    manifest = read(path, stamp)
    wanted = {f"scan{n}.json" for n in o.ORDER} | {"report.json", "scenes.csv", "brief.txt"}
    need(set(manifest) == wanted and len(o.ORDER) == 15, "audit files")
    for name, h in manifest.items():
        need(o.checksum(safe(root, root/name)) == h, name)
    report = read(root/"report.json", manifest["report.json"])
    source = safe(j, j/"official-mast3r/DP-GS")
    need(report["program"] == OREAD and report["root"] == str(source) and
         report["source"]["commit_reference"] == o.COMMIT, "official deployment")
    paper = report["paper"]
    need(ref["format"] == "r175-reference-v1" and [r["n"] for r in ref["rows"]] == o.ORDER and
         ref["published"] == paper["printed"] and paper["transcribed_csv_sha256"] ==
         ref["sources"]["paper"]["sha256"] == o.PAPER_CSV, "paper identity")
    rows = []
    for old in ref["rows"]:
        n = old["n"]
        name = f"scan{n}.json"
        row = read(root/name, manifest[name])
        need(old["paper"] == o.PAPER[n] == row["paper_mm"] == paper["per_scene"][str(n)] and
             row["scan"] == n and row["complete"] == all(row["status"][k] == "complete"
             for k in ("train", "mesh", "eval")), f"scan {n} identity or completion")
        if row["status"]["train"] == "complete":
            tr = row["training"]
            need(tr["input"] == o.DATA[n][0] and 0 <= tr["field"]["bad"] <= tr["field"]["vertices"]
                 and tr["field"]["vertices"] > 0, "training evidence")
        if row["status"]["mesh"] == "complete":
            m = row["geometry"]["post"]
            need(row["status"]["train"] == "complete" and m["path"] ==
                 str(source/o.model_name(n)/"train/ours_10000/fuse_post.ply") and
                 m["bad"] == 0 and m["faces"] > 0 and DIGEST.fullmatch(m["sha256"]), "native mesh")
        if row["complete"]:
            v = row["evaluation"]
            s = v["metrics"]
            need(v["gt"] == o.DATA[n][1] and v["printed_matches"] and
                 all(0 <= s[k] < 20 for k in ("overall", "mean_d2s", "mean_s2d")) and
                 abs(s["overall"] - .5*(s["mean_d2s"]+s["mean_s2d"])) < 1e-10, "author score")
        rows.append(row)
    rebuilt = o.summary(rows, report["source"], report["log_index"], report["batch_rc"])
    need(report["summary"] == json.loads(json.dumps(rebuilt, allow_nan=False)), "audit summary")
    if not report["source"]["errors"]:
        need(report["source"]["scripts"] == o.PINS, "author source")
    need(o.checksum(path) == stamp, "audit changed")
    return report, rows, stamp


def verify_metrics(o, u, n, req, wd, result):
    s, r = result["score"], result["row"]
    x = s["inputs"]
    names = (f"ObsMask/ObsMask{n}_10.mat", f"ObsMask/Plane{n}.mat", f"Points/stl/stl{n:03d}_total.ply")
    checks = {k: x["truth"][Path(k).name] for k in names}
    need(len(x["truth"]) == 3 and o.data_signature(checks) == req["truth"] and
         (x["density_mm"], x["patch_mm"], x["truncation_mm"], x["metres_to_mm"]) == (.2,60.,20.,1000.),
         "truth or sampling protocol")
    t = read(wd/"output/dtueval-trace.json")
    need(t["mode"] == "official" and t["worker_count"] == u.WORKERS and
         t["raw_sample_count"] >= s["surface_samples_down"] >= s["prediction_points_in_mask"] > 0,
         "CPU evidence")
    shape = dict(data_down=[s["surface_samples_down"],3], dist_d2s=[s["prediction_points_in_mask"],1],
                 dist_s2d=[s["scan_points_above_plane"],1])
    for key in u.ARRAYS:
        need(t[key]["shape"] == shape[key] and t[key]["dtype"] == "<f8" and
             DIGEST.fullmatch(t[key]["sha256"]), key)
    for key, label, retained in (("d2s", "accuracy_mm", "prediction_points_retained"),
                                 ("s2d", "completeness_mm", "scan_points_retained")):
        need(0 <= s[label] < 20 and abs(s[label]-r[key+"_keep"]) < 1.e-10 and
             r[key+"_n"] == shape["dist_"+key][0] and
             0 < s[retained] == r[key+"_n"]-r[key+"_d20"] <= r[key+"_n"], key)
    need(abs(s["chamfer_mm"]-.5*(s["accuracy_mm"]+s["completeness_mm"])) < 1.e-10 and
         abs(s["chamfer_mm"]-r["keep"]) < 1.e-10 and
         abs(r["cap20"]-.5*(r["d2s_cap20"]+r["s2d_cap20"])) < 1.e-10 and
         0 <= r["cap20"] <= 20, "CD or cap20")
    for k in ("F1","F5"):
        a,b = r["d2s_"+k],r["s2d_"+k]
        need(0 <= a <= 100 and 0 <= b <= 100 and abs(r[k]-2*a*b/max(a+b,1.e-10)) < 1.e-9, k)
    return dict(CD=s["chamfer_mm"], A=s["accuracy_mm"], C=s["completeness_mm"],
                F1=r["F1"], F5=r["F5"], cap=r["cap20"])


def score(j, o, u, report, row):
    n = row["scan"]
    root = safe(j, j/f"out/R175/unified/official/scan{n}")
    need(not report["source"]["errors"] and row["status"]["train"] == row["status"]["mesh"] ==
         "complete", "official source/train/mesh unverified")
    receipts, interrupted = [], []
    if root.is_dir():
        for child in sorted(root.iterdir()):
            safe(root, child)
            need(child.is_dir() and DIGEST.fullmatch(child.name), "unexpected score directory")
            done = safe(child, child/"complete.json")
            if done.is_file():
                receipts.append(done)
            else:
                interrupted.append(str(child))
    need(len(receipts) == 1, f"expected one sealed official score, found {len(receipts)}. "
                             f"Directories without receipt {len(interrupted)}")
    path = receipts[0]
    h = o.checksum(path)
    record = read(path, h)
    req = record["request"]
    field = row["training"]["field"]
    mesh = row["geometry"]["post"]
    expected = dict(commit=o.COMMIT, source=o.data_signature(report["source"]["scripts"]),
                    train=row["commands"]["train"], extract=row["commands"]["mesh"],
                    field=field["sha256"], bad=field["bad"], field_rows=field["vertices"])
    need(path.parent.name == o.data_signature(req) and req["program"] == UNIFIED and
         req["official"] == OREAD and req["mode"] == "official" and req["scan"] == n and
         req["views"] == 3 and req["source"] == expected and req["mesh"] == mesh["path"] and
         req["mesh_sha"] == mesh["sha256"] and (req["release"],req["truth"]) == o.DATA[n] and
         req["seed"] == u.SEED == 23 and req["workers"] == u.WORKERS and
         req["evaluator"] == u.EVALUATOR, "official to unified identity mismatch")
    result = u.verify_folder(path.parent, record, req)
    wd = Path(record["attempt"])
    source = read(wd/"source.json")
    need(source["mesh"] == mesh and source["provenance"]["observation"]["training"]["field"] == field,
         "score snapshot mismatch")
    values = verify_metrics(o, u, n, req, wd, result)
    need(o.checksum(path) == h and o.checksum(safe(wd, wd/"complete.json")) == h, "receipt changed")
    attempts = sorted(str(p) for p in path.parent.glob("attempt-*") if p != wd)
    evidence = dict(receipt=str(path), sha256=h, mesh_sha=req["mesh_sha"], world_sha=result["world_sha"],
                    field_sha=field["sha256"], versions=req["versions"], incomplete=interrupted,
                    other_attempts=attempts, metrics_sha=record["files"]["output/metrics.json"])
    return values, evidence


def classify(lower, upper):
    need(math.isfinite(lower) and math.isfinite(upper) and lower <= upper, "interval")
    ni = upper < MARGIN
    eq = ni and lower > -MARGIN
    return dict(noninferior=ni, equivalent=eq,
                conclusion="equivalent" if eq else "noninferior_only" if ni else "inconclusive")


def paired(scans, delta, *, decide=False):
    """Paired scene means, percentile intervals and exact two-sided sign flips."""
    import numpy as np
    m = len(scans)
    d = np.asarray(delta, dtype=np.float64)
    need(m == len(set(scans)) and d.shape == (m,) and 0 < m <= 15 and np.isfinite(d).all(), "sample")
    need(not decide or m == 15, "no decisions on subsets")
    mu = float(d.mean())
    worst = int(d.argmax())
    summary = dict(n=m, scans=scans, mean=mu, median=float(np.median(d)), wins=int((d < 0).sum()),
                   ties=int((d == 0).sum()), losses=int((d > 0).sum()),
                   helped=[n for n,x in zip(scans,d) if x < 0],
                   regressions=[dict(scan=n, delta=float(x)) for n,x in sorted(
                       zip(scans,d),key=lambda pair:-pair[1]) if x > 0],
                   largest_signed=dict(scan=scans[worst], delta=float(d[worst])),
                   max_regression_mm=max(float(d[worst]), 0.), loo=None, ci90=None, ci95=None,
                   decision=None, exact_p=None)
    if m == 1:
        return summary
    omitted = [dict(omit=n, mean=float(np.delete(d,i).mean())) for i,n in enumerate(scans)]
    summary["loo"] = dict(min=min(omitted,key=lambda x:x["mean"]),
                          max=max(omitted,key=lambda x:x["mean"]), each=omitted)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, m, size=(NBOOT,m))
    means = d[idx].mean(axis=1)
    bounds = list(map(float,np.quantile(means,[.025,.05,.95,.975])))
    summary.update(ci90=bounds[1:3], ci95=[bounds[0],bounds[3]],
                   bootstrap_indices_sha256=digest(idx.astype("<i8",copy=False).tobytes()))
    signs = 1. - 2.*((np.arange(1 << m)[:,None] >> np.arange(m)) & 1)
    null = np.abs((signs*d).sum(axis=1))
    tol = 16*np.finfo(float).eps*sum(abs(d))
    summary["exact_p"] = float((null >= abs(d.sum())-tol).mean())
    if decide:
        summary["decision"] = classify(*summary["ci90"])
    return summary


def group(rows, left, right, decide=False):
    if not rows:
        return None
    a = {k:fmean(r[left][k] for r in rows) for k in METRICS}
    b = {k:fmean(r[right][k] for r in rows) for k in METRICS}
    values = [r[left]["CD"] - r[right]["CD"] for r in rows]
    return dict(left=left, right=right, left_mean=a, right_mean=b,
                difference={k:fmean(r[left][k]-r[right][k] for r in rows) for k in METRICS},
                paired=paired([r["n"] for r in rows],values,decide=decide))


def reproduction(rows, key, published):
    if not rows:
        return None
    observed = fmean(r[key]["CD"] for r in rows)
    gaps = [r[key]["CD"]-r["paper"] for r in rows]
    top = sorted(zip(rows,gaps), key=lambda x:-abs(x[1]))[:3]
    return dict(n=len(rows), scans=[r["n"] for r in rows], author_mean=observed,
                published=published, printed_rows_mean=fmean(r["paper"] for r in rows),
                gap_to_published=None if published is None else observed-published,
                percent_vs_published=None if published is None else 100*(observed/published-1.),
                gap_to_rows=fmean(gaps), median_gap=median(gaps), mae=fmean(map(abs,gaps)),
                lower=sum(x < -.005 for x in gaps), inside=sum(abs(x) <= .005 for x in gaps),
                higher=sum(x > .005 for x in gaps), A=fmean(r[key]["A"] for r in rows),
                C=fmean(r[key]["C"] for r in rows),
                largest_absolute=[dict(scan=r["n"],gap=x,bad=r[key]["bad"]) for r,x in top])


def describe(rows, ref, report):
    import numpy as np
    checks = report["summary"]["checks"]
    author = report["summary"]["complete"] and all(r["author"] is not None for r in rows)
    ix = report["log_index"]
    command_order = [r["n"] for r in rows]
    training = (all(checks[k] for k in ("source","train_exit","train_end","starts","ends"))
                and not ix["errors"].get("train") and
                all(ix["order"][k] == command_order for k in ("train","mesh")) and
                not any(x.startswith("CUDA_VISIBLE_DEVICES=") for x in ix["unknown_commands"]))
    versions = {json.dumps(r["evidence"]["versions"],sort_keys=True) for r in rows if r["evidence"]}
    unified = training and all(r["DP"] is not None for r in rows) and len(versions) == 1
    failed = [dict(scan=r["n"], status=r["status"], issues=r["issues"], score_error=r["score_error"])
              for r in rows if r["issues"] or r["score_error"] or not r["author"] or not r["DP"]]
    finite = [r for r in rows if r["bad"] == 0]
    bad = [r for r in rows if r["bad"]]
    visible = [r["n"] for r in rows if r["visible_nonfinite"]]
    unknown = [r["n"] for r in rows if r["bad"] is None]
    rec = dict(author_ready=author, unified_ready=unified, complete=author and unified, failures=failed,
               checks=checks, train_batch_verified=training, batch_rc=report["batch_rc"],
               versions=[json.loads(s) for s in sorted(versions)], visible_nonfinite=visible,
               field_nonfinite=[r["n"] for r in bad], unknown_field=unknown,
               field_nonfinite_rows=sum(r["bad"] for r in bad), field_rows=sum(r["count"] or 0 for r in rows),
               author_valid=sum(bool(r["author"]) for r in rows), unified_valid=sum(bool(r["DP"]) for r in rows),
               design=dict(seed=SEED, resamples=NBOOT, margin_mm=MARGIN, sort="ascending scan number",
                           numpy=np.__version__, python=sys.version.split()[0],
                           difference="R170 PileCenter minus R175 direct official DP-GS, unified CD (mm)",
                           intervals="paired scene bootstrap, percentile of equal-weight means, linear quantiles",
                           p="exact two-sided sign flips, descriptive, unadjusted",
                           readiness="Separate full author batch and complete unified native mesh outcomes."),
               author170=reproduction(rows,"author170",ref["published"]),
               historical=group(rows,"PileCenter","DP170"), author=None, primary=None)
    if author:
        rec.update(author=reproduction(rows,"author",ref["published"]),
                   author_finite=reproduction(finite,"author",None), author_bad=reproduction(bad,"author",None),
                   author_change=fmean(r["author"]["CD"]-r["author170"]["CD"] for r in rows))
    if unified:
        rec.update(primary=group(rows,"PileCenter","DP",True), k5=group(rows,"K5Center","DP"),
                   historical_change=group(rows,"DP","DP170"),
                   finite_only=group(finite,"PileCenter","DP"), nonfinite_only=group(bad,"PileCenter","DP"),
                   nondevelopment=group([r for r in rows if r["n"] not in DEV],"PileCenter","DP"))
    return rec


def collect(j, o, u, report, scans, ref):
    rows = []
    for old, original in zip(ref["rows"],scans):
        n = old["n"]
        field = original["training"]["field"] if original["status"]["train"] == "complete" else {}
        r = dict(old, status=original["status"], issues=original["issues"],
                 bad=field.get("bad"), count=field.get("vertices"), author=None, DP=None,
                 visible_nonfinite=original["progress"].get("first_display_nonfinite",{}),
                 gap=None, delta=None, evidence=None, score_error=None)
        if original["complete"]:
            z = original["evaluation"]["metrics"]
            r["author"] = dict(CD=z["overall"], A=z["mean_d2s"], C=z["mean_s2d"],
                               bad=field["bad"], count=field["vertices"])
            r["gap"] = z["overall"]-old["paper"]
        try:
            r["DP"],r["evidence"] = score(j,o,u,report,original)
            r["delta"] = old["PileCenter"]["CD"] - r["DP"]["CD"]
        except Exception as exc:
            r["score_error"] = f"{type(exc).__name__} {exc}"
        rows.append(r)
    return rows


def num(x, digits=6, *, signed=False):
    if x is None:
        return "-"
    return format(x, ("+" if signed else "")+f".{digits}f")


def ids(values):
    return ",".join(map(str,values)) or "-"


def interval(values):
    return "-" if values is None else "["+", ".join(num(v,signed=True) for v in values)+"]"


def brief(rec, rows, detail=False):
    lines = [f"R175 {'COMPLETE' if rec['complete'] else 'PREVIEW'}  author={rec['author_valid']}/15 "
             f"unified={rec['unified_valid']}/15  field_bad={ids(rec['field_nonfinite'])} "
             f"visible_bad={ids(rec['visible_nonfinite'])}"]
    if rec["author_ready"]:
        a = rec["author"]
        lines.append(f"AUTHOR CD={a['author_mean']:.6f} paper={a['published']:.2f} "
                     f"gap={a['gap_to_published']:+.6f} mm  historical={rec['author170']['author_mean']:.6f}")
    else:
        lines.append("AUTHOR pending  "+ids([k for k,v in rec["checks"].items() if not v]))
    if rec["unified_ready"]:
        p = rec["primary"]
        s = p["paired"]
        lines.extend([f"UNIFIED PileCenter={p['left_mean']['CD']:.6f} DP={p['right_mean']['CD']:.6f} "
                      f"delta={s['mean']:+.6f} median={s['median']:+.6f} W/T/L={s['wins']}/{s['ties']}/{s['losses']}",
                      f"90% {interval(s['ci90'])}  95% {interval(s['ci95'])}  {s['decision']['conclusion']}",
                      f"LOO [{s['loo']['min']['mean']:+.6f},{s['loo']['max']['mean']:+.6f}] "
                      f"worst={s['largest_signed']['scan']} {s['largest_signed']['delta']:+.6f} mm  "
                      f"regressed={ids([v['scan'] for v in s['regressions']])}"])
    else:
        lines.append(f"UNIFIED pending  train_batch={rec['train_batch_verified']} software_sets={len(rec['versions'])}")
    if detail:
        lines.append("  n   bad    paper  author     gap    Pile    DP-U   delta")
        for r in rows:
            a = r["author"]
            u = r["DP"]
            lines.append(f"{r['n']:3} {str(r['bad']):>6} {r['paper']:7.2f} "
                         f"{num(a and a['CD'],4):>7} {num(r['gap'],4,signed=True):>7} "
                         f"{r['PileCenter']['CD']:7.4f} {num(u and u['CD'],4):>7} {num(r['delta'],4,signed=True):>7}")
    for r in rec["failures"]:
        lines.append(f"PENDING {r['scan']}  {r['score_error'] or r['issues'] or r['status']}"[:150])
    lines.append("Run-specific result only. No claim against published method performance.")
    return lines


def report_md(rec, rows):
    a = rec["author"]
    hist = rec["author170"]
    lines = ["# 第175轮同景比较", "",
             "作者协议用于核对论文复现。统一协议比较同有效视场的 PileCenter 与本次原版 DP-GS 的原生网格。"
             "两条分数线独立汇总。距离单位为 mm，F1 为百分数。", "",
             f"作者成绩可核验 {rec['author_valid']}/15 景，统一成绩可核验 {rec['unified_valid']}/15 景。"
             f"已核验终场共有 {rec['field_nonfinite_rows']}/{rec['field_rows']} 行含非有限参数。"
             f"终场异常景为 {ids(rec['field_nonfinite'])}，日志出现非有限显示的景为 {ids(rec['visible_nonfinite'])}，"
             f"终场未核验景为 {ids(rec['unknown_field'])}。横线表示无对应记录。", "",
             "## 作者协议下的复现差距", "",
             f"论文表列均值为 {hist['published']:.2f}，印刷逐景值等权平均为 {hist['printed_rows_mean']:.6f}。"
             f"第170轮作者评估为 {hist['author_mean']:.6f}。"]
    if a:
        lines += [f"本次作者评估为 {a['author_mean']:.6f}，相对论文均值为 {a['gap_to_published']:+.6f} "
                  f"({a['percent_vs_published']:+.2f}%)，相对第170轮为 {rec['author_change']:+.6f}。"
                  f"按印刷逐景配对，平均差为 {a['gap_to_rows']:+.6f}，中位差为 {a['median_gap']:+.6f}，"
                  f"平均绝对差为 {a['mae']:.6f}。±0.005 舍入范围以下、范围内、以上分别有 "
                  f"{a['lower']}、{a['inside']}、{a['higher']} 景。",
                  "绝对偏差最大的三景为 "+"、".join(f"{x['scan']} ({x['gap']:+.6f})" for x in a["largest_absolute"])+"。"]
        for k, label in (("author_finite","终场有限"), ("author_bad","终场异常")):
            part = rec[k]
            if part:
                lines.append(f"{label}的 {part['n']} 景作者评估为 {part['author_mean']:.6f}，"
                             f"相对这些景的印刷值均差为 {part['gap_to_rows']:+.6f}。分组仅作描述。")
    else:
        lines += ["作者整批复现证据尚不完整，不给出本次十五景作者均值或论文差距。"]
    lines += ["", "|景号|论文|170 作者|本次作者|本次减论文|异常行/总行|训练/提面/作者评分|",
              "|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        status = "/".join(r["status"][k] for k in ("train","mesh","eval"))
        count = "-" if r["count"] is None else f"{r['bad']}/{r['count']}"
        lines.append(f"|{r['n']}|{r['paper']:.2f}|{r['author170']['CD']:.6f}|{num(r['author'] and r['author']['CD'])}|"
                     f"{num(r['gap'],signed=True)}|{count}|{status}|")
    lines += ["", "## 统一协议下的网格比较", "",
              "Δ 为第170轮 PileCenter 减本次直跑 DP-GS 的统一 CD，负值有利于 PileCenter。"
              "双方读取三台相机。相同有效视场并未消除预训练先验、源掩码与提面过程的差异。"
              "本次无原幅 Pile、D0、D1 或补跑择优数据。", "",
              "|景号|PileCenter|K5Center|170 DP|本次 DP|Δ|本次 DP 减 170 DP|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        v = r["DP"] and r["DP"]["CD"]
        change = None if v is None else v-r["DP170"]["CD"]
        lines.append(f"|{r['n']}|{r['PileCenter']['CD']:.6f}|{r['K5Center']['CD']:.6f}|{r['DP170']['CD']:.6f}|"
                     f"{num(v)}|{num(r['delta'],signed=True)}|{num(change,signed=True)}|")
    if rec["unified_ready"]:
        base = rec["primary"]
        p = base["paired"]
        lines += ["", "|统一结果|CD|准确度距离|完整度距离|F1@1|F1@5|20 截顶|", "|---|---:|---:|---:|---:|---:|---:|"]
        for title, data in (("PileCenter",base["left_mean"]), ("本次 DP",base["right_mean"]),
                            ("差值",base["difference"]),("K5Center",rec["k5"]["left_mean"]),
                            ("170 DP",rec["historical"]["right_mean"])):
            lines.append("|"+title+"|"+"|".join(num(data[k]) for k in METRICS)+"|")
        lines += ["", "|统一配对|景数|胜/平/负|均差|中位差|90% 区间|95% 区间|双侧 p|",
                  "|---|---:|---:|---:|---:|---|---|---:|"]
        for key,label in (("primary","PileCenter 减本次 DP"),("k5","K5Center 减本次 DP"),
                          ("historical","PileCenter 减 170 DP"),("historical_change","本次 DP 减 170 DP"),
                          ("finite_only","PileCenter 减本次 DP，终场有限"),
                          ("nonfinite_only","PileCenter 减本次 DP，终场异常"),
                          ("nondevelopment","PileCenter 减本次 DP，开发四景以外")):
            if rec[key]:
                s = rec[key]["paired"]
                lines.append(f"|{label}|{s['n']}|{s['wins']}/{s['ties']}/{s['losses']}|{s['mean']:+.6f}|"
                             f"{s['median']:+.6f}|{interval(s['ci90'])}|{interval(s['ci95'])}|{num(s['exact_p'])}|")
        lo,hi = p["loo"]["min"], p["loo"]["max"]
        counter = "、".join(f"{v['scan']} ({v['delta']:+.6f})" for v in p["regressions"]) or "无"
        lines += ["", f"主比较去一景均差范围为 {lo['mean']:+.6f}（去 {lo['omit']}）至 {hi['mean']:+.6f}（去 {hi['omit']}）。"
                  f"最大单景退步为 {p['max_regression_mm']:.6f}。按退步从大到小列出的反例为 {counter}。"]
    else:
        lines += ["", "本次训练、原生提面、统一评分或跨景软件版本核验尚未齐全，暂缓十五景配对判定。"]
    lines += ["", "## 预设判定与解释边界", "",
              "先按景等权汇总，景号升序排列。NumPy default_rng 种子 173180，对配对差有放回重抽 100000 次。"
              "区间取均差的中心百分位，采用线性插值。双侧符号翻转穷举每一景的符号组合，无多重性校正。"
              "仅完整主比较用于判定。开发四景为 24、37、40、106。子集是描述性敏感性分析。",
              "", "1. 90% 区间完全位于 (−0.020, +0.020) 内，可写本次运行达到预设实用等效。"
              "\n2. 仅上界低于 +0.020，可写本次运行达到非劣。该上界也是单侧 95% 上界。"
              "\n3. 其余情况未证实非劣，不能据此断言方法劣于对照。"]
    if rec["unified_ready"]:
        verdict = {"equivalent":"达到实用等效和非劣", "noninferior_only":"达到非劣，未证实实用等效",
                   "inconclusive":"未证实非劣或实用等效"}
        lines += ["", "**按未舍入数值，本次运行"+verdict[p["decision"]["conclusion"]]+"。**"]
    lines += ["", "已见十五景只支持本次运行范围内的描述。终场异常时保留已成功提取的有限网格，"
              "不能从异常批跑推断论文方法优劣。原场存在异常也会限制渲染和外观比较。"
              "两轮环境、随机轨迹与数值差异混杂，差距变化没有单独识别其原因。"]
    if rec["failures"] or not rec["complete"]:
        lines += ["", "## 失败和缺失", "",
                  "批次未满足项为 "+ids([k for k,v in rec["checks"].items() if not v])+"。"
             f"训练批次核验状态为 {rec['train_batch_verified']}，训练和评分批次退出码分别为 "
             f"{rec['batch_rc']['train']}、{rec['batch_rc']['eval']}。"
             f"跨景统一软件版本组合数为 {len(rec['versions'])}。未核验值不补零，不用历史成绩替代。"]
        for v in rec["failures"]:
            lines.append(f"- {v['scan']} 的记录为 "+json.dumps(v,ensure_ascii=False))
    return "\n".join(lines)+"\n"


def results(j, o, u, root, reference, stamp, dest, detail=False):
    ref = read(safe(j,reference), REF)
    report, scans, h = audit(j,o,root,ref,stamp)
    rows = collect(j,o,u,report,scans,ref)
    rec = describe(rows,ref,report)
    need(o.checksum(root/"manifest.json") == h, "audit changed during comparison")
    rec["identity"] = dict(program=o.checksum(THIS), audit=str(root), manifest=h,
                           auditor=OREAD, scorer=UNIFIED, reference=REF, tables=ref["sources"])
    save(dest/"report.json",dict(summary=rec,rows=rows))
    flat = []
    for row in rows:
        out = {k:row[k] for k in ("n","paper","bad","count","gap","delta","score_error")}
        out.update(row["status"])
        out.update(visible_nonfinite=bool(row["visible_nonfinite"]))
        for label in ("author170","author","PileCenter","K5Center","DP170","DP"):
            for name in (("CD","A","C") if label.startswith("author") else METRICS):
                out[label+"_"+name] = row[label][name] if row[label] is not None else None
        flat.append(out)
    with (dest/"scenes.csv").open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    text = brief(rec,rows,detail)
    for name, body in (("brief.txt","\n".join(text)+"\n"),("report.md",report_md(rec,rows))):
        with (dest/name).open("x",encoding="utf8") as f:
            f.write(body)
    save(dest/"manifest.json",{p.name:o.checksum(p) for p in dest.iterdir() if p.is_file()})
    print("\n".join(text),flush=True)
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--manifest-sha256",type=str.lower)
    p.add_argument("--ref",type=Path,default=os.environ.get("REF175"))
    p.add_argument("--detail",action="store_true")
    p.add_argument("--strict",action="store_true")
    a = p.parse_args()
    j,v = Path(os.environ["J"]),Path(os.environ["V"])
    need(v.name == "VRLab" and j.parent == v and j.resolve(strict=True) == j and j.is_dir(), "job")
    safe(j,THIS)
    need(a.ref is not None, "supply --ref or export REF175")
    os.environ.update(CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    if hasattr(os,"sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-1:])
    o = module(j,"OREAD","r175_official_read.py",OREAD)
    u = module(j,"UNIFIED175","r175_unified.py",UNIFIED)
    dest = safe(j,j/f"out/R175/compare/{time.time_ns()}")
    dest.mkdir(parents=True)
    print("COMPARE175",dest,flush=True)
    try:
        rec = results(j,o,u,a.audit,a.ref,a.manifest_sha256,dest,a.detail)
    except Exception:
        save(dest/"error.json",dict(error=traceback.format_exc()))
        raise
    if not rec["checks"]["source"] or (a.strict and not rec["complete"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
