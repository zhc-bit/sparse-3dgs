"""R178/179 CPU paired analysis. Inputs are already verified, externally pinned receipts.

python -Bu r178_pairs.py --index "$J/out/index.json" --sha256 <index-sha256>

No mesh sampling, rendering or training. Inputs must be under J/out. Produces
report.json, pairs.csv and complete.json in a new J/out/R178/pairs/<stamp>.
Use null for unavailable receipts. Invalid or mixed identities are hard errors.
"""
import argparse
import csv
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
import numpy as np

THIS = Path(__file__).absolute()
SCANS = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
DEV = (24, 37, 40, 106)
REST = tuple(n for n in SCANS if n not in DEV)
VIEWS = [1, 2, 9, 10, 11, 12, 14, 15, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 41, 42, 43, 45, 46, 47]
SOURCES = [22, 25, 28, 4, 38, 0, 8, 44, 18, 40]
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
EVALUATOR = "927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
BENCH = "04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957"
DRIVER177 = "470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"
READOUT = "49d21f52ce31123b03b2776fda639cc021a5beebfde5d3ed377a2d1f755f0074"
METRICS = "62773c622f3b23cc3207db0eeca4d8d1c3b1efb9ae5ae84a1daf59077dac3cf7"
HELD = "e81d00fce0c34eb2c3da35582e931b9c39bb16c5a67b5b0326ddaacd4c08c7b3"
MANIFEST = "b9971bd4b0247f89cbbea84a9c4a5a49fdeb20f7f3788a6e54165c55974dee7c"
LPIPS = "dfcf3c6581f013779a1511b81ee2f11400ef45097a7c4778092c53b4c7e219d9"
SEED, BOOT = 173180, 100000
GEOMETRY = ("CD", "Acc", "Comp", "F1", "F5", "cap20")
DEPTH = ("hit1", "hit5", "miss_rate", "L5", "L20", "L200")
COLOR = ("psnr", "ssim", "lpips")
FIELDS = GEOMETRY + tuple(f"{rep}.{reg}.{k}" for rep in ("gaussian", "mesh")
                          for reg in ("whole", "fg")
                          for k in DEPTH + (COLOR if rep == "gaussian" else ()))
GUARDS = {"F1": ".2", "F5": ".2", "gaussian.whole.psnr": ".05", "gaussian.fg.psnr": ".05"}


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(x):
    return digest(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def pin(x):
    need(isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x), ("SHA256", x))
    return x


def number(x, lower=0., upper=math.inf):
    need(type(x) in (int, float) and math.isfinite(x) and lower <= x <= upper, ("metric", x))
    return x


def safe(root, p):
    need(root in p.parents and p.is_absolute() and p.resolve() == p and not p.is_symlink(), p)
    return p


def unique(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs), "duplicate JSON key")
    return result


def read(path, h):
    data = path.read_bytes()
    need(digest(data) == pin(h), ("changed file", path))
    return json.loads(data, object_pairs_hook=unique,
                      parse_constant=lambda x: need(False, ("nonfinite JSON", x)))


def fetch(j, ref):
    need(isinstance(ref, dict) and set(ref) == {"file", "sha256"}, "receipt specification")
    p = safe(j/"out", j/ref["file"])
    return p, read(p, ref["sha256"])


def cold(j, spec):
    """Rebuild r176_bench.geometry using only the 45 cold Pile observations."""
    if spec is None:
        return None
    need(set(spec) == {"benchmark", "summary", "scores"} and spec["benchmark"] == BENCH,
         "R176 benchmark pin")
    _, bench = fetch(j, spec["summary"])
    _, rows = fetch(j, spec["scores"])
    need(bench["method"] == "Pile" and bench["mode"] == "cold" and bench["complete"] is True
         and bench["done"] == bench["expected"] == len(bench["records"]) == len(rows) == 45
         and not bench["missing"], "45 cold Pile rows required")
    g = bench["geometry"]
    need(g["sha"] == spec["scores"]["sha256"], "wrong R176 CD table")
    records = {r["job"]:pin(r["mesh_sha"]) for r in bench["records"]}
    values = {}
    for r in rows:
        need(set(r) == {"scan","repeat","mesh_sha","cd_mm"}, "R176 score columns")
        n, i = r["scan"], r["repeat"]
        need(type(n) is int and n in SCANS and type(i) is int and 1 <= i <= 3
             and (n,i) not in values and records.get(f"scan{n}-r{i}") == pin(r["mesh_sha"]),
             ("R176 job", n, i))
        values[n,i] = number(r["cd_mm"], 0., 20.)
        need(values[n,i] < 20., "R176 untruncated CD")
    by_scan = {str(n):[values[n,i] for i in (1,2,3)] for n in SCANS}
    ranges = {n:max(x)-min(x) for n,x in by_scan.items()}
    ordered = sorted(ranges.values())
    r = ordered[13] + (14*.95 - 13)*(ordered[14] - ordered[13])
    need(g["cd_mm"] == by_scan and g["ranges_mm"] == ranges and g["r_mm"] == r
         and g["delta_mm"] == max(.005,r) and abs(g["first_pass_mean_mm"] -
         math.fsum(v[0] for v in by_scan.values())/15) < 1.e-12, "R176 delta mismatch")
    # Retain the recorded float and compare boundaries in exact decimal units.
    spans = sorted(Decimal(str(max(v))) - Decimal(str(min(v))) for v in by_scan.values())
    threshold = max(Decimal(".005"), (7*spans[13]+3*spans[14])/10)
    need(abs(float(threshold)-g["delta_mm"]) < 1.e-12, "R176 quantile")
    return dict(delta_mm=g["delta_mm"], decimal_mm=str(threshold), r_mm=r, ranges_mm=ranges,
                issues=bench["issues"], interrupted=bench["interrupted"], input=spec)


def model(j, row, drivers):
    n, N, variant = row["scan"], row["N"], row["variant"]
    need(type(n) is int and n in SCANS and type(N) is int and N in (3,5,10)
         and (variant == "primary" or variant == "aux" and N > 3), "arm key")
    count = 3 if variant == "aux" else N
    path, q = fetch(j, row["model"])
    d = path.parent
    parts = d.relative_to(j/"out").parts
    need(path.name == "complete.json" and len(parts) == 4 and parts[0] in drivers
         and parts[1:3] == (f"scan{n}-n{N}",variant) and re.fullmatch(r"attempt-\d+",d.name),
         "model directory")
    config = dict(scan=n, N=N, variant=variant, sources=count, strategy="information",
                  steps=60*count, branch="aux" if variant == "aux" else "sparse", third=False,
                  optics="Pile", seed=601, size=[504,672], windows=[7,5], fraction=.70, fit=[48,24])
    need(all(q["config"][k] == v for k,v in config.items()) and
         q["release"]["driver"] == drivers[parts[0]] and q["points"] == count*504*672,
         "mixing scan, source count, variant or release")
    proof, files = q["proof"], q["files"]
    mesh = proof["mesh"]
    field = pin(proof["field_sha"])
    need(mesh["field"] == field == files["Pile/field.json"] and
         proof["fit"]["cameras"] == [p["camera"] for p in mesh["sources"]] == SOURCES[:count]
         and proof["fit"]["steps"] == 24 and (count > 3 or mesh["three"] == mesh["all"]),
         "field or mesh identity")
    for which in ("three", "all"):
        suffix = "surface_all.ply" if which == "all" and count > 3 else "surface.ply"
        need(mesh[which]["path"] == str(d/"Pile"/suffix)
             and pin(mesh[which]["sha"]) == files["Pile/"+suffix], ("mesh", which))
    stamp = dict(attempt=str(d.relative_to(j)), complete=row["model"]["sha256"], config=q["config"],
                 field=field, meshes={k:mesh[k]["sha"] for k in ("three","all")},
                 engine=pin(q["engine"]), release=q["release"], source=SOURCES[:count], observer=SOURCES[:N],
                 points=q["points"])
    return q, stamp


def unified(j, ref, q, stamp, which):
    """Read r175_unified multi complete.json. The original multi command must have been verified."""
    if ref is None:
        return None, None
    path, rec = fetch(j, ref)
    req, res = rec["request"], rec["result"]
    n, count = stamp["config"]["scan"], len(stamp["source"])
    mesh = q["proof"]["mesh"][which]
    src = req["source"]
    need(path == j/f"out/R175/unified/multi/scan{n}"/signature(req)/"complete.json"
         and req["mode"] == "multi" and req["scan"] == n and req["views"] == count
         and req["program"] == UNIFIED and req["evaluator"] == EVALUATOR and req["seed"] == 23
         and req["workers"] == 2 and req["scale_mat"] is None, "wrong unified scoring protocol")
    need(src["declared_views"] == count and src["mesh_sources"] == (3 if which == "three" else count)
         and src["verification"] == q["files"]["Pile/verification.json"]
         and src["camera_ids"] == stamp["source"] and src["field"] == stamp["field"]
         and req["mesh"] == res["world"] == mesh["path"] and
         src["explicit_sha256"] == req["mesh_sha"] == res["world_sha"] == mesh["sha"],
         "unverified or crossed model/mesh")
    score, risk = res["score"], res["row"]
    x = score["inputs"]
    names = (f"ObsMask/ObsMask{n}_10.mat", f"ObsMask/Plane{n}.mat", f"Points/stl/stl{n:03d}_total.ply")
    truth = {k:pin(x["truth"][Path(k).name]) for k in names}
    need(signature(truth) == req["truth"] and len(x["truth"]) == 3 and x["mesh"] == mesh["sha"]
         and x["evaluator"] == EVALUATOR and x["scan"] == n and x["seed"] == 23
         and (x["density_mm"],x["patch_mm"],x["truncation_mm"],x["metres_to_mm"]) == (.2,60.,20.,1000.),
         "GT, units or sampling")
    vals = dict(CD=number(score["chamfer_mm"],0,20), Acc=number(score["accuracy_mm"],0,20),
                Comp=number(score["completeness_mm"],0,20), cap20=number(risk["cap20"],0,20))
    need(max(vals[k] for k in ("CD","Acc","Comp")) < 20.
         and abs((vals["Acc"]+vals["Comp"])/2-vals["CD"]) < 1.e-10
         and abs(risk["keep"]-vals["CD"]) < 1.e-10 and abs(risk["d2s_keep"]-vals["Acc"]) < 1.e-10
         and abs(risk["s2d_keep"]-vals["Comp"]) < 1.e-10, "CD or directions")
    for name in ("F1","F5"):
        a, b = (number(risk[k+"_"+name],0,100) for k in ("d2s","s2d"))
        vals[name] = number(risk[name],0,100)
        need(abs(vals[name]-2*a*b/max(a+b,1.e-10)) < 1.e-9, name)
    need(vals["F5"] >= vals["F1"]-1.e-10, "F1 thresholds")
    return vals, (pin(req["release"]), req["truth"], signature(req["versions"]))


def readout(j, ref, stamp, baseline):
    """Bind r178_readout's camera-macro summaries to a previously verified readout."""
    if ref is None:
        return {}, None
    path, done = fetch(j, ref)
    d = path.parent
    n = stamp["config"]["scan"]
    need(j/"out/readout178" in d.parents and path.name == "complete.json", "readout directory")
    manifest = read(safe(d,d/"manifest.json"), done["files"]["manifest.json"])
    summary = read(safe(d,d/"summary.json"), done["files"]["summary.json"])
    ident, protocol = manifest["identity"], manifest["protocol"]
    code, data = ident["code"], ident["data"]
    need(done["job"] == signature(manifest) == summary["job"] and done["views"] == 25
         and done["summary"] == done["files"]["summary.json"] and summary["scan"] == n
         and summary["cameras"] == {str(v):pin(done["files"][f"cam-{v:02d}.json"]) for v in VIEWS},
         "incomplete readout or summary drift")
    need(code["driver"] == READOUT and code["metrics"] == protocol["metrics_sha256"] == METRICS
         and code["held"] == protocol["held_sha256"] == HELD and protocol["views"] == VIEWS
         and protocol["size_wh"] == [1600,1200] and protocol["schema"] == "r178.metrics.1"
         and protocol["manifest"] == data["manifest"] == MANIFEST
         and manifest["mesh_all_alias"] == (len(stamp["source"]) == 3), "metric or geometry protocol")
    for key, expected in (("candidate",stamp), ("reference",baseline)):
        actual = manifest[key]
        need((actual is None) == (expected is None) and ident[key] ==
             (expected["complete"] if expected else None) and
             (expected is None or all(actual[k] == v for k,v in expected.items())), key+" field mismatch")
    available = manifest["lpips"]["available"]
    need(type(available) is bool and (not available or
         ident["lpips_pin"] == manifest["lpips"]["manifest"] == LPIPS), "LPIPS identity")
    result = {}
    for rep in ("gaussian","mesh_three","mesh_all"):
        family = "gaussian" if rep == "gaussian" else "mesh"
        pack = summary["summary"][rep]
        need(pack["camera_count"] == 25, "incomplete camera set")
        out = {}
        for part in ("whole","fg"):
            item = pack["camera"][part]
            need(item["kind"] == family and item["count"] == 25 and
                 (item["paired"] is not None) == (baseline is not None), "camera or reference set")
            for k in DEPTH + (COLOR if family == "gaussian" else ()):
                v = item[k]
                if k == "lpips" and not available:
                    need(v is None and item["contributing"][k] == 0, "unavailable LPIPS")
                    continue
                need(item["contributing"][k] == 25, ("incomplete metric", part, k))
                if k == "psnr" and v == "+inf":
                    continue
                top = dict(hit1=1, hit5=1,miss_rate=1,L5=5,L20=20,L200=200,ssim=1.001)
                out[f"{family}.{part}.{k}"] = number(v,-1.001 if k=="ssim" else 0.,top.get(k,math.inf))
        result[rep] = out
    if len(stamp["source"]) == 3:
        need(result["mesh_three"] == result["mesh_all"], "different alias metrics")
    return result, (signature(data), signature(protocol), signature(code))


def collect(j, index):
    need(set(index) == {"schema", "verified", "drivers", "r176", "runs"} and
         index["schema"] == "r178.pairs.1" and index["verified"] is True, "verified inputs only")
    drivers = index["drivers"]
    need(set(drivers) <= {"R177", "R178", "R179"} and drivers.get("R177",DRIVER177) == DRIVER177,
         "unknown training driver")
    for value in drivers.values():
        pin(value)
    jobs, rows, blocked, releases, seen = {}, {}, [], set(), set()
    for row in index["runs"]:
        need(set(row) == {"scan","N","variant","model","readout","three","all"}, "run keys")
        q, stamp = model(j, row, drivers)
        key = row["scan"],row["N"],row["variant"]
        need(key not in jobs and stamp["complete"] not in seen, ("duplicate run", key))
        seen.add(stamp["complete"])
        releases.add((stamp["engine"], signature({k:v for k,v in stamp["release"].items()
                                                   if k != "driver"})))
        jobs[key] = row,q,stamp
    need(len(releases) <= 1, "mixed engine or model modules")
    within, across = {}, {}
    def same(n, name, identity):
        if identity is None:
            return
        need(identity == within.setdefault((n,name),identity), ("inconsistent scene", n, name))
        common = identity[1:] if name == "readout" else identity[2:]
        need(common == across.setdefault(name,common), ("mixed library versions", name))
    for (n,N,variant), (row,q,stamp) in sorted(jobs.items()):
        name = ("P" if variant == "primary" else "aux")+str(N)
        baseline = jobs.get((n,3,"primary"))
        if variant == "aux":
            parent = jobs.get((n,N,"primary"))
            if not parent or not baseline:
                blocked.append(dict(scan=n, model=name, reason="missing primary or trio model"))
                continue
            need(q["parents"]["trio"] == baseline[2]["complete"] and
                 q["parents"]["primary"] == parent[2]["complete"] and
                 q["front"] == baseline[1]["front"] and q["motion"] == baseline[1]["motion"],
                 ("aux has different parents",n,N))
        if N > 3 and not baseline and row["readout"]:
            blocked.append(dict(scan=n, model=name, reason="missing readout baseline model"))
            scores = {}
        else:
            scores, family = readout(j,row["readout"],stamp,baseline[2] if N > 3 else None)
            same(n,"readout",family)
        alias = len(stamp["source"]) == 3
        need(not alias or row["all"] is None or row["all"] == row["three"], "extra mesh for three sources")
        for which in ("three","all"):
            arm = name+"."+which
            if which == "all" and alias:
                rows[n,arm] = rows[n,name+".three"]
                continue
            geo, family = unified(j,row[which],q,stamp,which)
            same(n,"geometry",family)
            combined = dict(geo or {})
            if scores:
                combined.update(scores["gaussian"])
                combined.update(scores["mesh_"+which])
            rows[n,arm] = combined
    return rows,blocked


def design():
    contrasts = {}
    for a,b in ((3,5),(5,10),(3,10)):
        for mesh in ("all","three"):
            contrasts[f"178.{a}-{b}.{mesh}"] = (f"P{a}.{mesh}",f"P{b}.{mesh}",mesh == "all")
    for n in (5,10):
        abcd = ("P3.three",f"aux{n}.three",f"P{n}.three",f"P{n}.all")
        for label,x,y in zip(("A-B","B-C","C-D"),abcd,abcd[1:]):
            contrasts[f"179.n{n}.{label}"] = (x,y,False)
    return contrasts


def lower_better(key):
    return key in ("CD","Acc","Comp","cap20") or key.split(".")[-1] in (
        "lpips","miss_rate","L5","L20","L200")


def dec(x):
    return Decimal(str(x))


@lru_cache(maxsize=3)
def resamples(m):
    # Identical sorted-scene draws to r175_compare.paired. Only the sign convention changes.
    idx = np.random.default_rng(SEED).integers(0,m,size=(BOOT,m),dtype=np.int64)
    token = digest(idx.astype("<i8",copy=False).tobytes())
    counts = np.zeros((BOOT,m),dtype=np.int64)
    line = np.arange(BOOT)
    for i in range(m):
        counts[line,idx[:,i]] += 1
    return counts,token


def bounds(values, exact):
    m = len(values)
    counts,token = resamples(m)
    if exact:
        # Integer sums preserve strict zero at a percentile on the CD gate.
        scale = 10 ** max(0, max(-x.as_tuple().exponent for x in values))
        scaled = [int(x*scale) for x in values]
        dtype = object if max(map(abs,scaled))*m >= 2**63 else np.int64
        total = counts @ np.asarray(scaled,dtype=dtype)
        pos = [Fraction(BOOT-1)*p/1000 for p in (25,50,950,975)]
        total.partition(sorted({k for p in pos for k in (int(p),math.ceil(p))}))
        ci = []
        for p in pos:
            frac = p-int(p)
            ans = ((1-frac)*int(total[int(p)]) + frac*int(total[math.ceil(p)]))/(scale*m)
            ci.append(float(ans))
    else:
        means = (counts @ np.asarray(values,dtype=np.float64))/m
        ci = list(map(float,np.quantile(means,[.025,.05,.95,.975])))
    return dict(ci95=[ci[0],ci[3]],ci90=ci[1:3],bootstrap_indices_sha256=token)


def stat(records, scans, key):
    pairs = [(n,*records[n]) for n in scans if n in records]
    m = len(pairs)
    out = dict(n=m, missing=[n for n in scans if n not in records], complete=m==len(scans),
               ci90=None, ci95=None, mean=None, median=None, loo=None)
    if not pairs:
        return out
    ids, left, right, gains = zip(*pairs)
    total = sum(gains)
    values = sorted(gains)
    out.update(scans=list(ids), left_mean=math.fsum(left)/m, right_mean=math.fsum(right)/m,
               mean=float(total/m), median=float((values[(m-1)//2]+values[m//2])/2),
               wins=sum(x>0 for x in gains), ties=sum(x==0 for x in gains),
               losses=sum(x<0 for x in gains), helped=[n for n,x in zip(ids,gains) if x>0])
    if m >= 2:
        loo = [dict(omit=n, mean=float((total-x)/(m-1))) for n,x in zip(ids,gains)]
        out.update(loo=dict(min=min(loo,key=lambda x:x["mean"]),max=max(loo,key=lambda x:x["mean"]),
                            each=loo), **bounds(gains,key=="CD"))
    return out


def decide(metrics, cold_record, main):
    cd = metrics["CD"]["all15"]
    missing = {k:metrics[k]["all15"]["missing"] for k in ("CD",*GUARDS)
               if not metrics[k]["all15"]["complete"]}
    pending = dict(missing=missing, waiting_for_delta=cold_record is None,
                   geometry_stable=None, quality_ok=None, all_pass=None, primary=main)
    if missing or cold_record is None:
        return pending
    def total(k):
        return sum(dec(row["gain_decimal"]) for row in metrics[k]["pairs"])
    checks = dict(at_least_delta=total("CD") >= 15*dec(cold_record["decimal_mm"]),
                  lower95_positive=cd["ci95"][0] > 0., wins_10_of_15=cd["wins"] >= 10,
                  nondev_positive=sum(dec(p["gain_decimal"]) for p in metrics["CD"]["pairs"]
                                      if p["scan"] in REST) > 0)
    guards = {k:total(k) >= -15*dec(margin) for k,margin in GUARDS.items()}
    pending.update(geometry_checks=checks,quality_checks=guards,quality_ok=all(guards.values()))
    if main:
        pending.update(geometry_stable=all(checks.values()),all_pass=all(checks.values()) and
                       all(guards.values()))
    return pending


def contrast(rows, left, right, main, cold_record):
    metrics = {}
    for key in FIELDS:
        sign = 1 if lower_better(key) else -1
        records = {}
        for n in SCANS:
            a, b = (rows.get((n,arm),{}).get(key) for arm in (left,right))
            if a is not None and b is not None:
                records[n] = a,b,sign*(dec(a)-dec(b))
        pairs = [dict(scan=n,left=a,right=b,gain=float(x),gain_decimal=str(x))
                 for n,(a,b,x) in records.items()]
        metrics[key] = dict(improvement="left-right" if sign>0 else "right-left",
                            pairs=pairs,all15=stat(records,SCANS,key),nondev11=stat(records,REST,key))
    declines = [dict(scan=p["scan"],left=p["left"],right=p["right"],worse_mm=-p["gain"])
                for p in metrics["CD"]["pairs"] if dec(p["gain_decimal"]) < Decimal("-.020")]
    guard_alerts = {k:[p["scan"] for p in metrics[k]["pairs"] if dec(p["gain_decimal"]) < -dec(margin)]
                    for k,margin in GUARDS.items()}
    return dict(left=left,right=right,same_field=left.split(".")[0] == right.split(".")[0],
                decision=decide(metrics,cold_record,main),
                individual_quality_alerts=guard_alerts,
                worse_over_020mm=sorted(declines,key=lambda x:-x["worse_mm"]),metrics=metrics)


def analyze(j, index):
    record = cold(j,index["r176"])
    rows,blocked = collect(j,index)
    return dict(schema="r178.pairs.report.1", input=index, calibration=record, blocked=blocked,
                parameters=dict(scans=list(SCANS), dev=list(DEV), nondev=list(REST), blind=False,
                                numpy=np.__version__,seed=SEED,draws=BOOT,unit="paired scene",
                                interval="two-sided equal-tailed percentile, linear quantiles",
                                gain="positive improves. CD = left - right, F1/F5 = right - left (pp)",
                                margins=GUARDS, alerts_mm=.020, multiplicity_adjusted=False),
                contrasts={label:contrast(rows,*args,record) for label,args in design().items()})


def export(d, report, index_sha):
    d.mkdir(parents=True,exist_ok=False)
    def write(name,data):
        raw = (json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n").encode()
        with (d/name).open("xb") as f:
            f.write(raw)
        return digest(raw)
    report_sha = write("report.json",report)
    with (d/"pairs.csv").open("x",newline="",encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["contrast","metric","scan","development","left","right","gain","direction"])
        for label,r in report["contrasts"].items():
            for k,s in r["metrics"].items():
                for p in s["pairs"]:
                    w.writerow([label,k,p["scan"],int(p["scan"] in DEV),p["left"],p["right"],
                                p["gain_decimal"],s["improvement"]])
    receipt = dict(index=index_sha,program=digest(THIS.read_bytes()),report=report_sha,
                   csv=digest((d/"pairs.csv").read_bytes()))
    return write("complete.json",receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    a = p.parse_args()
    j = Path(os.environ["J"])
    v = Path(os.environ.get("V",str(j.parent)))
    need(__debug__ and v == j.parent and v.name == "VRLab" and v.resolve() == v
         and safe(v,j).is_dir() and safe(j,THIS).is_file()
         and (os.name != "nt" or j.drive.upper() == "D:"), "install under V/J")
    path = safe(j/"out",j/a.index)
    index = read(path,a.sha256)
    report = analyze(j,index)
    need(read(path,a.sha256) == index, "changed index")
    d = safe(j,j/f"out/R178/pairs/{time.time_ns()}")
    receipt = export(d,report,a.sha256)
    print("PAIRED178", d, receipt)
    print("delta_mm", (report["calibration"] or {}).get("delta_mm"), "seen scenes, exploratory")
    for label,r in report["contrasts"].items():
        g = r["metrics"]["CD"]["all15"]
        if not g["n"]:
            print(label,"no CD pairs")
            continue
        ci = ",".join(f"{x:+.5f}" for x in g["ci95"]) if g["ci95"] else "-"
        print(label,g["n"],f'G {g["mean"]:+.5f} [{ci}]',g["wins"],"pass",r["decision"]["all_pass"])


if __name__ == "__main__":
    main()
