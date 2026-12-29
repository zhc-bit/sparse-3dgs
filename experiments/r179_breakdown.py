"""Read previously accepted R178/R179 auxiliary readout indices. Geometry only.

python -Bu "$BREAKDOWN179" --index "$I" --sha256 "$H" [--index "$I2" --sha256 "$H2"]
V, J, PAIRS178 and BREAKDOWN179_SHA identify the signed deployment. No renderer,
evaluator or archive codec is invoked. Original dispatch acceptance remains the
authority for large assets. The index pins and all small receipts are checked.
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
import sys
import time
from types import ModuleType

HERE = Path(__file__).absolute()
PAIRS = "a450d31eef4f2e0e00baa43da036c925cf9d5f6fd68620775ac9c93e0c0405f1"
DRIVERS = dict(R177="470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537",
               R178="20f0efd3735bf0c243fa0248ecc46cdde0df48f4f93f880dd5c0385aba452560",
               R179="c5bc3dbdfc64bbf86d6178dba46596ed95a170814150cd706e803b25e3468bfd")
# P.signature of the original training release minus driver, readout code,
# metrics protocol with numpy/cv2 versions normalized to "-", and visibility.
TRAIN = "19e4da6a273a24a43d443d9943276eed5c00be7a7135e88f798e78a50ff3ca35"
READER = "48743a5f3274015517d8b8b0cc176b5cfa5c546c11fb6f3818bd5c8529b39b8b"
DEPTH_PROTOCOL = "4f861682aa33a2690e6f551272424c7cf5b68bee4925ed987048a0a27f6a98a5"
VIS_PROTOCOL = "332a02600ad2c27d1d725101db522bc83d132fb19a15f3eb9284df3c09abf328"
WRAPPER = "ed5a19681a78dbcd22434bb9ee24b9a64fc468b7883b66d4b76827cc441b9c0f"
CLASSIFIER = "4774b171937c62b1427e95fc1f6ac9965f53b46a7185693c7299ab8d4487d327"
FRUSTUM = ("frustum3","frustum_extra7","frustum_none10")
VISIBLE = ("visible3","visible_extra7","unsupported10","visibility_unknown")
REPS = ("gaussian","mesh_three","mesh_all")
BASE = ("whole","fg")
CATEGORIES = ("outside","consistent","occluded","unknown")
COUNT = ("n","hit","miss","within1","within5","early","late")
TRANS = ("old_within","both_right","wrong_to_right","right_to_wrong","both_wrong")
RATES = ("hit1","hit5","miss_rate","early_rate","late_rate","L5","L20","L200")
PAIR_RATES = ("old_hit","wrong_to_right_rate","right_to_wrong_rate","net_rate",
              "repair_given_wrong","damage_given_right")
STAGE = "deployment"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def exact(p,root):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),"outside job")
    return p


def sha(b):
    return hashlib.sha256(b).hexdigest()


def setup():
    j,v = Path(os.environ["J"]),Path(os.environ["V"])
    need(__debug__ and j.parent==v and v.is_absolute() and v.name=="VRLab" and v.resolve(strict=True)==v
         and exact(j,v).is_dir() and exact(HERE,j).is_file() and
         (sys.platform=="linux" and v.parts[:3]==("/","XYAIFS00","HOME") or
          os.name=="nt" and j.drive.upper()=="D:" and
          ("reports","round179","breakdown") in list(zip(v.parts,v.parts[1:],v.parts[2:]))),"workspace")
    pin = os.environ["BREAKDOWN179_SHA"]
    need(sha(HERE.read_bytes())==pin,"program")
    p = exact(Path(os.environ.get("PAIRS178",HERE.with_name("r178_pairs.py"))),j)
    code = p.read_bytes()
    need(sha(code)==PAIRS,"reader pin")
    P = ModuleType("pinned_pairs")
    P.__file__ = str(p)
    exec(compile(code,str(p),"exec"),vars(P))
    return j,P,pin


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True,action="append")
    parser.add_argument("--sha256",required=True,action="append")
    parser.add_argument("--region",choices=BASE+VISIBLE+FRUSTUM,default="whole",
                        help="console selection only. Files always include every available region")
    a = parser.parse_args(argv)
    need(len(a.index)==len(a.sha256) and len(set(a.index))==len(a.index),"index pin count")
    return a


def pinned(P,d,done,k):
    return P.read(exact(d/k,d),done["files"][k])


def indices(j,P,a):
    merged,refs,drivers,cal = {},[],{},None
    for name,h in zip(a.index,a.sha256):
        path = exact(name,j/"out")
        parts = path.relative_to(j/"out").parts
        need(len(parts)==4 and parts[0] in ("R178","R179") and parts[1]=="dispatch" and
             re.fullmatch("[0-9]+",parts[2]) and parts[-1]=="index.json","dispatch index")
        x = P.read(path,h)
        need(set(x)=={"schema","verified","drivers","r176","runs"} and x["verified"] is True
             and x["schema"]=="r178.pairs.1" and x["runs"] and x["drivers"].get("R177")==DRIVERS["R177"]
             and all(DRIVERS.get(k)==v and k in DRIVERS for k,v in x["drivers"].items()),"index format")
        drivers.update(x["drivers"])
        keys = set()
        for row in x["runs"]:
            key = n,N,kind = row["scan"],row["N"],row["variant"]
            need(key not in keys and row["readout"] and row["three"] and row["all"]
                 and (n in P.DEV or x["r176"] is not None),"missing or duplicate run")
            group = "R177" if n in P.DEV else "R178" if kind=="primary" else "R179"
            need(group in x["drivers"] and Path(row["model"]["file"]).parts[:2]==("out",group),
                 "model allocation")
            need(merged.setdefault(key,row)==row,"crossed model or attempt")
            keys.add(key)
        need(all((n,3,"primary") in keys and (n,N,"primary") in keys for n,N,_ in keys),
             "missing trio or parent")
        if x["r176"] is not None:
            if cal is None:
                cal = x["r176"]
            need(cal==x["r176"],"different calibration")
        refs.append(dict(file=path.relative_to(j).as_posix(),sha256=h))
    index = dict(schema="r178.pairs.1",verified=True,drivers=drivers,r176=cal,runs=list(merged.values()))
    rows,blocked = P.collect(j,index)
    need(not blocked and len(rows)==len(merged)*2,"incomplete join")
    cold = P.cold(j,cal)
    return merged,refs,drivers,None if cold is None else cold["delta_mm"]


def near(a,b):
    if b is None:
        need(a is None,"missing value")
    else:
        need(type(a) in (float,int) and math.isfinite(a) and
             math.isclose(a,b,rel_tol=1.e-11,abs_tol=1.e-11),"derived value")


def integer(x,limit=2**63-1):
    need(type(x) is int and 0<=x<=limit,"counter")
    return x


def ratio(n,d):
    return n/d if d else None


def geometry(j,P,row,model,stamp,which):
    ref = row[which]
    g,_ = P.unified(j,ref,model,stamp,which)
    path,rec = P.fetch(j,ref)
    d = exact(Path(rec["attempt"]),path.parent)
    req,res = rec["request"],rec["result"]
    need(d.parent==path.parent and re.fullmatch("attempt-[0-9]+",d.name)
         and P.read(exact(d/"complete.json",d),ref["sha256"])==rec
         and str(d/"output")==res["reference"],"unified receipt")
    n = row["scan"]
    derived = {"output/mesh-in-dtu-mm.ply",f"output/vis_{n:03d}_d2s.ply",f"output/vis_{n:03d}_s2d.ply"}
    small = {"request.json","result.json","source.json","coordinates.json","output/risk.json",
             "output/dtueval-trace.json","output/metrics.json"}
    need(set(rec["files"])==small|derived and all(P.pin(rec["files"][k]) for k in derived),"unified files")
    items = {k:pinned(P,d,rec,k) for k in small}
    risk,score,t = items["output/risk.json"],items["output/metrics.json"],items["output/dtueval-trace.json"]
    need(items["request.json"]==req and items["result.json"]==res and risk==res["row"]
         and score==res["score"] and t["inputs"]==score["inputs"] and t["mode"]=="official"
         and t["worker_count"]==2 and t["chunk"] is None and t["radius_query"]=={}
         and t["versions"]==req["versions"] and t["adapter_sha256"]==P.UNIFIED
         and t["metrics_sha256"]==rec["files"]["output/metrics.json"],"unified trace")
    for side,num,used in (("d2s","prediction_points_in_mask","prediction_points_retained"),
                          ("s2d","scan_points_above_plane","scan_points_retained")):
        prefix = side+"_"
        total,drop = [integer(risk[prefix+k]) for k in ("n","d20")]
        need(total==score[num] and total-drop==score[used]>0,"truncation support")
        near(risk[prefix+"bad"],100.*(drop/total))
        near(risk[prefix+"cap20"],(risk[prefix+"keep"]*(total-drop)+20*drop)/total)
        for k in ("n","d20","bad","cap20","F1","F5"):
            g[prefix+k] = risk[prefix+k]
        need(g[prefix+"F1"]<=g[prefix+"F5"],"direction F")
    for k in ("bad","cap20"):
        near(risk[k],(g["d2s_"+k]+g["s2d_"+k])/2)
    mesh = model["proof"]["mesh"][which]
    g.update(bad=risk["bad"],vertices=integer(mesh["vertices"]),faces=integer(mesh["faces"]),
             model_sha=row["model"]["sha256"],field_sha=stamp["field"],mesh_sha=mesh["sha"],
             score_sha=ref["sha256"],readout_sha=row["readout"]["sha256"])
    return g


def rates(r):
    n = r["n"]
    need(n==r["hit"]+r["miss"] and r["within1"]<=r["within5"] and
         r["within5"]+r["early"]+r["late"]==r["hit"],"hit/miss totals")
    for name,k in zip(RATES[:5],("within1","within5","miss","early","late")):
        near(r[name],ratio(r[k],n))
    prev = 0.
    for q in (5,20,200):
        key = f"L{q}"
        cost = r["sum_"+key]
        need(type(cost) in (float,int) and math.isfinite(cost) and
             max(prev,q*r["miss"])<=cost<=q*n,"depth loss")
        near(r[key],ratio(cost,n))
        prev = cost
    if r["paired"] is not None:
        need(set(r["paired"])=={"1","5"},"paired levels")
        for level,t in r["paired"].items():
            old,both,good,bad,wrong = [integer(t[k],n) for k in TRANS]
            need(old==both+bad and both+good==r["within"+level] and both+good+bad+wrong==n,
                 "transition totals")
            for k,v in zip(PAIR_RATES,(ratio(old,n),ratio(good,n),ratio(bad,n),ratio(good-bad,n),
                                       ratio(good,n-old),ratio(bad,old))):
                near(t[k],v)


def macro(m,rows,keys):
    need(m["count"]==len(rows)==25,"camera count")
    values = {}
    for k in keys:
        seen = [r[k] for r in rows if r[k] is not None]
        need(m["contributing"][k]==len(seen),"camera support")
        val = ratio(math.fsum(seen),len(seen))
        near(m[k],val)
        values[k] = val
        values[k+"_cameras"] = len(seen)
    return values


def summary(item,frames,rep,part,paired):
    rows = [f["scores"][rep][part] for f in frames]
    pool = item["pixel"][part]
    m = item["camera"][part]
    family = "gaussian" if rep=="gaussian" else "mesh"
    need(item["camera_count"]==25 and m["kind"]==family and (m["paired"] is not None)==paired,
         "representation")
    for r in [*rows,pool]:
        need(r["kind"]==family and (r["paired"] is not None)==paired,"representation or reference")
        for k in COUNT:
            integer(r[k],1920000*(25 if r is pool else 1))
        rates(r)
    out = macro(m,rows,RATES)
    for k in (*COUNT,"sum_L5","sum_L20","sum_L200"):
        near(pool[k],sum(r[k] for r in rows))
        out[k] = pool[k]
    for k in RATES:
        out["pixel_"+k] = pool[k]
    if paired:
        for q in ("1","5"):
            pair = [r["paired"][q] for r in rows]
            p = pool["paired"][q]
            pm = macro(m["paired"][q],pair,PAIR_RATES)
            for k in TRANS:
                need(p[k]==sum(t[k] for t in pair),"pooled transitions")
                out[k+"_"+q] = p[k]
            for k,v in pm.items():
                out[k+"_"+q] = v
            for k in PAIR_RATES:
                out["pixel_"+k+"_"+q] = p[k]
    return out


def readout(j,P,row,stamp,base,cohort):
    path,done = P.fetch(j,row["readout"])
    d = path.parent
    expected = {"manifest.json","summary.json","metrics.csv","timing.csv",
                *(f"cam-{v:02d}.json" for v in P.VIEWS)}
    need(set(done["files"])==expected and {p.name for p in d.iterdir()}==expected|{"complete.json"},
         "readout inventory")
    for k in ("metrics.csv","timing.csv"):
        need(sha(exact(d/k,d).read_bytes())==done["files"][k],"sealed table")
    man = pinned(P,d,done,"manifest.json")
    sums = pinned(P,d,done,"summary.json")
    ident = man["identity"]
    data = ident["data"]
    visible = man["visibility"] is not None
    tag = "visible-v1" if visible else "frustum-v1"
    n = row["scan"]
    need(ident["tag"]==tag and d==j/"out/readout178"/tag/Path(stamp["attempt"]).relative_to("out")
         /P.signature(ident)[:16] and man["engine"]==stamp["engine"] and man["independent_checks"]==[11,23]
         and P.signature(ident["code"])==READER and P.signature(dict(man["protocol"],cv2="-",numpy="-"))==DEPTH_PROTOCOL
         and man["lpips"]["available"] is True and set(sums["summary"])==set(REPS),"readout protocol")
    for k in ("receipt","archive","camera"):
        P.pin(data[k])
    if visible:
        v = data["visibility"]
        need(P.signature(man["visibility"])==VIS_PROTOCOL and v["protocol"]==man["visibility"] and
             v["camera"]==data["camera"] and v["code"]==dict(wrapper=WRAPPER,source_classifier=CLASSIFIER,
                                                              base=P.READOUT),"visibility protocol")
    else:
        need("visibility" not in data,"visibility evidence")
    family = (tag,P.signature(man["protocol"]),P.signature(ident["code"]),data["receipt"])
    need(cohort.setdefault("protocol",family)==family,"mixed camera protocol")
    if base is not None:
        need(man["reference"]==base["stamp"],"different A field")
    groups = FRUSTUM+(VISIBLE if visible else ())
    parts = BASE+groups
    alias = len(stamp["source"])==3
    frames = []
    for v in P.VIEWS:
        f = pinned(P,d,done,f"cam-{v:02d}.json")
        r = f["record"]
        camera = r["camera"]
        need(f["sha"]==P.signature(r) and camera["id"]==v and camera["scan"]==n and
             camera["job"]==done["job"] and P.pin(camera["K"]) and P.pin(camera["E"]),"camera identity")
        need(set(r["target"])=={"rgb","fg","depth_mm","valid"} and
             all(P.pin(h) for h in r["target"].values()) and set(r["groups"])==set(groups) and
             set(r["scores"])==set(r["candidate"])==set(REPS) and
             (r["reference"] is not None)==(base is not None),"frame inventory")
        count = r["scores"]["gaussian"]["whole"]["n"]
        den = {part:integer(x["n"],1920000) for part,x in r["groups"].items()}
        need(all(P.pin(x["sha"]) for x in r["groups"].values()) and
             sum(den[k] for k in FRUSTUM)==count and 0<count<=1920000,"frustum denominator")
        if visible:
            vis = r["visibility_by_source"]
            need(set(vis)==set(map(str,P.SOURCES)) and all(set(k)==set(CATEGORIES) and
                 sum(integer(t,1920000) for t in k.values())==count for k in vis.values()) and
                 sum(den[k] for k in VISIBLE)==count and den["visible3"]<=den["frustum3"]
                 and den["unsupported10"]>=den["frustum_none10"],"visibility denominator")
        den.update(whole=count,fg=r["scores"]["gaussian"]["fg"]["n"])
        need(0<den["fg"]<=count and all(set(s)==set(parts) and
             all(s[k]["n"]==den[k] for k in parts) for s in r["scores"].values()),"depth denominator")
        if alias:
            need(r["scores"]["mesh_three"]==r["scores"]["mesh_all"],"three-source alias")
        for name,three in (("candidate",alias),("reference",True)):
            a = r[name]
            if a is None:
                continue
            need(set(a)==set(REPS) and all(P.pin(x["sha"]["z"]) for x in a.values()),"depth hashes")
            if three:
                need(a["mesh_all"].get("alias")=="mesh_three" and
                     a["mesh_all"]["sha"]==a["mesh_three"]["sha"],"mesh alias")
            else:
                need("alias" not in a["mesh_all"],"separate PLY required")
            if v in (11,23):
                for rep in ("mesh_three",) if three else REPS[1:]:
                    test = a[rep]["open3d"]
                    need(0<=test["median"]<.005 and 0<=test["off_005"]<.005*test["N"],"mesh cross-check")
        if base is not None:
            old = base["frames"][len(frames)]
            need(all(camera[k]==old["camera"][k] for k in ("K","E")) and
                 all(r.get(k)==old.get(k) for k in ("target","groups","visibility_by_source")),
                 "different held camera, target or partition")
            for rep in REPS:
                need(old["candidate"][rep]["sha"]["z"]==r["reference"][rep]["sha"]["z"],"different A depth")
                for region in parts:
                    x,y = r["scores"][rep][region],old["scores"][rep][region]
                    need(x["n"]==y["n"] and all(x["paired"][q]["old_within"]==y["within"+q]
                         for q in ("1","5")),"reference support")
        frames.append(r)
    info = {}
    for rep in REPS:
        t = sums["summary"][rep]
        need(set(t["camera"])==set(t["pixel"])==set(parts),"missing depth summary")
        info[rep] = {part:summary(t,frames,rep,part,base is not None) for part in parts}
    return dict(stamp=man["candidate"],frames=frames,info=info)


def combine(j,P,a):
    global STAGE
    STAGE = "index-or-pairing"
    jobs,refs,drivers,delta = indices(j,P,a)
    arms,depth,coverage,cohort = [],[],[],{}
    for n in sorted({n for n,_,_ in jobs}):
        base = None
        requested = sorted((k for k in jobs if k[0]==n),key=lambda k:(k[1],k[2]))
        for key in requested:
            _,N,kind = key
            row = jobs[key]
            STAGE = f"model-scan{n}-n{N}-{kind}"
            model,stamp = P.model(j,row,drivers)
            need(P.signature({k:v for k,v in stamp["release"].items() if k!="driver"})==TRAIN and
                 stamp["config"]["fresh"]==(kind=="primary") and (N==3)==(base is None),"training release")
            STAGE = f"camera-scan{n}-n{N}-{kind}"
            frames = readout(j,P,row,stamp,base,cohort)
            if N==3:
                base = frames
            for arm,which in ([("A","three")] if N==3 else [("B","three")] if kind=="aux" else
                              [("C","three"),("D","all")]):
                STAGE = f"geometry-scan{n}-n{N}-{arm}"
                g = geometry(j,P,row,model,stamp,which)
                label = dict(scan=n,N=N,arm=arm,field_sources=len(stamp["source"]),
                             mesh_sources=3 if which=="three" else N)
                arms.append(dict(label,**g))
                for name,rep in (("gaussian","gaussian"),("mesh","mesh_"+which)):
                    for part,metrics in frames["info"][rep].items():
                        depth.append(dict(label,kind=name,region=part,reference="A" if N>3 else None,**metrics))
        for N in (5,10):
            coverage.append(dict(scan=n,N=N,A=True,B=(n,N,"aux") in jobs,
                                 C=(n,N,"primary") in jobs,D=(n,N,"primary") in jobs))
    STAGE = "recheck"
    for item in refs:
        P.fetch(j,item)
    need(a.region in {r["region"] for r in depth},"requested region unavailable")
    return dict(schema="r179.breakdown.1",indices=refs,drivers=drivers,delta_mm=delta,
                protocol=cohort["protocol"][0],protocol_sha=cohort["protocol"][1],
                reader_sha=cohort["protocol"][2],held_sha=cohort["protocol"][3],
                views=P.VIEWS,coverage=coverage,geometry=arms,depth=depth,
                definitions=dict(A="three-source reference",B="fixed trio, extra measurement only",
                    C="N-source field, first three mesh",D="same field as C, all N mesh",
                    geometry="mm. keep distances <20. bad and F1/F5 in percent. cap20 clamps both directions",
                    depth="mm, positive target Z. miss pays full cap. hits inclusive. rates are fractions",
                    paired="versus A only. suffix _1 or _5 in mm. zero denominator is null",
                    average="camera macro over supported views. pixel_ pooled separately. counts pooled",
                    partitions="frusta and visibility are separate partitions using all ten sources",
                    scope="Verified dispatch receipts and small files only. No recheck of large binary assets"))


def encode(data):
    return (json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream,list(dict.fromkeys(k for r in rows for k in r)),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def publish(j,P,pin,report):
    global STAGE
    STAGE = "publish"
    d = exact(j/f"out/R179/breakdown/{time.time_ns()}",j/"out")
    d.mkdir(parents=True,exist_ok=False)
    def put(name,raw):
        path = exact(d/name,d)
        with path.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        need(path.read_bytes()==raw,"output changed")
        return sha(raw)
    hashes = {"report.json":put("report.json",encode(report))}
    for key in ("geometry","depth","coverage"):
        hashes[key+".csv"] = put(key+".csv",table(report[key]))
    need(sha(HERE.read_bytes())==pin and sha(P.THIS.read_bytes())==PAIRS,"release drift")
    for item in report["indices"]:
        P.fetch(j,item)
    receipt = dict(schema="r179.breakdown.receipt.1",program=pin,pairs=PAIRS,
                   indices=report["indices"],files=hashes)
    return d,put("complete.json",encode(receipt))


def show(report,region):
    lookup = {(r["scan"],r["N"],r["arm"],r["kind"]):r for r in report["depth"] if r["region"]==region}
    def num(x,scale=1,d=2):
        return "-" if x is None else f"{scale*x:.{d}f}"
    print("179",region,"mm | F1/F5/drop %, hit1/hit5/miss %, L20 mm, repair/damage@5 % of all vs A")
    print("scan N arm CD Acc Comp F1 F5 cap20 drop | gaussian hit1/hit5/miss/L20/+/- | mesh same")
    for g in report["geometry"]:
        key = (g["scan"],g["N"],g["arm"])
        def cell(kind):
            r = lookup[key+(kind,)]
            values = [num(r[k],100) for k in ("hit1","hit5","miss_rate")]
            values.append(num(r["L20"],1,3))
            values.extend(num(r.get(k+"_rate_5"),100) for k in ("wrong_to_right","right_to_wrong"))
            return "/".join(values)
        print(*key,*(num(g[k],1,4 if k in ("CD","Acc","Comp","cap20") else 2) for k in
                    ("CD","Acc","Comp","F1","F5","cap20","bad")),"|",cell("gaussian"),"|",cell("mesh"))
    for row in report["coverage"]:
        if row["C"] and not row["B"]:
            print("MISSING179",row["scan"],row["N"],"B")


def main(argv=None):
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    a = parse(argv)
    j,P,h = setup()
    report = combine(j,P,a)
    d,s = publish(j,P,h,report)
    show(report,a.region)
    print("BREAKDOWN179",d/"complete.json",s,flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception:
        # Never forward numeric values or records from a rejected upstream metric.
        print("REJECT179BREAKDOWN",STAGE,file=sys.stderr)
        sys.exit(2)
