"""Read-only CPU comparison of a fixed R177 primary trio with its R176 cold r1.

V, J and --attempt must be canonical absolute paths. The cold reference is
taken from the attempt manifest and must agree with the cold job record.
Writes nothing. Stdout is JSON. A failed attempt needs explicit --partial.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np

HERE = Path(__file__).absolute()
RUN = "470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
BENCH = "04a358ff3d604de0cf9099b92d0db935fc11a6c9dfb0f80c386cf161469ca957"
PORT = "2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c"
ENGINE = "1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0"
CATALOG = "7bd6ed555f496cf874e530e3168d2ae6476ca1967ab23c71bde8dc6a0e0d4b39"
PINS = {
    "r176_inputs": "538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b",
    "r177_views": "a76ea725c5ff73d60bd636debb40645fbce292408a6b7f75e2b2edebdcdcf4fa",
    "r177_front": "4cb60c5c0cdd807efc7974303eaf361feb365de1e92d7cc68b6c73e00c4c0225",
    "r177_consensus": "3981fb07f6a22d994195912c4b8740bfa68117bfd587010e1eb5602cca75dbfd",
    "r177_motion": "eebd4af9200e801d585e78c3939616321ffa4bab7febe042afefe458de2b2ec7",
    "r177_optics": "f6036fcb4a14a159af34e1611951cc1b650201ec341b6f7ab1e5165296058712",
    "r177_sh": "44f72dafea5172feb0163d51b7b61d7129b4bbffbcae63bfa3f74cd2813a9325",
    "r177_appearance": "1517237ff5bde1202273920500d8ae30a2af550a017f5eff8b721ce44c3142fc",
    "r177_verify": "2fd2b832da2b3913beb5fb32a2f4a755492f3801a7de6cbad322611fab85d1bc",
    "r179_aux": "9b05020d2eb0b4492e3149998b00c751d4165aca4f371697afd39405bcd60f8d"
}
TRIO = [22,25,28]
TOTAL = 3*504*672
GEO = dict(xyz=(3,), quat=(4,), scale=(2,), reference=(), axis=(2,))
OBS = ("d","valid","measured","direct","mass","mean","propagated")
FRONT = ("rgb","z","basis","keep","delta","center","low","high")


def need(x, why):
    if not x:
        raise ValueError(str(why))


def safe(root, p):
    need(root in p.parents and p.is_absolute() and ".." not in p.parts and
         not p.is_symlink() and p.resolve(strict=True)==p, p)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def raw(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",",":"), allow_nan=False).encode()).hexdigest()


def no_duplicate(pairs):
    a = dict(pairs)
    need(len(a)==len(pairs), "duplicate JSON keys")
    return a


def read(root, name):
    return json.loads(safe(root, root/name).read_bytes(), object_pairs_hook=no_duplicate)


def check_files(root, listing):
    need(isinstance(listing,dict) and listing, "file list")
    for name, expected in listing.items():
        p = Path(name)
        need(not p.is_absolute() and str(p.as_posix())==name and ".." not in p.parts, name)
        need(sha(safe(root,root/p))==expected, ("changed file",name))


def arrays(root, name):
    with np.load(safe(root,root/name), allow_pickle=False) as a:
        need(len(a.files)==len(set(a.files)), name)
        out = {k:a[k] for k in a.files}
    for k,x in out.items():
        need(x.dtype.kind in "buif" and bool(np.isfinite(x).all()), (name,k))
    return out


def shape_digest(g):
    h = hashlib.sha256()
    need(set(g)==set(GEO), "geometry schema")
    for k,tail in GEO.items():
        x = np.ascontiguousarray(g[k])
        need(x.shape==(TOTAL,*tail) and x.dtype==np.float32, k)
        h.update(k.encode())
        h.update(str((x.dtype.str,x.shape)).encode())
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def difference(a,b):
    need(a.shape==b.shape and a.dtype==b.dtype, "array dtype or shape mismatch")
    if np.array_equal(a,b):
        return dict(changed=0,max_abs=0.,mean_abs=0.)
    x, y = a.ravel(), b.ravel()
    changed = 0
    total = top = 0.
    first = None
    for off in range(0,x.size,262144):
        left,right = x[off:off+262144],y[off:off+262144]
        diff = np.abs(left.astype(np.float64)-right)
        if first is None and np.any(diff):
            first = list(map(int,np.unravel_index(off+int(np.argmax(diff!=0)),a.shape)))
        top = max(top,float(diff.max()))
        changed += int(np.count_nonzero(diff))
        total += float(diff.sum())
    return dict(changed=changed,max_abs=top,mean_abs=total/x.size,first_index=first)


class Table:
    def __init__(self):
        self.rows = []
        self.first = None

    def add(self,stage,key,a,b,**extra):
        equal = a==b
        row = dict(stage=stage, key=key, equal=equal, **extra)
        if not equal:
            if self.first is None:
                self.first = stage
            row.update(cold=a,current=b)
        self.rows.append(row)

    def pair(self,stage,key,a,b,unit):
        self.add(stage,key,raw(a),raw(b),unit=unit,**difference(a,b))


def cold(j,x,n):
    stem = f"scan{n}-r1"
    safe(j/"out/R176",x)
    d = x.parent.parent
    cohort = d.parent.parent.parent
    need(cohort.parent==j/"out/R176" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}",cohort.name)
         and d.parent==cohort/"Pile/cold" and re.fullmatch(r"attempt-\d+-\d+",d.name)
         and x==d/"products"/stem,"cold path")
    rec = read(d.parent,"records/"+stem+".json")
    stat = read(d,"status.json")
    ids = read(cohort,"identity.json")
    job = dict(scan=n,repeat=1)
    need(stat["ids"]==ids["ids"] and stat["gpu"]==ids["gpu"] and ids["ids"]["benchmark"]==BENCH
         and ids["ids"]["worker"]==WORKER and stat["mode"]=="cold" and stat["method"]=="Pile"
         and stat["rc"]==rec["rc"]==0 and not stat["errors"] and stat["jobs"]==read(d,"jobs.json")==[job]
         and len(stat["done"])==1 and all(stat["done"][0][k]==v for k,v in job.items())
         and rec["attempt"]==str(d) and rec["status_sha"]==sha(d/"status.json"),"cold status")
    check_files(d,{"events.jsonl":stat["events_digest"],"samples.jsonl":stat["sample_digest"]})
    r = read(x,"receipt.json")
    f = read(x,"front.json")
    need(rec["data"]==r and rec["receipt_sha"]==sha(x/"receipt.json") and rec["receipt"]==str(x/"receipt.json")
         and rec["asset"]==str(x/"Pile") and r["on_disk"]==str(x) and r["method"]=="Pile"
         and r["mode"]=="cold" and r["repeat"]==1 and r["scan"]==f["scan"]==n and r["points"]==TOTAL
         and f["tag"]=="Pile" and f["program"]==r["initialization"]["worker"]==WORKER
         and f["engine"]==r["initialization"]["plan"] and f["source"]==r["source_adapter"]==PINS["r176_inputs"]
         and f["upstream"]==ENGINE and r["native"]==f["aperture"] and f["shape"]==[3,504,672]
         and f["widths"]==[7,5] and f["fit"]==[180,48,24] and f["fraction"]==.70 and f["seed"]==601
         and f["front"]==r["front"] and set(f["front"])==set(FRONT), "cold request")
    proof = {}
    for name in ("move-C","move-U70","Pile"):
        y = safe(x,x/name)
        q = read(y,"verified.json")
        check_files(y,q["files"])
        proof[name] = q
        tag = name.removeprefix("move-")
        need(all(q["request"][k]==v for k,v in dict(f,tag=tag).items()),("request",name))
    p = proof["Pile"]
    need(proof["move-U70"]["request"]["parent"]==sha(x/"move-C/verified.json")
         and p["request"]["moves"]=={tag:proof["move-"+tag]["output"] for tag in ("C","U70")}
         and p["field"]["sha"]==p["files"]["field.json"]==r["field_sha"]
         and p["mesh"]["sha"]==p["files"]["surface.ply"]==r["mesh_sha"]
         and p["files"]["median.npz"]==r["median_sha"],"cold lineage")
    return r,f,proof,ids["ids"]["inputs"],rec.get("issues",[])


def source(j,n,f,seal_sha):
    folder = safe(j,j/"pile/inputs176")
    manifest = read(folder,f"scan{n}.json")
    check = read(folder,f"scan{n}.checks.json")
    seal = read(folder,"sealed.json")
    catalog = read(j,"mirror-inventory.json")
    need(sha(j/"mirror-inventory.json")==CATALOG==seal["inventory"]==check["inventory"]
         and sha(folder/"sealed.json")==seal_sha and check["views"]==TRIO and check["native"]==[1600,1200]
         and check["scan"]==n and check["script"]==PINS["r176_inputs"]==seal["script"]
         and sha(folder/f"scan{n}.checks.json")==seal["scans"][str(n)]
         and sha(folder/f"scan{n}.json")==check["manifest"]==f["aperture"]["manifest"]
         and manifest["aperture"]==f["aperture"]["aperture"]=="rectified"
         and manifest["units"]=="m" and len(manifest["photos"])==3, "sealed native trio")
    m = catalog["scans"][str(n)]
    need(sha(safe(j,j/f"data/small_overlap/scan{n}/cameras.npz"))==check["camera"]==m["camera_sha256"],"poses")
    hashes = []
    for i,p in zip(TRIO,manifest["photos"]):
        file = safe(j,j/f"pile/native/scan{n}/image/{i:06d}.png")
        h = sha(file)
        need(str(file)==p["file"] and h==p["sha256"]==m["images"][str(i)]["sha256"],i)
        hashes.append(h)
    need(hashes==check["rgb"]==f["aperture"]["rgb"],"RGB order")
    return dict(K=raw(np.array([p["K"] for p in manifest["photos"]],dtype="f8")),
                E=raw(np.array([p["w2c"] for p in manifest["photos"]],dtype="f8")),
                rgb=hashes,pixels=check["pixels"])

def evaluate(j,x,n,partial=False,pin=None):
    root = j/f"out/R177/scan{n}-n3/primary"
    safe(j,x)
    need(n in (24,37,40,106) and x.parent==root and re.fullmatch(r"attempt-\d+",x.name), "R177 primary trio")
    a = read(x,"manifest.json")
    cfg = a["config"]
    tag = dict(driver=RUN,modules=PINS,worker=WORKER,port=PORT)
    want = dict(scan=n,N=3,sources=3,variant="primary",strategy="information",steps=180,
                branch="sparse",third=False,optics="Pile",fresh=True,seed=601,size=[504,672],
                windows=[7,5],fraction=.70,fit=[48,24])
    need(cfg==want and a["release"]==tag and a["root"]==str(x), "R177 manifest or release")
    cold_path = Path(a["args"]["cold"])
    r,f,proof,seal,issues = cold(j,cold_path,n)
    source_id = source(j,n,f,seal)
    old = proof["Pile"]["request"]
    cp = x/"complete.json"
    complete = None
    if partial:
        need(not cp.exists() and pin is None and safe(x,x/"failure.log").is_file(),"requires failed unsealed attempt")
    else:
        complete = read(x,"complete.json")
        need(pin is None or sha(cp)==pin,"external complete.json digest")
        need(complete["config"]==cfg and complete["release"]==tag and complete["points"]==TOTAL,"complete metadata")
        listing = complete["files"]
        need(set(listing)=={p.relative_to(x).as_posix() for p in x.rglob("*") if p.is_file() and p!=cp},
             "missing or extra R177 files")
        check_files(x,listing)
    table = Table()
    report = dict(scan=n, sealed=not partial, cold=str(cold_path), attempt=str(x), script=sha(HERE),
                  complete_sha=sha(cp) if complete else None, cold_receipt_sha=sha(cold_path/"receipt.json"),
                  cold_timing_issues=issues, same_input=None, rows=table.rows, unavailable=None,
                  comparison="independent cold runs, R176 then R177. Byte equality of field containers excluded.")
    if partial:
        report["failure_sha"] = sha(x/"failure.log")
    def ready(rel):
        if partial and not (x/rel).is_file():
            report["unavailable"] = rel
            return False
        safe(x,x/rel)
        return True
    def finish():
        report["first_observed_difference"] = table.first
        report["different"] = [v["stage"]+"."+v["key"] for v in table.rows if not v["equal"]]
        return report
    if not ready("front177-start.json"):
        return finish()
    start = read(x,"front177-start.json")
    graph = start["graph"]
    need(start["output"]==str(x) and start["script"]==PINS["r177_front"] and
         start["inputs"]==PINS["r176_inputs"] and start["program"]==ENGINE and
         graph["source"]==TRIO and graph["N"]==3 and graph["scan"]==n and
         graph["strategy"]=="information" and graph["folder"]==str(j/"out/views177"), "front request")
    views = safe(j,j/"out/views177")
    sealed = read(views,"sealed.json")
    layout = f"scan{n}-n3.json"
    need(graph["seal"]==sha(views/"sealed.json") and graph["views"]==sealed["views"]
         and graph["layout"]==sealed["graphs"][layout],"source graph")
    check_files(views,{layout:graph["layout"],"views.json":graph["views"]})
    for key in ("rgb","pixels","K","E"):
        table.add("input",key,source_id[key],graph["input"][key])
    for key in ("raft","weights"):
        table.add("input",key,f[key],start[key])
    if complete:
        table.add("input","engine",f["engine"],complete["engine"])
    if not ready("front177.json"):
        return finish()
    front = read(x,"front177.json")
    check_files(x,front["files"])
    need(front["schedule"]==digest(graph) and front["source"]==TRIO,"front graph")
    hashes = front["data"]
    oldgeo = safe(cold_path,cold_path/"Pile")
    cold_z = arrays(oldgeo,"median.npz")
    for key in ("K","E"):
        table.add("working_cameras",key,raw(cold_z[key]),hashes[key])
    for key in FRONT:
        stage = "front_DA3" if key in ("rgb","z","basis") else "front_constraints"
        table.add(stage,key,f["front"][key],hashes[key])
    if not ready("motion.json"):
        return finish()
    motion = read(x,"motion.json")
    need(motion["source"]==TRIO and motion["scan"]==n and motion["steps"]==180
         and motion["fraction"]==.70 and motion["parameters"]==3024, "controller")
    params = arrays(cold_path,"move-C/controls.npz")
    for k,v in (("geo","g0"),("paint","paint")):
        table.add("controller",k,raw(params[v]),motion[k])
    del params
    table.add("unshrunk","delta",proof["move-C"]["output"]["delta"],motion["before"])
    moved = arrays(cold_path,"move-U70/motion.npz")
    need({k:raw(v) for k,v in moved.items()}==proof["move-U70"]["output"], "cold motion checksum")
    moved_new = None
    if not partial or (x/"movement.npz").is_file():
        moved_new = arrays(x,"movement.npz")
        need({k:raw(v) for k,v in moved_new.items()}==motion["output"], "current motion checksum")
    for k,unit in (("delta","mm"),("z","m")):
        if moved_new is not None:
            table.pair("motion_U70",k,moved[k],moved_new[k],unit)
        else:
            table.add("motion_U70",k,raw(moved[k]),motion["output"][k])
    if not ready("observations.json"):
        return finish()
    obs = read(x,"observations.json")
    need(obs["source"]==TRIO and obs["branch"]=="sparse" and obs["third"] is False,"measurement scope")
    for k in OBS:
        table.add("dual_window" if k in ("d","valid","measured") else "propagation",k,
                  old["observations"][k],obs[k])
    if not ready("fixed.json"):
        return finish()
    fixed = read(x,"fixed.json")
    need(fixed["digest"]==digest({k:v for k,v in fixed.items() if k!="digest"}) and
         fixed["fixed"]["front"]==hashes and fixed["fixed"]["motion"]==motion["output"] and
         fixed["control_receipt"]==digest(motion) and fixed["prep_receipt"]==digest(obs)
         and fixed["fixed"]["camera"]["input"]==graph["input"], "frozen measurements")
    for k in ("z","target","mask"):
        table.add("writeback",k,old["data"][k],fixed["data"][k])
    if not ready("regression.json"):
        return finish()
    native = read(x,"regression.json")
    need(native["cold"]==str(cold_path) and native["cold_receipt"]==report["cold_receipt_sha"]
         and native["front"]=={k:f["front"][k]==hashes[k] for k in FRONT}
         and native["cold_observations"]=={k:old["observations"][k]==obs[k] for k in OBS},
         "independent cold comparison")
    if moved_new is not None:
        need(native["motion"]=={k:bool(np.array_equal(v,moved_new[k])) for k,v in moved.items()},"motion flags")
    report["same_input"] = dict(observations=native["same_input"], targets=native["identical_targets"])
    ok = (set(native["same_input"])==set(OBS) and set(native["identical_targets"])=={"z","mask","target"}
          and all(flag is True for group in report["same_input"].values() for flag in group.values()))
    report["same_input_pass"] = ok
    need(partial or ok,"sealed attempt failed same-input control")
    if not ready("request.json"):
        return finish()
    for filename,pins in (("charts.npz",hashes),("targets.npz",fixed["data"])):
        need({k:raw(v) for k,v in arrays(x,filename).items()}==pins,filename)
    evidence = arrays(x,"evidence.npz")
    need(raw(evidence["cycle"])==obs["d"] and raw(evidence["cycle_valid"])==obs["valid"],"evidence")
    del evidence
    req = read(x,"request.json")
    need(read(x,"graph.json")==graph and req["graph"]==digest(graph) and req["config"]==cfg
         and req["release"]==tag and req["front"]==hashes and req["weights"]==start["weights"]
         and req["raft"]==start["raft"] and req["upstream"]==ENGINE
         and req["observations"]==sha(x/"observations.json") and req["motion"]==sha(x/"motion.json"),
         "assembly request")
    if complete:
        need(complete["front"]==hashes and complete["motion"]==motion and
             complete["engine"]==req["engine"],"completion record")
    else:
        table.add("input","engine",f["engine"],req["engine"])
    if not ready("calibration/optics168.json"):
        return finish()
    optical = read(x,"calibration/optics168.json")
    prior = read(oldgeo,"optics168.json")
    need(optical["program"]==prior["program"]==ENGINE and optical["label"]==prior["label"]=="Pile",
         "optics identity")
    newgeo = x/"Pile"
    geology = (newgeo/"field.json").is_file()
    if not partial or geology:
        safe(x,newgeo)
        left,right = read(oldgeo,"field.json"),read(newgeo,"field.json")
        need(left["format"]=="K-native-SH3/3-views/centered-differences/v1" and
             right["format"]=="R177-SH3-v2" and right["camera_ids"]==TRIO and right["request"]==req and
             left["count"]==right["count"]==TOTAL and left["degree"]==right["degree"]==3,"field schema")
        for fld,info in ((oldgeo,left),(newgeo,right)):
            need(set(info["files"])=={"geometry.npz","angles.bin"},"field file set")
            check_files(fld,info["files"])
        g,h = arrays(oldgeo,"geometry.npz"),arrays(newgeo,"geometry.npz")
        need(shape_digest(g)==left["geometry"] and shape_digest(h)==right["geometry"],"geometry digest")
        for k,unit in (("xyz","m"),("quat","unit"),("scale","m")):
            table.pair("geometry",k,g[k],h[k],unit)
    for k in ("prior","fingerprint"):
        table.add("frequency",k,prior["frequency"][k],optical["frequency"][k])
    for k in ("mass","hash","loss"):
        table.add("extinction",k,prior[k],optical[k])
    if not ready("Pile/field.json"):
        return finish()
    table.pair("frequency","reference",g["reference"],h["reference"],"frequency")
    table.pair("extinction","axis",g["axis"],h["axis"],"opacity")
    del g,h
    if not ready("Pile/verification.json"):
        return finish()
    p = read(newgeo,"verification.json")
    need(p["field_sha"]==p["mesh"]["field"]==sha(newgeo/"field.json")
         and p["mesh"]["three"]["sha"]==sha(safe(newgeo,newgeo/"surface.ply"))
         and p["mesh"]["all"]==p["mesh"]["three"] and p["fit"]["steps"]==24
         and p["angular"]["bound"]<=1.e-5 and p["explicit_regression"]["max_rgb"]<=1.e-5
         and p["explicit_regression"]["max_color"]<=1.e-5, "current prediction checks")
    if complete:
        need(p==complete["proof"],"signed proof")
    report["compact_vs_explicit"] = dict(max_rgb=p["explicit_regression"]["max_rgb"],
                                         max_color=p["explicit_regression"]["max_color"])
    with safe(oldgeo,oldgeo/"probe.csv").open(encoding="utf8",newline="") as inp:
        source_rows = list(csv.DictReader(inp))
    projections = p["mesh"]["projections"]
    need(len(source_rows)==len(projections)==3,"source renders")
    for key in ("rgb","alpha","z"):
        for i,(a,b) in enumerate(zip(source_rows,projections)):
            need(int(a["camera"])==i and b["id"]==TRIO[i],"source render order")
            table.add("rendered_"+key,str(TRIO[i]),a[key],b["sha"][key])
    new_z = arrays(newgeo,"median.npz")
    for k in ("K","E","z"):
        need(raw(new_z[k])==hashes[k] if k!="z" else new_z[k].shape==(3,504,672),"median grid")
        if k=="z":
            for i in range(3):
                need(raw(cold_z[k][i])==source_rows[i]["z"] and raw(new_z[k][i])==projections[i]["sha"]["z"],
                     "depth render hashes")
        table.pair("median",k,cold_z[k],new_z[k],"m" if k=="z" else "camera")
    for k in ("vertices","faces","sha"):
        table.add("mesh",k,proof["Pile"]["mesh"][k],p["mesh"]["three"][k])
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan",type=int,required=True,choices=(24,37,40,106))
    parser.add_argument("--attempt",type=Path,required=True)
    parser.add_argument("--complete-sha")
    parser.add_argument("--partial",action="store_true")
    parser.add_argument("--strict",action="store_true",help="exit 3 for independent cold drift")
    a = parser.parse_args()
    v,j = Path(os.environ["V"]),Path(os.environ["J"])
    need(__debug__ and v.name=="VRLab" and v.is_absolute() and v==v.resolve(strict=True)
         and j.parent==v and (os.name!="nt" or v.drive.upper()=="D:"),"workspace")
    safe(v,j)
    safe(j,HERE)
    result = evaluate(j,a.attempt,a.scan,a.partial,a.complete_sha)
    print(json.dumps(result,sort_keys=True,allow_nan=False,indent=2))
    return 4 if a.partial else 3 if a.strict and result["different"] else 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("INVALID177",type(error).__name__,str(error),file=sys.stderr)
        sys.exit(2)
