"""R189. Score Pile in the frozen DP-GS T&T environment (Python 3.7).

  "$R/protocol183/env/bin/python" -Bu "$R/r189_score.py" Truck
  "$R/protocol183/env/bin/python" -Bu "$R/r189_score.py" table

Use 20 calibrated source images for reconstruction and only those 20 camera
centers to change coordinates. No mesh or laser fitting before DP-GS run.py.
The 5/10/20 table reads the official-scorer receipts, never diagnostic scores.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).absolute()
ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330")
sys.path.insert(0, str(ROOT))
import r183_dpgs as D
import r185_eval_unposed as U
from r183_dpgs import load, need, save, sha

SCENES = {"Truck": (251, .005), "Caterpillar": (383, .005),
          "Barn": (410, .010), "Ignatius": (263, .003)}
KEY = {5: "R185-Pile", 10: "Pile", 20: "R189-Pile"}
RUN = {5: "R185-Pile", 10: "R182", 20: "R189"}
PRF = ("precision", "recall", "f1")
MESH = "Pile/surface_world.ply"
NOTE = ("Calibrated Pile; macro-mean of four scene scores. Uniform stride "
        "floor(total/(views-1)), first N frames. Ignatius: upstream code "
        "selects 21 at --n_images 20, frame 261 excluded for strict 20. "
        "Different counts are not nested. Not a replication of DP-GS training.")


def frames(s, n):
    count = SCENES[s][0]
    ids = list(range(0, count, count//(n-1)))
    need(len(ids) == n + int((s, n) == ("Ignatius", 20)), "unexpected raw frame count")
    return ids[:n], ids[n:]


def code_hashes(work):
    code = work/"tnt_eval"
    need(code.resolve() == code and D.SCENES == SCENES and len(U.PINS) == 7, "evaluator")
    hashes = {p.name:sha(p) for p in sorted(code.glob("*.py"))}
    for file, pin in U.PINS.items():
        data = (code/file).read_bytes()
        need(hashlib.sha1(b"blob %d\0"%len(data) + data).hexdigest() == pin, file)
    return hashes


def truth(base, s):
    _, truth_hashes = U.get_truth(base, s)
    for name, digest in truth_hashes.items():
        sha(base/name, digest)
    return truth_hashes


def align(base, s, ids, photos):
    count = SCENES[s][0]
    lines = (base/(s+"_COLMAP_SfM.log")).read_text().splitlines()
    need(len(lines) == 5*count and all(list(map(int, lines[5*i].split()))[:2] == [i,i]
         for i in range(count)), "unrecognized official frame numbering")
    ref = np.array([[list(map(float, lines[5*i+j].split())) for j in range(1,5)] for i in ids])
    src = np.linalg.inv(np.asarray([p["E"] for p in photos], dtype=float))
    need(len(src) == len(ref) == len(ids) and len(ids) in KEY, "camera count")
    for i in range(0, len(ids), 5):
        U.validate(src[i:i+5])
        U.validate(ref[i:i+5])
    # Validate in blocks but fit ONE similarity over ALL selected centers.
    metric = np.loadtxt(base/(s+"_trans.txt"))[:3,:3]
    diag = U.diagnostic(src, ref, metric)
    tr = np.asarray(diag["to_official_colmap"])
    need(np.isfinite(tr).all() and np.linalg.det(tr[:3,:3]) > 0, "invalid similarity")
    return diag


def model(root, s, n, d, stamp):
    need(d.resolve() == d and d.parent == root/"out"/RUN[n]/s
         and d.name.startswith("attempt-"), "attempt location")
    done = load(d/"complete.json", stamp)
    cfg, world, files = [done[k] for k in ("config", "world", "files")]
    rec = load(d/"inputs.json", files["inputs.json"])
    ids, excluded = frames(s,n)
    names = ["%06d.jpg"%(i+1) for i in ids]
    need(cfg["N"] == cfg["sources"] == world["sources"] == n and
         cfg["scene"] == rec["scene"] == s and cfg["slot_names"] == names
         and cfg["optics"] == "Pile" and done["points"] == n*504*672
         and files[MESH] == world["sha"], "model identity")
    blocks = done["proof"]["mesh"]["sources"]
    need([b["camera"] for b in blocks] == list(range(n)) and
         all(sum(b[k] for b in blocks) == world[k] > 0 for k in ("vertices", "faces")),
         "incomplete native mesh")
    rel = {5:"tnt5", 10:"tnt" if s=="Truck" else "gof/tnt", 20:"tnt20"}[n]
    inp = root/rel/s/"input.json"
    need(str(inp) == rec["input"], "source path")
    data = load(inp, rec["input_sha256"])
    photos = data["photos"]
    need(data["scene"] == s and data["n_all"] == SCENES[s][0] and
         len(rec["cameras"]) == len(photos) == len({p["sha256"] for p in photos}) == n
         and rec.get("frame_indices", ids) == ids, "source manifest")
    for name, p, c in zip(names, photos, rec["cameras"]):
        need(p["name"] == c["name"] == name and p["sha256"] == c["sha256"]
             and p["K"] == c["native_K"] and p["E"] == c["original_w2c"]
             and p["file"] == "images/"+name, "frame or calibration drift "+name)
        if n == 20:
            sha(inp.parent/p["file"],p["sha256"])
    seal = dict(attempt=str(d), input_sha256=rec["input_sha256"], mesh_sha256=world["sha"],
                complete_sha256=stamp, method=KEY[n], scene=s)
    view = dict(ids=ids, excluded=excluded, frame_names=names, strategy=cfg["strategy"],
                steps=cfg["steps"], fit=cfg["fit"], points=done["points"],
                mesh_sources=len(blocks), calibration=data["convention"],
                calibration_sha256=data["calibration_sha256"], origin=data["calibration_source"])
    return seal, world, photos, view


def read_scores(out, s):
    with (out/"result.csv").open(newline="") as f:
        row, = list(csv.DictReader(f))
    p,r,h = [float(row[k]) for k in ("precision","recall","fscore")]
    raw = np.loadtxt(out/(s+".prf_tau_plotstr.txt"))
    need(all(0 <= a <= 1 for a in (p,r,h)) and p+r > 0 and abs(h-2*p*r/(p+r)) < 1.e-12
         and np.allclose(raw[:4], [p,r,h,SCENES[s][1]], rtol=0., atol=1.e-12), "PRF or tau")
    return p,r,h


def command(work, base, s, out):
    return ["-B","-u",str(work/"tnt_eval/run.py"),"--dataset-dir",str(base),
            "--traj-path",str(base/(s+"_COLMAP_SfM.log")),"--ply-path",str(out/"eval_input.ply"),
            "--out-dir",str(out)]


def score(root, work, s, upstream):
    key = KEY[20]
    base = root/"eval/R182"/s
    sources = list((root/"out/R189"/s).glob("attempt-*/complete.json"))
    need(len(sources)==1, ("require one completed reconstruction",s,sources))
    d = sources[0].parent
    seal, world, photos, view = model(root, s, 20, d, sha(sources[0]))
    mesh = d/MESH
    sha(mesh, world["sha"])
    folder = work/"out"/key/s
    need(folder.resolve()==folder, "destination")
    receipts = sorted(folder.glob("eval-*/receipt.json"))
    if receipts:
        need(len(receipts)==1 and load(receipts[0])["seal"] == seal, "conflicting score")
        print("R189_ALREADY_SCORED",s,receipts[0],sha(receipts[0]),flush=True)
        return
    hashes = truth(base,s)
    diag = align(base, s, view["ids"], photos)
    tr = np.asarray(diag["to_official_colmap"])
    out = folder/("eval-%d"%time.time_ns())
    out.mkdir(parents=True,exist_ok=False)
    print("R189_BEGIN",s,out,"center RMSE (m)",diag["center_m"]["rmse"],view,flush=True)
    save(out/"poses.json", dict(diagnostic=diag,view=view))
    ply = out/"eval_input.ply"
    converted = D.convert(mesh,ply,world,tr)
    args = [sys.executable]+command(work,base,s,out)
    info = dict(method=key,scene=s,tau_m=SCENES[s][1],sources=20,posed=True,mesh=str(mesh),
                seal=seal,view=view,protocol=NOTE,truth_sha256=hashes,
                original_to_official_colmap=tr.tolist(),python=sys.version,
                open3d=getattr(D.o,"__version__","binary"),numpy=np.__version__,argv=args,
                upstream=upstream,converted=converted,alignment_sha256=sha(out/"poses.json"),
                driver_sha256=sha(HERE),helpers=[sha(Path(p.__file__)) for p in (D,U)])
    save(out/"prepared.json",info)
    t = time.monotonic()
    with (out/"run.log").open("xb") as log:
        subprocess.run(args,cwd=str(out),stdout=log,stderr=subprocess.STDOUT,check=True)
    p,r,h = read_scores(out,s)
    sha(mesh,world["sha"])
    sha(ply,converted["sha256"])
    need(code_hashes(work)==upstream,"scorer changed")
    info.update(precision=p,recall=r,f1=h,result_sha256=sha(out/"result.csv"),
                log_sha256=sha(out/"run.log"),score_seconds=time.monotonic()-t)
    save(out/"receipt.json",info)
    ply.unlink()
    print("R189_SCORE",s,p,r,h,out/"receipt.json",sha(out/"receipt.json"),flush=True)


def collect(root, work, s, n, upstream, hashes, records):
    receipt = records[0]
    obj, out, base = load(receipt), receipt.parent, root/"eval/R182"/s
    # Never select by F1. Multiple scores may be retained only if they score
    # the same sealed model with identical inputs; first receipt is the primary.
    if len(records)>1:
        for path in records[1:]:
            repeat = load(path)
            need(all(repeat[k]==obj[k] for k in ("seal","upstream","truth_sha256","tau_m")),
                 "ambiguous model or scorer "+s+" "+str(n))
    prep = load(out/"prepared.json")
    need(all(obj[k]==v for k,v in prep.items()) and set(obj)==set(prep)|set(PRF)|
         {"result_sha256","log_sha256","score_seconds"}, "prepared receipt drift")
    need(obj["scene"]==s and obj["method"]==KEY[n] and obj["tau_m"]==SCENES[s][1]
         and obj.get("sources",n)==n and obj.get("posed",True) is True
         and all(obj["truth_sha256"][k]==v for k,v in hashes.items())
         and all(obj["upstream"][k]==upstream[k] for k in U.PINS)
         and obj["argv"][1:]==command(work,base,s,out), "protocol mismatch")
    d = Path(obj["seal"]["attempt"])
    seal,world,photos,view = model(root,s,n,d,obj["seal"]["complete_sha256"])
    need(all(obj["seal"][k]==seal[k] for k in
         ("attempt","input_sha256","mesh_sha256","complete_sha256"))
         and obj["mesh"]==str(d/MESH) and obj["converted"]["roundtrip_max_error"]==0.
         and all(obj["converted"][k]==world[k] for k in ("vertices","faces")), "source seal")
    diag = align(base,s,view["ids"],photos)
    need(np.allclose(diag["to_official_colmap"],obj["original_to_official_colmap"],
                     atol=1.e-9,rtol=1.e-9), "coordinate frame mismatch")
    if n==10:
        src = Path(obj["source"])
        need(base in src.parents and src.resolve()==src,"R182 evidence path")
        align_record = load(src/"alignment.json",obj["alignment_sha256"])
        need(align_record["aligned"] and all(align_record["gates"].values())
             and [b["nearest_joint"] for b in align_record["frame_details"]]==view["ids"], "frame identity")
    else:
        pose = load(out/"poses.json",obj["alignment_sha256"])
        need((pose["ids"]==view["ids"] if n==5 else pose["view"]==view==obj["view"]), "frame list")
    sha(out/"result.csv",obj["result_sha256"])
    sha(out/"run.log",obj["log_sha256"])
    p,r,h = read_scores(out,s)
    need((p,r,h)==tuple(obj[k] for k in PRF), "metric mismatch")
    row = dict(scene=s,views=n,tau_mm=1000*SCENES[s][1],precision=p,recall=r,f1=h,
               strategy=view["strategy"],steps=view["steps"],points=view["points"],
               faces=world["faces"],center_rmse_m=diag["center_m"]["rmse"],
               receipt=str(receipt),receipt_sha256=sha(receipt))
    audit = dict(scene=s,views=n,seal=seal,view=view,
                 raw_score_sha256=obj["result_sha256"],alignment_sha256=obj["alignment_sha256"],
                 plot_sha256=sha(out/(s+".prf_tau_plotstr.txt")),
                 scoring_driver=obj["driver_sha256"],additional_receipts=[str(p) for p in records[1:]])
    env = {k:obj[k] for k in ("python","numpy","open3d")}
    return row,audit,env,photos


def summarize(rows):
    groups = {(r["views"],r["scene"]):r for r in rows}
    need(len(groups)==len(rows),"duplicate scores")
    missing = [(n,s) for n in KEY for s in SCENES if (n,s) not in groups]
    means, changes = {}, {}
    for n in KEY:
        if all((n,s) in groups for s in SCENES):
            means[n] = {k:mean(groups[n,s][k] for s in SCENES) for k in PRF}
    for a,b in ((5,10),(10,20),(5,20)):
        if a in means and b in means:
            delta = {s:100*(groups[b,s]["f1"]-groups[a,s]["f1"]) for s in SCENES}
            changes["%d_minus_%d"%(b,a)] = dict(by_scene_f1_pp=delta,mean_f1_pp=mean(delta.values()),
                    wins=sum(v>0 for v in delta.values()))
    return means,changes,missing


def pct(row):
    return "/".join("%.6f"%(100*row[k]) for k in PRF)


def table(root,work,upstream,partial):
    rows, audits, check, env = [], [], {}, None
    for s in SCENES:
        base = root/"eval/R182"/s
        hashes = check[s] = truth(base,s)
        seen, calibrations = {}, {}
        for n,key in KEY.items():
            records = sorted((work/"out"/key/s).glob("eval-*/receipt.json"))
            if not records:
                continue
            row,audit,software,photos = collect(root,work,s,n,upstream,hashes,records)
            need(env is None or env==software, "scoring environment drift")
            env = software
            for p in photos:
                item = [p["sha256"],p["K"],p["E"]]
                need(seen.setdefault(p["name"],item)==item,"overlap mismatch: "+s+" "+p["name"])
            meta = audit["view"]
            sig = [meta["origin"],meta["calibration_sha256"]]
            need(calibrations.setdefault(s,sig)==sig,"camera source drift "+s)
            rows.append(row)
            audits.append(audit)
            print("R189_ROW",s,n,row["tau_mm"],"mm P/R/F1 %",pct(row),row["strategy"],flush=True)
    means, changes, missing = summarize(rows)
    need(rows and (partial or not missing), ("incomplete, use table --partial",missing))
    for n,result in means.items():
        print("R189_MEAN",n,"4/4 P/R/F1 %",pct(result),flush=True)
    for k,d in changes.items():
        print("R189_DELTA",k,"F1 pp %.6f"%d["mean_f1_pp"],"wins",d["wins"],flush=True)
    out = work/"tables189"/("snapshot-%d"%time.time_ns())
    need(out.resolve()==out,"snapshot path")
    out.mkdir(parents=True,exist_ok=False)
    files = {}
    for name,entries in (("metrics", rows), ("means",[dict(views=n,scenes=4,**v) for n,v in means.items()])):
        if entries:
            dst = out/(name+".csv")
            with dst.open("x",newline="") as f:
                w = csv.DictWriter(f,fieldnames=list(entries[0]))
                w.writeheader()
                w.writerows(entries)
            files[dst.name] = sha(dst)
    save(out/"summary.json",dict(rows=rows,means=means,paired=changes,missing=missing,protocol=NOTE,
         units="PRF fractions in CSV and JSON; percentage points for paired F1 changes"))
    files["summary.json"] = sha(out/"summary.json")
    save(out/"receipt.json",dict(files=files,partial=bool(missing),verified=audits,script=sha(HERE),
         upstream=upstream,environment=env,truth=check))
    print("R189_TABLE",out,sha(out/"receipt.json"),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("targets",choices=list(SCENES)+["table"],nargs="+")
    ap.add_argument("--partial",action="store_true",help="table only; no means for incomplete counts")
    args = ap.parse_args()
    root = Path(os.environ["R"])
    need(root==ROOT==root.resolve() and root in HERE.parents and HERE.resolve()==HERE, "workspace")
    work = root/"protocol183"
    hashes = code_hashes(work)
    if args.targets==["table"]:
        table(root,work,hashes,args.partial)
    else:
        need("table" not in args.targets and not args.partial and
             len(set(args.targets))==len(args.targets), "scene names or table [--partial]")
        for s in args.targets:
            score(root,work,s,hashes)


if __name__=="__main__":
    main()
