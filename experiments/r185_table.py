"""R185 T&T: verify and tabulate three five-camera runs with the scoring environment.

  "$R/protocol183/env/bin/python" -Bu "$R/r185_table.py" --partial
  "$R/protocol183/env/bin/python" -Bu "$R/r185_table.py" --method Pile
  "$R/protocol183/env/bin/python" -Bu "$R/r185_table.py" --methods Pile MAtCha
  "$R/protocol183/env/bin/python" -Bu "$R/r185_table.py"

No extra log argument. Only completed, unambiguous evaluation receipts are
eligible. Missing scores never become zero. Each method needs all four scenes
for a mean. Only Pile and MAtCha (posed) are paired for method differences.
"""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
import r183_dpgs as D
import r185_eval_unposed as U
from r183_dpgs import load, need, save, sha

SCENES = {"Truck": (251, .005), "Caterpillar": (383, .005),
          "Barn": (410, .010), "Ignatius": (263, .003)}
METHODS = ("Pile", "MAtCha", "Unposed")
METRICS = ("precision", "recall", "f1")
MATCHA = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
HERE = Path(__file__).absolute()


def scoring_code(root):
    work = root/"protocol183"
    code = work/"tnt_eval"
    need(D.SCENES == SCENES and len(U.PINS) == 7, "scorer constants")
    hashes = {f.name:sha(f) for f in sorted(code.glob("*.py"))}
    for name, pin in U.PINS.items():
        b = (code/name).read_bytes()
        need(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest() == pin, name)
    return dict(upstream=hashes, converter=sha(Path(D.__file__)),
                unposed=sha(Path(U.__file__)), posed=sha(root/"r185_score.py"))


def reference(root, s):
    base = root/"eval/R182"/s
    count, tau = SCENES[s]
    ids = [i*(count//4) for i in range(5)]
    names = ["%06d.jpg"%(i+1) for i in ids]
    inp = root/"tnt5"/s/"input.json"
    digest = sha(inp)
    data = load(inp,digest)
    photos = data["photos"]
    need(data["scene"] == s and data["n_all"] == count and data["convention"] == "colmap"
         and data["extrinsic"] == "world_to_camera" and [p["name"] for p in photos] == names
         and len({p["sha256"] for p in photos}) == 5, "invalid input "+s)
    for photo in photos:
        need(photo["file"] == "images/"+photo["name"], "RGB path")
        sha(inp.parent/photo["file"], photo["sha256"])
    _, truth = U.get_truth(base,s)
    for k,h in truth.items():
        sha(base/k,h)
    traj = base/(s+"_COLMAP_SfM.log")
    ref = U.track(traj,count,ids)
    metric = np.loadtxt(base/(s+"_trans.txt"))[:3,:3]
    known = U.validate(np.linalg.inv(np.asarray([p["E"] for p in photos],dtype=float)))
    given = U.diagnostic(known,ref,metric)["to_official_colmap"]
    return dict(base=base,traj=traj,truth=truth,inp=inp,digest=digest,photos=photos,ids=ids,
                names=names,s=s,tau=tau,ref=ref,metric=metric,known=known,given=given)


def check_transform(tr, expected):
    a = np.asarray(tr,dtype=float)
    need(a.shape==(4,4) and np.isfinite(a).all() and np.linalg.det(a[:3,:3])>0
         and np.allclose(a,expected,atol=1.e-10,rtol=1.e-10),"five-center transform")


def source(root,m,c,obj,poses):
    s = c["s"]
    key = "R185-"+m
    seal = obj["seal"]
    models = list((root/"out"/key/s).glob("attempt-*/complete.json"))
    need(len(models)==1, "missing or ambiguous model "+key+" "+s)
    d = models[0].parent
    need(d.resolve()==d and str(d)==seal["attempt"] and seal["method"]==key
         and seal["scene"]==s and seal["input_sha256"]==c["digest"],"source seal")
    done = load(d/"complete.json",seal["complete_sha256"])
    files,world,cfg = [done[k] for k in ("files","world","config")]
    inp = load(d/"inputs.json",files["inputs.json"])
    need(cfg["scene"]==inp["scene"]==s and cfg["N"]==cfg["sources"]==world["sources"]==5
         and inp["input"]==str(c["inp"]) and inp["input_sha256"]==c["digest"],"source identity")
    rel = D.METHODS["Pile" if m=="Pile" else "MAtCha"][1]
    cvt = obj["converted"]
    need(obj["mesh"]==str(d/rel) and sha(d/rel,files[rel])==world["sha"]==seal["mesh_sha256"]
         and cvt["roundtrip_max_error"]==0. and all(cvt[k]==world[k]>0 for k in ("vertices","faces")),
         "mesh readback")
    posed = m!="Unposed"
    if posed:
        need(len(inp["cameras"])==5 and poses["ids"]==c["ids"],"five fixed indices")
        for p,q in zip(c["photos"],inp["cameras"]):
            need(p["name"]==q["name"] and p["sha256"]==q["sha256"] and p["E"]==q["original_w2c"]
                 and p["K"]==q["native_K" if m=="Pile" else "original_K"],"input calibration")
        check_transform(poses["diagnostic"]["to_official_colmap"],c["given"])
        check_transform(obj["original_to_official_colmap"],c["given"])
    zero = False
    png = None
    if m=="Pile":
        need(cfg["strategy"]=="nearest" and cfg["steps"]==300 and cfg["fit"]==[48,24]
             and cfg["slot_names"]==c["names"] and inp["frame_indices"]==c["ids"]
             and done["points"]==5*504*672 and done["motion"]["parameters"]==5040
             and [p["camera"] for p in done["proof"]["mesh"]["sources"]]==list(range(5)),
             "Pile all-source build")
        graph = load(d/"graph.json",files["graph.json"])
        need(graph["source"]==list(range(5)) and graph["names"]==c["names"]
             and graph["counts"]["directed"]==10 and graph["strategy"]=="nearest","Pile graph")
        build = done["release"]["driver"]
    else:
        for k in ("config.json","sfm.json","sfm/cameras.json","align.json","refine.json","mesh.json","upstream.json"):
            sha(d/k,files[k])
        need(cfg==load(d/"config.json") and cfg["method"]=="MAtCha" and cfg["posed"] is posed
             and inp["input_calibration"] is posed and inp["input_points"]==inp["input_tracks"]==0
             and cfg["refinement_steps"]==7000 and cfg["interpolate_views"]
             and cfg["frame_names"]==c["names"] and load(d/"upstream.json")["commit"]==MATCHA,
             "MAtCha reconstruction")
        zero = done.get("zero_compat",False)
        need(zero == any(k.endswith("/zero.json") for k in files),"compatibility patch receipt")
        build = cfg["driver"]
        prefix = "images/" if posed else ""
        png = [sha(d/"source"/(prefix+n),inp["source"][prefix+n]) for n in U.NAMES]
        cam = U.pose_file(d,files,estimated=not posed)
        if posed:
            need(np.max(np.abs(cam-c["known"]))<1.e-3,"calibrated MAtCha camera drift")
        else:
            U.verify_source(root,d,s,SCENES[s][0],c["names"])
            need(obj["poses"]==poses and poses["log_indices"]==c["ids"]
                 and poses["original_files"]==c["names"] and poses["truth_sha256"]==c["truth"]
                 and poses["input_sha256"]==c["digest"] and poses["cameras_sha256"]==files["sfm/cameras.json"]
                 and obj["zero_compat"]==zero and obj["reconstruction_commit"]==MATCHA,"unposed metadata")
            check_transform(poses["manifest_calibration_only"]["to_official_colmap"],c["given"])
            tr = U.diagnostic(cam,c["ref"],c["metric"])["to_official_colmap"]
            check_transform(poses["unposed"]["to_official_colmap"],tr)
            check_transform(obj["original_to_official_colmap"],tr)
    return build,zero,png


def scores(out,obj,s,tau):
    sha(out/"result.csv",obj["result_sha256"])
    sha(out/"run.log",obj["log_sha256"])
    with (out/"result.csv").open(newline="") as f:
        raw, = list(csv.DictReader(f))
    p,r,h = [float(raw[k]) for k in ("precision","recall","fscore")]
    plot = out/(s+".prf_tau_plotstr.txt")
    pin = sha(plot)
    values = np.loadtxt(plot)
    need([p,r,h]==[obj[k] for k in METRICS] and all(0<=a<=1 for a in (p,r,h))
         and p+r>0 and abs(h-2*p*r/(p+r))<1.e-12
         and np.allclose(values[:4],[p,r,h,tau],atol=1.e-12,rtol=0.),"inconsistent PRF or threshold")
    return p,r,h,pin


def collect(root,m,c,code,receipt):
    work = root/"protocol183"
    s,tau = c["s"],c["tau"]
    out = receipt.parent
    pin = sha(receipt)
    obj = load(receipt,pin)
    prep = load(out/"prepared.json")
    need(set(obj)==set(prep)|{"precision","recall","f1","result_sha256","log_sha256","score_seconds"}
         and all(obj[k]==v for k,v in prep.items()),"prepared result mismatch")
    posed = m!="Unposed"
    need(obj["method"]=="R185-"+m and obj["scene"]==s and obj["tau_m"]==tau
         and obj["sources"]==5 and obj["posed"] is posed and obj["truth_sha256"]==c["truth"]
         and obj["upstream"]==code["upstream"],"scoring provenance")
    need(obj["argv"][1:]==["-B","-u",str(work/"tnt_eval/run.py"),"--dataset-dir",str(c["base"]),
         "--traj-path",str(c["traj"]),"--ply-path",str(out/"eval_input.ply"),"--out-dir",str(out)],
         "scoring command")
    if posed:
        need(obj["driver_sha256"]==code["posed"] and obj["helpers"]==[code["converter"],code["unposed"]],
             "posed scoring code")
    else:
        need(obj["driver_sha256"]==code["unposed"] and obj["converter_sha256"]==code["converter"],
             "unposed scoring code")
    poses = load(out/"poses.json",obj["alignment_sha256"])
    build,zero,png = source(root,m,c,obj,poses)
    p,r,h,plot = scores(out,obj,s,tau)
    row = dict(method=m,scene=s,mm=tau*1000,posed=posed,source_count=5,
               precision=p,recall=r,f1=h,zero_compat=zero,
               frames=" ".join(c["names"]),input_sha256=c["digest"],
               mesh_sha256=obj["seal"]["mesh_sha256"],receipt=str(receipt),receipt_sha256=pin)
    audit = dict(method=m,scene=s,build=build,zero_compat=zero,seal=obj["seal"],
                 result=obj["result_sha256"],log=obj["log_sha256"],plot=plot,
                 prepared=sha(out/"prepared.json"),poses=obj["alignment_sha256"],png=png,
                 transform=obj["original_to_official_colmap"],given_transform=c["given"],
                 truth=c["truth"],receipt=str(receipt),receipt_sha256=pin)
    software = {k:obj[k] for k in ("python","numpy","open3d")}
    return row,audit,software


def summarize(rows,methods):
    complete,missing = {},{}
    for m in methods:
        picked = [r for r in rows if r["method"]==m]
        by_scene = {r["scene"]:r for r in picked}
        need(len(picked)==len(by_scene) and set(by_scene)<=set(SCENES),"duplicate or extra scene")
        pending = [s for s in SCENES if s not in by_scene]
        if pending:
            missing[m] = pending
            print("PENDING185",m,len(picked),"/4","missing",*pending,flush=True)
        else:
            complete[m] = {k:mean(by_scene[s][k] for s in SCENES) for k in METRICS}
    return complete,missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods","--method",nargs="+",choices=METHODS,default=list(METHODS))
    parser.add_argument("--partial",action="store_true",help="archive available rows; only complete methods get means")
    a = parser.parse_args()
    need(len(a.methods)==len(set(a.methods)),"repeated method")
    root = Path(os.environ["R"])
    need(root==D.ROOTS[0]/"final-31184330" and root.resolve()==root and HERE.parent==root,
         "A100 workspace")
    work = root/"protocol183"
    code = scoring_code(root)
    rows,audits,software,builds = [],[],None,{}
    for s in SCENES:
        c,paired,png = None,None,None
        for m in a.methods:
            found = sorted((work/"out"/("R185-"+m)/s).glob("eval-*/receipt.json"))
            if not found:
                continue
            need(len(found)==1,"ambiguous evaluation "+m+" "+s)
            c = c or reference(root,s)
            row,audit,env = collect(root,m,c,code,found[0])
            need(software is None or software==env,"scoring environment mismatch")
            software = env
            driver = "Pile" if m=="Pile" else "MAtCha"
            need(builds.setdefault(driver,audit["build"])==audit["build"],"reconstruction driver changed")
            if m!="Unposed":
                if paired is not None:
                    check_transform(audit["transform"],paired)
                paired = audit["transform"]
            if m!="Pile":
                need(png is None or png==audit["png"],"MAtCha source PNGs differ across pose settings")
                png = audit["png"]
            rows.append(row)
            audits.append(audit)
            print("SCENE185",m,s,row["mm"],"mm","P R F1 (%)",
                  *["%.7f"%(100*row[k]) for k in METRICS],"zero_compat",row["zero_compat"],flush=True)
    complete,missing = summarize(rows,a.methods)
    need(a.partial or not missing,"incomplete selection, use --partial to record available scenes")
    paired = {}
    for m,values in complete.items():
        print("MEAN185",m,"4/4","P R F1 (%)",*["%.7f"%(100*values[k]) for k in METRICS],flush=True)
    if "Pile" in complete and "MAtCha" in complete:
        scores_by_scene = {(r["method"],r["scene"]):r["f1"] for r in rows}
        delta = {s:100*(scores_by_scene["Pile",s]-scores_by_scene["MAtCha",s]) for s in SCENES}
        paired = dict(by_scene_pp=delta,mean_pp=mean(delta.values()),wins=sum(d>0 for d in delta.values()))
        print("PILE_MINUS_MATCHA_PP",paired,flush=True)
    out = work/"tables185"/("snapshot-%d"%time.time_ns())
    need(out.resolve()==out,"snapshot path")
    out.mkdir(parents=True,exist_ok=False)
    files = {}
    if rows:
        with (out/"metrics.csv").open("x",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        files["metrics.csv"] = sha(out/"metrics.csv")
    save(out/"summary.json",dict(methods=a.methods,means=complete,missing=missing,rows=rows,
         units="fractions; arithmetic mean per metric over four scenes; Pile minus posed MAtCha in pp",
         paired=paired,scope="Unposed receives the same RGB without calibration. Separate diagnostics only."))
    files["summary.json"] = sha(out/"summary.json")
    save(out/"receipt.json",dict(methods=a.methods,partial=bool(missing),files=files,verified=audits,
         code=code,scorer_environment=software,script=sha(HERE),scene_counts_and_tau_m=SCENES,
         reconstruction_drivers=builds))
    print("TABLE185",out,sha(out/"receipt.json"),flush=True)


if __name__=="__main__":
    main()
