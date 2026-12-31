"""Read sealed T&T evaluations, publish a new table, never change existing files.

R=... python -Bu r182_table.py [--methods Pile MAtCha FatesGS]
Optional --log SCORE_LOG (repeatable) or --pin ORIGINAL_RESULT_SHA256 ties
each accepted result to an independently copied R182_SCORE console digest.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

SERVERS = (Path("/UNICOMFS/sysu_xdliang_5/VRLab"),
           Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab"))
METHODS = {"Pile": ("R182", "Pile/surface_world.ply"),
           "MAtCha": ("R182-MAtCha", "mesh/tetra_mesh_binary_search_7.ply"),
           "FatesGS": ("R182-FatesGS", "mesh/surface_world.ply")}
SCENES = {"Truck": (251,.005), "Caterpillar": (383,.005), "Barn": (410,.010), "Ignatius": (263,.003)}
PAPER = {"DP-GS": .173, "MAtCha": .156, "FatesGS": .025}
REFERENCE = "https://arxiv.org/html/2607.03765v1#S4.T2"
GT = "/datasets/ZipW/Training_TNT/resolve/97fdca8e52b9543c229b8053eda4b738a995cb39/trainingdata.zip"
EVALUATORS = {"98dd715f8df123b0cfeee894e4eae9483950bd791ce80d37935e98532b450511",
              "861e05d7b06b1ab973c0d054b09c82845b89589f526b740cd6a0a51270a5f60f"}
TRUTH = {"5ec469477cc3fae72f4e51e097247d91be47aa05afed9e62fda8c9050d2f966b",
         "6e9151c4004c94ea6569a54817eceec932a15c700bd3f95ad4b33e4be4dd425e",
         "f31da742507749230c566be0f0a0de06154e1270a76ede5a8296ed6e5ea6c016"}
HASH = re.compile("[0-9a-f]{64}")
CACHE = {}


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(root, p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p, expected=None):
    need(p.is_file() and p.resolve()==p, p)
    before = p.stat()
    key = (p,before.st_ino,before.st_mtime_ns,before.st_size)
    if key not in CACHE:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda:f.read(4<<20),b""):
                h.update(block)
        after = p.stat()
        need(key==(p,after.st_ino,after.st_mtime_ns,after.st_size),"file changed during read")
        CACHE[key]=h.hexdigest()
    need(expected is None or CACHE[key]==expected,"SHA mismatch "+str(p))
    return CACHE[key]


def read(p,h=None):
    sha(p,h)
    def unique(items):
        x=dict(items)
        need(len(x)==len(items),"duplicate key")
        return x
    return json.loads(p.read_bytes(),object_pairs_hook=unique)


def inputs(r,d,m,s,done,seal):
    rec=read(d/"inputs.json",done["files"]["inputs.json"])
    p=Path(rec["input"])
    source="nvs-bench" if s=="Truck" else "GOF"
    expected=r/("tnt" if s=="Truck" else "gof/tnt")/s/"input.json"
    need(p==expected and rec["input_sha256"]==seal["input_sha256"],"wrong source family or digest")
    data=read(p,seal["input_sha256"])
    count,_=SCENES[s]
    names=[f"{i+1:06d}.jpg" for i in range(0,count,count//9)]
    need(data["scene"]==rec["scene"]==s and data["convention"]=="colmap"
         and data["extrinsic"]=="world_to_camera" and data["n_all"]==count and
         len(data["photos"])==len(rec["cameras"])==10 and
         [a["name"] for a in data["photos"]]==names,"wrong image set or pose convention")
    if s=="Truck":
        need(data["calibration_source"]=="nvs-bench" and
             data["source_revision"]=="f5c9529539ab3e93dc33362f84034c6704bd7256","Truck revision")
    else:
        need(data["calibration_source"]=="ZehaoYu/gaussian-opacity-fields@0c977df91a2cf3a456ee4e84036893a9fd9979aa",
             "GOF revision")
    for key in ("sparse/0/cameras.bin","sparse/0/images.bin"):
        sha(p.parent/key,data["calibration_sha256"][key])
    for a,b in zip(data["photos"],rec["cameras"]):
        need(a["name"]==b["name"] and a["file"]=="images/"+a["name"] and
             a["E"]==b["original_w2c"] and a["K"]==b["native_K" if m=="Pile" else "original_K"]
             and a["sha256"]==b["sha256"] and a["height"]==b["height"] and a["width"]==b["width"],
             "camera, intrinsics or photograph mismatch")
        sha(safe(p.parent,p.parent/a["file"]),a["sha256"])
    cfg=done["config"]
    if m=="Pile":
        strategy="nearest-cycle" if s=="Truck" else "source-overlap-nearest-2"
        need(rec["selection"]["strategy"]==cfg["strategy"]==strategy and cfg["optics"]=="Pile"
             and cfg["steps"]==600 and cfg["fit"]==[48,24] and cfg["windows"]==[7,5]
             and cfg["fraction"]==.7 and cfg["size"]==[504,672] and cfg["seed"]==601
             and done["points"]==3386880,"unexpected Pile branch")
        if s!="Truck":
            q=read(d/"graph_quality.json",done["files"]["graph_quality.json"])
            need(q["strategy"]==strategy and q["original_failure"] and len(q["sources"])==10,
                 "unexplained graph fallback")
    else:
        need(cfg["method"]==m and cfg["input_sha256"]==rec["input_sha256"],"baseline identity")
        if m=="MAtCha":
            need(cfg["posed"] and cfg["refinement_steps"]==7000,"MAtCha branch")
            strategy="posed-7000"
        else:
            need(cfg["iterations"]==15000 and cfg["resolution"]==2 and not cfg["mask"],"FatesGS branch")
            strategy="bounded-15000-post"
    return source,strategy


def check(r,p,method,scene,pins):
    safe(r,p)
    base=r/"eval/R182"/scene
    out=p.parent
    h=sha(p)
    if pins:
        need(h in pins,"unmatched R182_SCORE digest")
    result=read(p,h)
    seal,align,truth=[read(out/n) for n in ("seal.json","alignment.json","truth.json")]
    d=Path(seal["attempt"])
    key,rel=METHODS[method]
    need(d.parent==r/"out"/key/scene and d.resolve()==d and d.name==out.parent.name and
         re.fullmatch(r"attempt-\d+",d.name) and re.fullmatch(r"eval-\d+",out.name),"attempt path")
    legacy=out.parent.parent==base
    if legacy:
        need((method,scene)==("Pile","Truck") and seal["evaluator_sha256"] in TRUTH,"legacy protocol")
    else:
        code=set(seal["code"].values())
        need(out.parent.parent==base/method and seal["method"]==result["method"]==method and
             seal["scene"]==scene and bool(code&EVALUATORS) and bool(code&TRUTH)
             and result["input_sha256"]==seal["input_sha256"],"unknown evaluator or method")
    need(seal["source"]==GT and result["scene"]==scene,"GT release or scene")
    done=read(d/"complete.json",seal["complete_sha256"])
    world,cfg=done["world"],done["config"]
    need(cfg["scene"]==scene and cfg["N"]==world["sources"]==10 and
         sha(d/rel)==world["sha"]==seal["mesh_sha256"]==done["files"][rel] and
         0<result["source_vertices"]<=world["vertices"] and world["faces"]>0,"mesh or scene mismatch")
    family,strategy=inputs(r,d,method,scene,done,seal)
    count,tau=SCENES[scene]
    need(align["aligned"] and all(align["gates"].values()) and len(align["gates"])==7 and
         align["original_to_gt"]==result["initial"] and
         [i["nearest_joint"] for i in align["frame_details"]]==list(range(0,count,count//9)),
         "camera alignment")
    gt=truth["sha256"]
    expected={scene+t for t in (".json",".ply","_COLMAP_SfM.log","_trans.txt","_mapping_reference.txt")}
    need(set(gt)==expected,"reference files")
    for n in expected:
        sha(base/n,gt[n])
    for name,val in (("tail.range",align["metadata_sha256"]),("laser.range",truth["range_sha256"])):
        if (base/name).exists():
            sha(base/name,val)
    need(result["tau_m"]==tau and result["voxel_m"]==tau/2 and
         len(result["registrations"])==3,"threshold or alignment stages")
    for stage,voxel,k in zip(result["registrations"],(tau,tau/2,None),(80,20,2)):
        need(stage["voxel_m"]==voxel and stage["cutoff_m"]==k*tau and 0<stage["fitness"]<=1 and
             all(math.isfinite(x) for row in stage["transform"] for x in row),"ICP mismatch")
    a,b,f=(result[k] for k in ("precision","recall","f1"))
    for val,num in [(a,result["evaluated_source"]),(b,result["evaluated_target"])]:
        need(0<=val<=1 and type(num) is int and num>0 and val==round(val*num)/num,"non-integral hit count")
    need(f==(2*a*b/(a+b) if a+b else 0.),"F1 mismatch")
    return dict(method=method,scene=scene,source=family,branch=strategy,tau_mm=tau*1000,
                precision=a,recall=b,f1=f,open3d=result["open3d"],input_sha256=seal["input_sha256"],
                complete_sha256=seal["complete_sha256"],mesh_sha256=world["sha"],
                truth_sha256=gt[scene+".ply"],result_sha256=h,external_result_pin=bool(pins),
                result=str(p),seal_sha256=sha(out/"seal.json"),alignment_sha256=sha(out/"alignment.json"),
                truth_receipt_sha256=sha(out/"truth.json"))


def aggregate(methods,rows):
    table=[]
    for m in methods:
        present=[x for x in rows if x["method"]==m]
        by={x["scene"]:x["f1"] for x in present}
        need(len(by)==len(present) and set(by)<=set(SCENES),"duplicate scene")
        missing=[s for s in SCENES if s not in by]
        row=dict(method=m,scenes=by,missing=missing)
        if not missing:
            avg=math.fsum(by.values())/4
            row["macro_f1"]=avg
            row["paper_comparisons"]={k:dict(reference=v,delta_pp=100*(avg-v),
                relative_pct=100*(avg-v)/v) for k,v in PAPER.items()}
        table.append(row)
    return table


def markdown(rows):
    head=["| Method | "+" | ".join(SCENES)+" | Verified | Four-scene F1 |",
          "|---|"+"---:|"*6]
    for x in rows:
        cells=[f"{x['scenes'][s]:.6f}" if s in x["scenes"] else "—" for s in SCENES]
        mean=f"{x['macro_f1']:.6f}" if "macro_f1" in x else "—"
        head.append("| "+x["method"]+" | "+" | ".join(cells)+f" | {len(x['scenes'])}/4 | {mean} |")
    full=[x for x in rows if "macro_f1" in x]
    if full:
        head.extend(["",f"External references from [DP-GS Table 2]({REFERENCE}), ten views, MASt3R initialization.",
                     "The local methods use their own initialization and a ten-camera similarity fit.",
                     "Each local mean weights the four scenes equally. Paper values are rounded.",
                     "", "| Local method | Paper method | Paper F1 | Difference (pp) | Relative (%) |",
                     "|---|---|---:|---:|---:|"])
        for x in full:
            for name,v in x["paper_comparisons"].items():
                head.append(f"| {x['method']} | {name} | {v['reference']:.3f} | {v['delta_pp']:+.3f} | {v['relative_pct']:+.2f} |")
    return "\n".join(head)+"\n"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    ap.add_argument("--log",action="append",default=[],type=Path)
    ap.add_argument("--pin",action="append",default=[])
    a=ap.parse_args()
    r=Path(os.environ["R"])
    need(r.resolve(strict=True)==r and (any(x in r.parents for x in SERVERS)
         or (os.name=="nt" and r.drive.upper()=="D:")),"workspace")
    need(len(set(a.methods))==len(a.methods),"duplicate method")
    pins=set(a.pin)
    for path in a.log:
        with safe(r,path).open(errors="replace") as log:
            for line in log:
                if "R182_SCORE " in line:
                    pins.update(re.findall(r"result\.json\s+([0-9a-f]{64})\b",line))
    need(all(HASH.fullmatch(h) for h in pins) and (not a.log or pins),"bad result pin or empty log")
    records=[]
    rejected=[]
    for m in a.methods:
        for scene in SCENES:
            root=r/"eval/R182"/scene
            paths=list((root/m).glob("attempt-*/eval-*/result.json"))
            if (m,scene)==("Pile","Truck"):
                paths+=list(root.glob("attempt-*/eval-*/result.json"))
            valid=[]
            for p in sorted(paths):
                try:
                    valid.append(check(r,p,m,scene,pins))
                except (ValueError,OSError,KeyError,TypeError,IndexError,OverflowError) as exc:
                    rejected.append(dict(path=str(p),reason=str(exc)))
            if len({(x["complete_sha256"],x["result_sha256"]) for x in valid})>1:
                rejected.append(dict(path=str(root/m),reason="conflicting results, supply preselected --pin or --log"))
            elif valid:
                records.append(valid[0])
    for s in SCENES:
        sample=[x for x in records if x["scene"]==s]
        for key in ("input_sha256","truth_sha256"):
            need(len({x[key] for x in sample})<=1,"inconsistent "+key+" for "+s)
    rows=aggregate(a.methods,records)
    report=dict(scans=list(SCENES),views=10,rows=rows,evidence=records,rejected=rejected,
                script_sha256=sha(Path(__file__).absolute()),external_result_pins=sorted(pins),
                aggregation="equal arithmetic mean of four unrounded scene F1 values")
    if any("macro_f1" in x for x in rows):
        report["external_reference"]=REFERENCE
    txt=markdown(rows)
    folder=safe(r,r/"out/R182-tables"/f"table-{time.time_ns()}")
    folder.mkdir(parents=True)
    with (folder/"report.json").open("x",encoding="utf8") as fp:
        json.dump(report,fp,indent=2,allow_nan=False)
    with (folder/"table.md").open("x",encoding="utf8") as fp:
        fp.write(txt)
    with (folder/"scores.csv").open("x",encoding="utf8",newline="") as fp:
        wr=csv.DictWriter(fp,fieldnames=list(records[0]) if records else ["method","scene","f1"])
        wr.writeheader()
        wr.writerows(records)
    with (folder/"manifest.json").open("x") as fp:
        json.dump({n:sha(folder/n) for n in ("report.json","table.md","scores.csv")},fp,indent=2)
    print(txt)
    for q in rejected:
        print("R182_OMITTED",q["path"],q["reason"])
    print("R182_TABLE",folder,sha(folder/"manifest.json"),"external_pins",len(pins),flush=True)


if __name__=="__main__":
    main()
