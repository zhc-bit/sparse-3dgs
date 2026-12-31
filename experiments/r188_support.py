"""R188. Reuse independently checked reverse sweeps only on unmeasured,
nonconflicting pixels. All 5/10 inputs reconstruct, optimize and extract meshes.
Run in final-31184330 with the original R185/R182 training environment:
  python -Bu r188_support.py diagnose
  python -Bu r188_support.py run 10 Ignatius
Use the identical protocol183 Python 3.7 environment for separate scoring:
  python -Bu r188_support.py score 10 Ignatius
A and B share depth, matches, motion and both complete sweep banks. A is the
original directed voter set. B only fills empty, nonconflicting pixels using
the already computed bidirectional closure. Neither reconstruction reads GT.
"""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

V = Path("/UNICOMFS/sysu_xdliang_5/VRLab")
SCENES = ("Truck", "Caterpillar", "Barn", "Ignatius")
HERE = Path(__file__).absolute()


def need(ok, what):
    if not ok:
        raise ValueError(str(what))


def safe(p):
    need(p.is_absolute() and V in p.parents and p.resolve() == p, p)
    return p


def sha(p, expected=None):
    h = hashlib.sha256()
    with safe(p).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    value = h.hexdigest()
    need(expected is None or expected == value, ("changed", p))
    return value


def read(p, expected=None):
    sha(p, expected)
    return json.loads(p.read_bytes())


def save(p, x):
    safe(p).parent.mkdir(parents=True, exist_ok=True)
    with p.open("x") as f:
        json.dump(x, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def tag(n):
    return "R188-Pile%d" % n


def reference(root, n, scene):
    key = "R185-Pile" if n == 5 else "R182"
    src = safe(root/"out"/key/scene)
    paths = sorted(src.glob("attempt-*/complete.json"))
    if n == 10:
        records = sorted((root/"protocol183/out/Pile"/scene).glob("eval-*/receipt.json"))
        seals = {(v["attempt"], v["complete_sha256"]) for v in (read(q)["seal"] for q in records)}
        need(len(seals) == 1, "ambiguous official Pile mesh")
        paths = [q for q in paths if (str(q.parent),sha(q)) in seals]
    need(len(paths) == 1, ("expected one completed parent", src, paths))
    d = paths[0].parent
    c = read(paths[0])
    cfg = c["config"]
    need(cfg["scene"] == scene and cfg["sources"] == cfg["N"] == n
         and cfg["steps"] == 60*n and cfg["branch"] == "sparse"
         and cfg["fraction"] == .70 and cfg["windows"] == [7,5]
         and cfg["fit"] == [48,24] and cfg["optics"] == "Pile", "parent configuration")
    def artifact(k):
        return read(d/k, c["files"][k])
    rec, graph, obs = map(artifact, ("inputs.json","graph.json","observations.json"))
    need(rec["scene"] == scene and graph["source"] == obs["source"] == list(range(n)), "source order")
    rows = graph["neighbors"]
    direct = {(i,j) for i,r in enumerate(rows) for j in r}
    closure = direct | {(j,i) for i,j in direct}
    need(len(direct) == 2*n and set(map(tuple,graph["closure"])) == closure, "parent closure")
    diag = {}
    for width in ("7","5"):
        edges = obs["windows"][width]["edges"]
        need({(x["i"],x["j"]) for x in edges} == closure and len(edges) == len(closure), "sweep count")
        need({(x["i"],x["j"]) for x in edges if x["voting"]} == direct, "voter set")
        diag[width] = [dict(i=x["i"],j=x["j"],checked=x["checked"]) for x in edges if not x["voting"]]
    upper = sum(y["checked"] for edges in diag.values() for y in edges)
    info = dict(scene=scene, N=n, parent=str(d), parent_sha=sha(paths[0]), source_sha=rec["input_sha256"],
                directed=len(direct), closed=len(closure), reverse_only=len(closure-direct), edges=diag,
                measured=obs["measured"], extra_upper_bound=upper, upper_ratio=upper/max(1,obs["measured"]),
                scale=rec["gauge"]["scale"], range_world=rec["gauge"]["depth_scan_half_range_in_input_units"])
    return info,c,rec,graph,obs


def diagnose(root, args):
    report = []
    for n in ([args.views] if args.views else [5,10]):
        for scene in ([args.scene] if args.scene else SCENES):
            try:
                row = reference(root,n,scene)[0]
                print("BOUND",n,scene,row["measured"],row["reverse_only"],row["extra_upper_bound"],
                      round(100*row["upper_ratio"],2),"%",flush=True)
            except Exception as ex:
                row = dict(N=n,scene=scene,error=repr(ex))
                print("CHECK_FAILED",n,scene,repr(ex),flush=True)
            report.append(row)
    dst = root/"out"/"R188-diagnostic"/("audit-%d.json"%time.time_ns())
    save(dst,report)
    print("AUDIT",dst,sha(dst),flush=True)
    need(not any("error" in z for z in report), "incomplete archive")


def close(rows):
    directed = {(i,j) for i,row in enumerate(rows) for j in row}
    closure = directed | {(j,i) for i,j in directed}
    return [tuple(sorted(j for i,j in closure if i == src)) for src in range(len(rows))]


def fill(torch,old,expanded):
    add = ~old["cycle_valid"] & ~old["conflict"] & expanded["cycle_valid"]
    result = {k:torch.where(add,expanded[k],old[k]) for k in old}
    need(torch.equal(result["cycle_valid"],old["cycle_valid"] | add), "lost measurement")
    need(all(torch.equal(result[k][~add],old[k][~add]) for k in old), "changed protected values")
    return result, add


def compare(C,M,w,trip,u,g,n,d,prior):
    import numpy as np
    torch = C.torch
    N = len(w["ids"])
    M.check_trip(w, trip)
    M.check_graph_inputs(C, g, trip)
    M.check_move(C,w,u)
    rows = M.relation(N,g,n,"sparse",False)
    more = close(rows)
    K,im,z = C.T(trip[0]),C.T(np.stack(trip[2]))/255.,C.T(u["z"])
    control, expanded, reports = [], [], {}
    for width in (7,5):
        bank,edges = M.bank_for(C,w,K,im,z,more,width)
        need(set(bank) == set(map(tuple,g["closure"])) and len(edges) == len(bank), "scan budget")
        for edge in edges:
            edge["original_voter"] = edge["j"] in rows[edge["i"]]
        a,x = M.combine(C,w,z,bank,rows)
        b,y = M.combine(C,w,z,bank,more)
        control.append(a)
        expanded.append(b)
        reports[width] = dict(edges=edges,control=x,expanded=y,executed=len(edges))
        del bank
    a,b = M.merge(*control), M.merge(*expanded)
    out, mask = fill(torch,a,b)
    rev = torch.tensor([sum(1 << j for j in more[i] if j not in rows[i]) for i in range(N)],
                       dtype=torch.int32,device=z.device)[:,None,None]
    need(bool(((out["support_bits"] & rev)[mask] != 0).all()), "new point without reverse support")
    old,new = M.overview(C,a),M.overview(C,out)
    added = int(mask.sum())
    need(new["valid"] == old["valid"] + added, "measurement count")
    info = dict(control=old,treatment=new,expanded=M.overview(C,b),added=added,
                per_view=mask.flatten(1).sum(1).tolist(),at_old_anchor=int((mask & C.T(w["keep"],torch.bool)).sum()),
                retained=int(a["cycle_valid"].sum()),lost=0,changed_existing=0,original=rows,
                closure=more,windows=reports,historical_valid=prior["measured"],
                control_matches_archive=old["signatures"]==prior["current"]["signatures"])
    save(d/"measurements.json",info)
    # Sparse coordinates and per-pixel evidence for every accepted addition.
    with (d/"added.npz").open("xb") as f:
        np.savez_compressed(f, ijk=C.k.arr(mask.nonzero()), **{
            k:C.k.arr(out[k][mask]) for k in ("cycle","count","angle","width","rms_mm","support_bits")})
    arms = {k:{f:q[f] for f in ("cycle","cycle_valid")} for k,q in (("control",a),("fill",out))}
    return arms,info


def fit(C,T,M,O,A,w,trip,u,g,rec,arm,obs,proof,folder,event,a):
    import numpy as np
    torch, ids = C.torch, list(range(a.views))
    d = folder/arm
    d.mkdir()
    C.cache.clear()
    gc.collect()
    torch.cuda.empty_cache()
    C.k.reset39()
    t = time.monotonic()
    data,cache,details = M.writeback(C,g["scan"],w,u,obs)
    details.update(source=ids,arm=arm)
    save(d/"observations.json",details)
    C.save(d/"targets.npz",**data)
    event("writeback",dict(arm=arm,measured=details["measured"],direct=details["direct"]))
    request = dict(arm=arm,shared=sha(folder/"shared.json"),observation=sha(d/"observations.json"),
                   driver=sha(HERE),config=proof["config"],motion=proof["motion"])
    field,optics = O.solve(C,w,data,cache,d/"calibration",ids=ids,event=event,
                           cuda_cache_gib=a.device_gib,host_cache_gib=a.host_gib)
    save(d/"optics.json",optics)
    fd = d/"Pile"
    with torch.no_grad():
        evidence = T.appearance(C,A,w,trip,field,fd,request,a.device_gib)
    count = a.views*504*672
    need(optics["points"] == count and optics["source"] == ids and evidence["fit"]["steps"] == 24
         and evidence["fit"]["cameras"] == ids and evidence["angular"]["bound"] <= 1.e-5
         and evidence["field_sha"] == evidence["mesh"]["field"], "field identity")
    need([x["camera"] for x in evidence["mesh"]["sources"]] == ids, "source omission")
    med = C.load(fd/"median.npz")
    need(med["z"].shape==(a.views,504,672) and np.isfinite(med["z"]).all() and
         all(np.array_equal(med[k],w[k]) for k in ("K","E")), "source readout")
    world = T.world_mesh(C,fd,evidence,rec["gauge"])
    save(fd/"world.json",world)
    result = dict(arm=arm,request=request,world=world,points=count,proof=evidence,
                  measured=details["measured"],direct=details["direct"],seconds_after_branch=time.monotonic()-t,
                  files={str(p.relative_to(d)):sha(p) for p in d.rglob("*") if p.is_file()})
    save(d/"complete.json",result)
    event("mesh",dict(arm=arm,sha=world["sha"],faces=world["faces"]))
    return sha(d/"complete.json")


def run_scene(root,a,folder,event):
    import numpy as np
    import joint39 as J
    if a.views == 5:
        import r185_pile as T
    else:
        import r182_tnt as T
    d = folder
    info,c,rec,g,prior = reference(root,a.views,a.scene)
    save(d/"parent.json",info)
    inp = safe(Path(rec["input"]))
    need(root in inp.parents and sha(inp)==rec["input_sha256"], "source manifest")
    # Reuse the actual selected graph, including the R182 overlap fallback.
    trip,current,_ = T.read_input(root,inp,"nearest")
    need(current["gauge"] == rec["gauge"] and current["input_sha256"]==rec["input_sha256"], "gauge changed")
    for x,y in zip(current["cameras"],rec["cameras"]):
        for k in ("name","sha256","native_K","original_w2c","K","pixel_sha256"):
            need(x[k]==y[k], ("camera",k))
    save(d/"inputs.json",rec)
    save(d/"graph.json",g)
    C = J.engine()
    import r177_front as F
    import r177_motion as M
    import r177_optics as O
    import r177_appearance as A
    need(C.J==root and T.N==a.views, "engine context")
    for mod,pin in J.PINS.items():
        sha(Path(sys.modules[mod].__file__).absolute(),pin)
    ids = tuple(range(a.views))
    selected = {i:list(row) for i,row in enumerate(g["neighbors"])}
    # Ignore representation differences in the historical serialisation of graph keys.
    rebuilt = T.graph(F,trip,rec,selected)
    need(F.V.signature(rebuilt)==F.V.signature(g), "frozen camera graph changed")
    g = rebuilt
    C.torch.cuda.reset_peak_memory_stats()
    event("input",info)
    model,api,_ = C.k.setup()
    net = C.k.getnet()
    C.k.reset39()
    C.k.precise()
    w,summary = T.estimate(C,F,d,trip,g,model,api,net,event)
    del model,net
    front = {k:C.k.rawsha(v) for k,v in w.items()}
    gc.collect()
    C.torch.cuda.empty_cache()
    event("front",dict(anchors=summary["anchors"],matches_archive=front==c["front"]))
    with patch.object(M,"ORDER",ids),patch.object(O,"ORDER",ids):
        u,motion = M.motion(C,g["scan"],w,steps=c["config"]["steps"])
        need(motion["parameters"]==a.views*1008 and motion["steps"]==60*a.views, "motion")
        save(d/"motion.json",motion)
        event("motion",motion["output"])
        with C.torch.no_grad():
            arms,report = compare(C,M,w,trip,u,g,g["scan"],d,prior)
        event("compare",dict(old=report["control"]["valid"],added=report["added"],
                              match=report["control_matches_archive"],retained=report["retained"]))
        proof = dict(config=c["config"],parent=info["parent_sha"],front=front,front_equal=front==c["front"],
                     motion=sha(d/"motion.json"),motion_equal=motion["output"]==c["motion"]["output"],
                     measurements=sha(d/"measurements.json"),added=sha(d/"added.npz"),release=C.release181,
                     device=C.torch.cuda.get_device_name(),driver=sha(HERE),modules=J.PINS,
                     engine_driver=sha(Path(T.__file__).absolute()),input=sha(d/"inputs.json"),graph=sha(d/"graph.json"))
        save(d/"shared.json",proof)
        names=["control","fill"] if report["added"] else ["control"]
        stamps={}
        for arm in names:
            stamps[arm] = fit(C,T,M,O,A,w,trip,u,g,rec,arm,arms[arm],proof,d,event,a)
            need(front=={k:C.k.rawsha(v) for k,v in w.items()} and
                 motion["output"]["z"]==C.k.rawsha(u["z"]), "shared state changed")
    sha(inp,rec["input_sha256"])
    for x in rec["cameras"]:
        sha(Path(x["file"]),x["sha256"])
    return dict(shared=sha(d/"shared.json"),arms=stamps,added=report["added"],
                identical_inputs=not report["added"],peak_allocated=C.torch.cuda.max_memory_allocated(),
                peak_reserved=C.torch.cuda.max_memory_reserved(),driver=sha(HERE))


def train(root,a):
    d=safe(root/"out"/tag(a.views)/a.scene/("attempt-%d"%time.time_ns()))
    d.mkdir(parents=True)
    print("ATTEMPT188",d,flush=True)
    start=time.monotonic()
    with (d/"events.jsonl").open("x") as log:
        def event(stage,detail=None):
            entry=dict(stage=stage,elapsed=time.monotonic()-start,utc_ns=time.time_ns(),detail=detail)
            print(json.dumps(entry,allow_nan=False),file=log,flush=True)
            print("STAGE188",a.views,a.scene,stage,round(entry["elapsed"],2),
                  detail if stage in ("front","compare","mesh","writeback") else "",flush=True)
        try:
            result=run_scene(root,a,d,event)
            event("finish")
        except BaseException:
            with (d/"failure.log").open("x") as f:
                traceback.print_exc(file=f)
            raise
    save(d/"complete.json",dict(result,seconds_total_two_arms=time.monotonic()-start))
    print("DONE188",d,sha(d/"complete.json"),result["added"],flush=True)


def score(root,a):
    import numpy as np
    import r183_dpgs as D
    n,s = a.views,a.scene
    src=root/"out"/tag(n)/s
    docs=sorted(src.glob("attempt-*/complete.json"))
    if a.attempt:
        docs=[p for p in docs if p.parent.name==a.attempt]
    need(len(docs)==1,("specify --attempt for one sealed attempt",docs))
    d=docs[0].parent
    top=read(docs[0])
    shared=read(d/"shared.json",top["shared"])
    rec=read(d/"inputs.json",shared["input"])
    read(d/"graph.json",shared["graph"])
    read(d/"measurements.json",shared["measurements"])
    need(shared["config"]["N"]==n and shared["config"]["scene"]==s and
         shared["driver"]==top["driver"]==sha(HERE),"training identity")
    key="R185-Pile" if n==5 else "Pile"
    base,work = root/"eval/R182"/s,root/"protocol183"
    matching=[]
    for p in sorted((work/"out"/key/s).glob("eval-*/receipt.json")):
        r=read(p)
        if r["seal"]["complete_sha256"]==shared["parent"]:
            matching.append((p,r))
    need(matching,"missing baseline evaluation")
    src,ref=matching[0]
    for _,other in matching:
        for k in ("original_to_official_colmap","truth_sha256","tau_m","f1","upstream"):
            need(other[k]==ref[k],("ambiguous baseline",k))
    need(ref["seal"]["input_sha256"]==rec["input_sha256"] and ref["scene"]==s and
         ref["tau_m"]==D.SCENES[s][1],"original data")
    sha(Path(rec["input"]),rec["input_sha256"])
    sha(src.parent/"result.csv",ref["result_sha256"])
    sha(src.parent/"run.log",ref["log_sha256"])
    for suff in (".ply",".json","_COLMAP_SfM.log","_trans.txt","_mapping_reference.txt"):
        sha(base/(s+suff),ref["truth_sha256"][s+suff])
    run=work/"tnt_eval/run.py"
    for k,stamp in ref["upstream"].items():
        sha(run.parent/k,stamp)
    tr=np.asarray(ref["original_to_official_colmap"],dtype=float)
    need(tr.shape==(4,4) and np.linalg.det(tr[:3,:3])>0 and np.isfinite(tr).all(),"original transform")
    need(sys.version==ref["python"] and np.__version__==ref["numpy"] and
         getattr(D.o,"__version__","binary")==ref["open3d"],"different evaluation environment")
    dst=safe(work/"out"/tag(n)/s/d.name)
    dst.mkdir(exist_ok=True,parents=True)
    need(not (dst/"pair.json").exists(),"already scored")
    rows={}
    for arm,stamp in sorted(top["arms"].items()):
        job=d/arm
        c=read(job/"complete.json",stamp)
        mesh=job/"Pile/surface_world.ply"
        world=c["world"]
        need(c["request"]["shared"]==top["shared"] and c["arm"]==arm and world["sources"]==n
             and c["files"]["Pile/surface_world.ply"]==world["sha"],"mesh receipt")
        sha(mesh,world["sha"])
        seal=dict(attempt=str(job),input_sha256=rec["input_sha256"],mesh_sha256=world["sha"],
                  complete_sha256=stamp,method=tag(n),scene=s,arm=arm)
        ready=list((dst/arm).glob("eval-*/receipt.json"))
        if ready:
            need(len(ready)==1,"duplicate evaluation")
            result=read(ready[0])
            need(result["seal"]==seal and result["baseline_sha"]==sha(src),"resume mismatch")
            sha(ready[0].parent/"result.csv",result["result_sha256"])
            sha(ready[0].parent/"run.log",result["log_sha256"])
            rows[arm]=result
            continue
        out=safe(dst/arm/("eval-%d"%time.time_ns()))
        out.mkdir(parents=True)
        ply=out/"eval_input.ply"
        converted=D.convert(mesh,ply,world,tr)
        cmd=[sys.executable,"-B","-u",str(run),"--dataset-dir",str(base),
             "--traj-path",str(base/(s+"_COLMAP_SfM.log")),"--ply-path",str(ply),"--out-dir",str(out)]
        result=dict(method=tag(n),scene=s,sources=n,arm=arm,mesh=str(mesh),seal=seal,argv=cmd,
                    converted=converted,driver_sha256=sha(HERE),helper_sha256=sha(Path(D.__file__).absolute()),
                    baseline_sha=sha(src),baseline=str(src),**{k:ref[k] for k in
                    ("tau_m","python","open3d","numpy","upstream","truth_sha256",
                     "original_to_official_colmap","alignment_sha256")})
        save(out/"prepared.json",result)
        print("EVAL188",arm,out,flush=True)
        start=time.monotonic()
        with (out/"run.log").open("xb") as log:
            subprocess.run(cmd,cwd=str(out),stdout=log,stderr=log,check=True)
        with (out/"result.csv").open(newline="") as f:
            row,=list(csv.DictReader(f))
        p,r,f1=[float(row[k]) for k in ("precision","recall","fscore")]
        detail=np.loadtxt(out/(s+".prf_tau_plotstr.txt"))
        need(all(0<=x<=1 for x in (p,r,f1)) and p+r>0 and abs(f1-2*p*r/(p+r))<1.e-12
             and np.allclose(detail[:4],[p,r,f1,ref["tau_m"]]),"score check")
        sha(mesh,world["sha"])
        sha(ply,converted["sha256"])
        result.update(precision=p,recall=r,f1=f1,result_sha256=sha(out/"result.csv"),
                      log_sha256=sha(out/"run.log"),score_seconds=time.monotonic()-start)
        save(out/"receipt.json",result)
        rows[arm]=result
        ply.unlink()
        print("R188_SCORE",n,s,arm,p,r,f1,flush=True)
    fields=("precision","recall","f1")
    x=rows["control"]
    if top["added"]==0:
        need("fill" not in rows,"unexpected second score")
        y=x
    else:
        y=rows["fill"]
    pair=dict(n=n,scene=s,added=top["added"],arms=rows,identical=top["identical_inputs"],
              original=[ref[k] for k in fields],control=[x[k] for k in fields],
              treatment=[y[k] for k in fields],delta_pp=[100*(y[k]-x[k]) for k in fields],
              repeat_pp=100*(x["f1"]-ref["f1"]),completion=sha(docs[0]))
    save(dst/"pair.json",pair)
    print("PAIR188",n,s,pair["added"],pair["original"],pair["control"],pair["treatment"],
          pair["delta_pp"],"repeat",pair["repeat_pp"],dst/"pair.json",sha(dst/"pair.json"),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("diagnose","run","score"))
    p.add_argument("views",nargs="?",type=int,choices=(5,10))
    p.add_argument("scene",nargs="?",choices=SCENES)
    p.add_argument("--attempt",help="score one exact attempt-... directory")
    p.add_argument("--device-gib",type=float,default=16.)
    p.add_argument("--host-gib",type=float,default=40.)
    a=p.parse_args()
    need(a.mode=="diagnose" or (a.views and a.scene),"specify view count and scene")
    need(0<=a.device_gib<=32 and 0<=a.host_gib<=60,"cache budget")
    root=safe(Path(os.environ["R"]))
    need(__debug__ and root==V/"final-31184330" and root in safe(HERE).parents,"workspace")
    if a.mode=="run":
        need(Path(os.environ["V"])==V,"job root")
    sys.path.insert(1,str(root))
    {"diagnose":diagnose,"run":train,"score":score}[a.mode](root,a)


if __name__=="__main__":
    main()
