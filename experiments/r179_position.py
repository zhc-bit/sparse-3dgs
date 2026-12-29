"""R179 fixed three-camera position replay. Diagnostic counterfactuals only.

    python -Bu r179_position.py --aux /abs/R177/.../aux/attempt-... --sha256 B_SHA
    python -Bu r179_position.py --index /abs/dispatch/.../selection.json --sha256 INDEX_SHA

A/B must be sealed R177 development attempts, with the original N-view
primary observer parent. CUDA replays only the historical position solver.
All 16 predictions are frozen before opening independent source evaluation Z.
No fitting, hyperparameter search, rendering, model replacement or mesh score.
"""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace as NS

if __name__=="__main__":
    sys.dont_write_bytecode=True
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      OPENCV_OPENCL_RUNTIME="disabled",CUBLAS_WORKSPACE_CONFIG=":4096:8")

import numpy as np

HERE=Path(__file__).absolute()
EVIDENCE="ad4d021e4656d8e6b9eed23e449b486a1eb14a5167d9d44e74139fec8fe32301"
ENGINE="43139c6b5b744a09f54bbac561635f398912dec3"
SOURCE={
    "r22_surfel":("5f5eb7101ccc04eed2051527391f8c7464af942e15dda854de5e41da1c84be86","T"),
    "r32_fit":("3626376479e5feacad7d0e469d99a5ac87c74825b873a7d88e0c2ff5c6bf1465","arr"),
    "r32_loo":("556f600ea512e8effba6cc782a367c59eee1b534fd4fdc1c646b707ff2e7d584","precise"),
    "r32_transport":("bd2077aefef7fe0d0c0a2a656de558133a22ed6fdc678e537d1abc762c9b86b6","coeff32"),
    "r33_refit":("ce6bd07c850df7a919b3c2c9f306ef6bd343fc9b70d2dec4d5f4dffd159f3842",
                  "system dot diag33 pcg solve_chart"),
    "r33_joint":("e5f8fb46c7b4c8bcb8109b305745ef92a95f39a009ab687b5d4b3675ac1915e0","goals33"),
    "r39_measure":("4952e0c739ff321da74bc9ec7d60eb31f9558db6263e1c4ca5b894c525a30d1c","refine39"),
    "r41_triplet":("a7d74830232149cdc45c3fac65548494bd0c9bb20895ae79b32f877b6184c1f8","rawsha"),
    "r168_pair15":("1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0","operators"),
    "r177_motion":("eebd4af9200e801d585e78c3939616321ffa4bab7febe042afefe458de2b2ec7","writeback")}
SCHEMA="r179.position.1"
COMPONENTS=("shared_value","add_support","add_value","drop_value","drop_support")
EXCLUSIVE=("added","lost_to_conflict","shared_changed","shared_unchanged","both_missing")
OTHER=("prior_anchor","prior_missing","B_protected","extra_applied","added_old_anchor","added_no_anchor")
END=("000","111")
AGG=dict(shared=("shared_value",),added=("add_support","add_value"),
         dropped=("drop_value","drop_support"),support=("add_support","drop_support"),
         value=("shared_value","add_value","drop_value"))


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def safe(base,p):
    need(p.is_absolute() and base in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def context(args):
    j,v=(Path(os.environ[k]) for k in ("J","V"))
    need(__debug__ and j.parent==v and v.name=="VRLab" and j.resolve(strict=True)==j and
         sys.platform=="linux","Linux VRLab/J production entry only")
    driver=sha(safe(j,HERE))
    need(driver==os.environ["POSITION179_SHA"],"position driver")
    p=safe(j,Path(os.environ.get("EVIDENCE179",HERE.with_name("r179_evidence.py"))))
    code=p.read_bytes()
    need(hashlib.sha256(code).hexdigest()==EVIDENCE and
         os.environ.setdefault("EVIDENCE179_SHA",EVIDENCE)==EVIDENCE,"evidence driver")
    e=NS(__name__="r179_evidence",__file__=str(p))
    exec(compile(code,str(p),"exec"),vars(e))
    c=e.context(NS(source_gt=True))
    need(c.driver==EVIDENCE and c.pins["motion"]==SOURCE["r177_motion"][0] and
         c.r.CORE==SOURCE["r168_pair15"][0],"release mismatch")
    c.e,c.position=e,driver
    return c


def checked_sources(c,pin):
    port=c.j/"pile"/("port-"+c.r.PORT[:12])
    plan=c.e.read(safe(c.j,port/"config.json"),pin)
    dep=c.e.read(safe(c.j,port/"deployment.json"),plan["deployment"])
    need(plan["engine"]==dep["code"]==ENGINE and dep["installer"]==c.r.PORT and
         plan["gpu"]=="sm80","not the R177 engine")
    paths={}
    for name,(h,_) in SOURCE.items():
        if name=="r177_motion":
            p=c.t.ROOT/(name+".py")
        else:
            rel="experiments/"+name+".py"
            p=port/"engine"/rel
            record=dep["sources"][rel]
            need(h==record["installed"]==record["original"],("different historical file",name))
        paths[name]=safe(c.j,p)
        need(sha(paths[name])==h,name)
    return paths


def historical(paths,torch,cv2):
    """Compile only unmodified, path-free definitions from checked releases.

    Avoid importing the old fitting/renderer entry points or invoking a new
    deployment. Do not rewrite any function, solver constant, device or dtype.
    """
    C=NS(torch=torch,cv2=cv2,np=np,math=math,hashlib=hashlib,cache={},need=need,__name__="r179_fixed_ops")
    C.k=C.RF=C
    need(set(paths)==set(SOURCE),"solver source set")
    for name,(pin,wanted) in SOURCE.items():
        p=paths[name]
        b=p.read_bytes()
        need(hashlib.sha256(b).hexdigest()==pin,("solver changed",name))
        mod=ast.parse(b,str(p))
        keys=wanted.split()
        mod.body=[f for f in mod.body if isinstance(f,ast.FunctionDef) and f.name in keys]
        need(sorted(f.name for f in mod.body)==sorted(keys),name)
        exec(compile(mod,str(p),"exec"),vars(C))
    return C


def paths():
    """Three switches. Z is valid, with zero shift, not an absent reading."""
    routes={}
    for perm in itertools.permutations("SNL"):
        x=list("000")
        chain=[]
        for step in perm:
            i="SNL".index(step)
            parts=(("1","shared_value"),) if i==0 else (
                (("Z","add_support"),("1","add_value")) if i==1 else
                (("Z","drop_value"),("1","drop_support")))
            for target,role in parts:
                left="".join(x)
                x[i]=target
                chain.append((left,"".join(x),role))
        need("".join(x)=="111" and set(row[2] for row in chain)==set(COMPONENTS),"path")
        routes["".join(perm)]=chain
    return routes


ROUTES=paths()
EDGES=sorted(set(x for chain in ROUTES.values() for x in chain))
NODES=sorted({t for edge in EDGES for t in edge[:2]})
need(len(ROUTES)==6 and len(EDGES)==20 and len(NODES)==16,"design")


def synth(s,node):
    need(node in NODES,"unregistered combination")
    change,add,drop=node
    a,b=s.ma,s.mb
    va,vb=a["cycle_valid"],b["cycle_valid"]
    shared=va&vb
    new=~va&vb
    lost=va&~vb
    v=shared.copy()
    d=np.zeros_like(a["cycle"])
    d[shared]=(b if change=="1" else a)["cycle"][shared]
    if add!="0":
        v|=new
        if add=="1":
            d[new]=b["cycle"][new]
    if drop!="1":
        v|=lost
        if drop=="0":
            d[lost]=a["cycle"][lost]
    if node in END:
        x=a if node=="000" else b
        need(np.array_equal(v,x["cycle_valid"]) and np.array_equal(d,x["cycle"]),"endpoint reconstruction")
        d=x["cycle"].copy()
    need(not d[~v].any(),"shift outside support")
    return v,d


def endpoint(e,C,s,w,u,node,obs):
    """Replay native dual solve including diffusion cache, the 2.5 mm guard and all traces."""
    t,o=(s.ta,s.oa) if node=="000" else (s.tb,s.ob)
    data,cache,info=C.writeback(C,s.n,w,u,obs)
    need(set(info)=={"measured","direct","propagated","d","valid","mass","mean","anchors","solver"},
         "native writeback evidence")
    for key,value in info.items():
        need(o[key]==value,("endpoint mismatch",node,key))
    need(e.hashes(data)==e.hashes(t),("targets differ",node))
    keys={k:e.raw(C.arr(v)) for k,v in cache.items() if k!="n"}
    need(cache["n"]==s.n and keys["mass"]==o["mass"] and keys["mean"]==o["mean"] and
         keys["zmm"]==e.raw(t["z"]*np.float32(1000.)) and
         keys["ori"]==e.raw(np.where(t["mask"],t["target"],np.float32(0.))),("cache",node))
    if node=="111":
        need(keys==o["cache"],"B full cache")
    C.cache.clear()
    return data["z"],info["solver"]["position"],dict(data=e.hashes(data),cache=keys,replayed=info)


def replay(e,C,s,w,u):
    """A/B plus six other corners and eight bridges. Zero application of GT here."""
    predictions,records,ends={},{},{}
    t=C.torch
    with t.no_grad():
        for node in (*END,*(x for x in NODES if x not in END)):
            v,d=synth(s,node)
            mask=C.T(v,t.bool)
            shift=C.T(d)
            start=time.monotonic()
            if node in END:
                z,tr,ends[node]=endpoint(e,C,s,w,u,node,dict(cycle=shift,cycle_valid=mask))
            else:
                tr=[]
                x=C.solve_chart(0,w,u,shift,mask.float(),False,tr)
                z=C.arr(C.T(u["z"])+.001*x[0])
                del x
            need(tr and tr[-1]["iteration"]<=128 and min(v["residual"] for v in tr)<.004 and
                 z.shape==s.old.shape and z.dtype==np.float32 and np.isfinite(z).all() and z.min()>.01,
                 ("invalid solution",node))
            z.setflags(write=False)
            predictions[node]=z
            records[node]=dict(z=e.raw(z),mask=e.raw(v),rhs=e.raw(np.where(v,d,np.float32(0.))),
                               valid=e.count(v),trace=tr,seconds=time.monotonic()-start,
                               zero_bridge="Z" in node)
    for left,right,effect in EDGES:
        fixed="rhs" if effect.endswith("support") else "mask"
        need(records[left][fixed]==records[right][fixed],("wrong intervention",left,right,effect))
    return predictions,dict(nodes=records,endpoints=ends)


def difference(left,right,n):
    """Positive net hit gain or positive loss reduction means improvement."""
    r={}
    for mm in (1,5):
        a,b=left[mm],right[mm]
        fix=int(np.count_nonzero(b&~a))
        harm=int(np.count_nonzero(a&~b))
        net=right["hit"+str(mm)]-left["hit"+str(mm)]
        need(net==fix-harm,"hit transition accounting")
        r.update({f"fix{mm}":fix,f"harm{mm}":harm,f"net{mm}":net})
    for cap in (20,200):
        r["L"+str(cap)]=(left["sum"+str(cap)]-right["sum"+str(cap)])/n if n else None
    return r


def route_scores(stage,n):
    """Route-specific marginal net gains. Never sum gross fixes across steps."""
    gains={}
    endpoint=difference(stage["000"],stage["111"],n)
    steps={(a,b):difference(stage[a],stage[b],n) for a,b,_ in EDGES}
    for key,route in ROUTES.items():
        route_values={name:steps[a,b] for a,b,name in route}
        gains[key]={}
        for metric in ("net1","net5","L20","L200"):
            if endpoint[metric] is None:
                continue
            single={name:v[metric] for name,v in route_values.items()}
            need(math.isclose(sum(single.values()),endpoint[metric],rel_tol=1.e-12,abs_tol=1.e-10),
                 ("route mismatch",key,metric))
            summed={label:sum(single[k] for k in group) for label,group in AGG.items()}
            need(math.isclose(summed["support"]+summed["value"],endpoint[metric],
                 rel_tol=1.e-12,abs_tol=1.e-10),"matrix vs RHS")
            gains[key][metric]={**single,**summed}
    effects=[]
    for label in (*COMPONENTS,*AGG):
        row=dict(effect=label)
        for metric in ("net1","net5","L20","L200"):
            vals=[g[metric][label] for g in gains.values() if metric in g]
            row[metric]=math.fsum(vals)/6 if vals else None
            row[metric+"_min"]=min(vals) if vals else None
            row[metric+"_max"]=max(vals) if vals else None
            if metric.startswith("net"):
                row[metric+"_sum6"]=sum(vals)
                row[metric+"_pp"]=row[metric]*100./n if n else None
        effects.append(row)
    for mm in (1,5):
        k="net"+str(mm)
        need(sum(r[k+"_sum6"] for r in effects if r["effect"] in COMPONENTS)==6*endpoint[k],
             "averaged attribution mismatch")
    return endpoint,steps,effects


def stage_scores(s,i,truth):
    """Same float32 candidate and native-median conventions as r179_evidence."""
    full=np.ones_like(truth,dtype=bool)
    ma,mb=s.med[0][i],s.med[1][i]
    return (("measurement",s.ga["actual"][i],s.gb["actual"][i],s.ga["valid"][i],s.gb["valid"][i]),
            ("direct",s.ta["target"][i],s.tb["target"][i],s.ta["mask"][i],s.tb["mask"][i]),
            ("writeback",s.ta["z"][i].astype("f8")*1000.,s.tb["z"][i].astype("f8")*1000.,full,full),
            ("median",ma.astype("f8")*1000.,mb.astype("f8")*1000.,ma>.01,mb>.01))


def baseline(e,s,truth):
    rows=[]
    for i,cam in enumerate((*e.ORDER[:3],"all")):
        ix=slice(None) if cam=="all" else i
        z=truth[ix]
        for kind,za,zb,va,vb in stage_scores(s,ix,z):
            terms=e.measure_gt(z,np.ones_like(z,bool),za,zb,va,vb)
            rows.append(dict(scan=s.n,N=s.N,camera=cam,stage=kind,**terms))
    return rows


def summarize(e,s,truth,predictions):
    """Output masks are determined by the archived pair, never the intervention or GT."""
    need(truth.shape==s.old.shape and np.isfinite(truth).all() and set(predictions)==set(NODES),
         "truth grid or prediction set")
    parts=e.regions(s.old,s.ma,s.mb,s.ga,s.gb)
    need(np.array_equal(predictions["000"],s.ta["z"]) and
         np.array_equal(predictions["111"],s.tb["z"]),"scoring the wrong endpoints")
    base=baseline(e,s,truth)
    outcome,states,edges,effects=[],[],[],[]
    for i,cam in enumerate((*e.ORDER[:3],"all")):
        ix=slice(None) if cam=="all" else i
        panel=[]
        for name in ("all",*EXCLUSIVE,*OTHER):
            cut=parts[name][ix]
            ok=cut&(truth[ix]>0)
            real=truth[ix][ok]
            n=len(real)
            row=dict(scan=s.n,N=s.N,camera=cam,region=name,pixels=e.count(cut),gt=n)
            values={}
            for node in NODES:
                diff=np.abs(predictions[node][ix][ok].astype("f8")*1000.-real)
                v={1:diff<=1.,5:diff<=5.}
                v.update(hit1=e.count(v[1]),hit5=e.count(v[5]),sum20=np.minimum(diff,20.).sum().item(),
                         sum200=np.minimum(diff,200.).sum().item())
                values[node]=v
                states.append(dict(row,node=node,hit1=v["hit1"],hit5=v["hit5"],
                                   L20_mm=v["sum20"]/n if n else None,L200_mm=v["sum200"]/n if n else None))
            delta,steps,attrs=route_scores(values,n)
            panel.append(dict(row,**delta))
            edges.extend(dict(row,left=a,right=b,effect=role,**steps[a,b]) for a,b,role in EDGES)
            effects.extend(dict(row,**r) for r in attrs)
        full=panel[0]
        source=next(r for r in base if r["camera"]==cam and r["stage"]=="writeback")
        need(source["gt"]==full["gt"] and all(
            full[f"{k}{m}"]==source[f"{f}_{m}mm"] for m in (1,5) for k,f in
            (("net","net"),("fix","wrong_to_right"),("harm","right_to_wrong"))),
            ("legacy writeback score",cam))
        for k in ("pixels","gt","fix1","harm1","net1","fix5","harm5","net5"):
            need(full[k]==sum(r[k] for r in panel if r["region"] in EXCLUSIVE),("disjoint support",k))
        outcome.extend(panel)
    for r in outcome:
        if r["camera"]=="all":
            for key in ("pixels","gt","net1","net5","fix1","harm1","fix5","harm5"):
                need(r[key]==sum(x[key] for x in outcome if x["region"]==r["region"] and
                     x["camera"]!="all"),("camera sum",key))
    return dict(baseline=base,endpoints=outcome,nodes=states,transitions=edges,effects=effects)


def evidence_report(c,path,h):
    if path is None:
        return None
    d=safe(c.j/"out/R179/evidence",path).parent
    need(path.name=="complete.json" and d.parent==c.j/"out/R179/evidence","evidence audit path")
    p=c.r.pinned(d,h)
    obj=c.e.read(safe(d,d/"audit.json"),p["files"]["audit.json"])
    need(obj["schema"]==p["schema"]==c.e.SCHEMA and obj["driver"]==p["driver"]==EVIDENCE
         and p["source_gt"] is obj["source_gt"] is True and obj["views"]==c.e.VIEWS and
         p["pairs"]==[[q["scan"],q["N"]] for q in obj["jobs"]],"reference audit identity")
    return obj


def match_reference(q,s,stamps):
    if q is None:
        return None
    jobs=[x for x in q["jobs"] if (x["scan"],x["N"])==(s.n,s.N)]
    need(len(jobs)==1,"audit missing or duplicate pair")
    old=jobs[0]
    need(all(old["receipts"][k]["complete"]==stamps[k]["complete"] for k in ("A","B","C"))
         and s.fx==old["fixed"] and s.oa==old["original"] and s.ob==old["auxiliary"],
         "different evidence input")
    return old


def match_scores(q,rows,refs):
    if q is None:
        return
    need(q["source_gt"]==refs,"different source GT")
    for row in rows["baseline"]:
        old=[r for r in q["regions"] if r["stage"]==row["stage"] and
             r["camera"]==row["camera"] and r["region"]=="all"]
        need(len(old)==1 and all((math.isclose(v,old[0][k],rel_tol=1.e-12,abs_tol=1.e-7)
             if isinstance(v,float) else v==old[0][k]) for k,v in row.items()),
             ("prior score mismatch",row["camera"],row["stage"]))
    for row in rows["endpoints"]:
        old=[r for r in q["regions"] if r["stage"]=="writeback" and
             r["camera"]==row["camera"] and r["region"]==row["region"]]
        need(len(old)==1 and old[0]["gt"]==row["gt"] and
             all(old[0][f"{key}_{m}mm"]==row[f"{short}{m}"] for m in (1,5)
                 for key,short in (("wrong_to_right","fix"),("right_to_wrong","harm"),("net","net"))),
             "different split or writeback score")


def model_pins(models):
    return {k:dict(attempt=m.stamp["attempt"],complete=m.stamp["complete"],field=m.stamp["field"],
                   graph=m.stamp["graph"],engine=m.stamp["engine"])
            for k,m in zip(("A","B","C"),models)}


def verify_models(c,models):
    for m in models:
        need(c.r.pinned(m.d,m.stamp["complete"])==m.q,"changed source during replay")


def original(c,job):
    e=c.e
    models=e.lineage(c,*job)
    a,b,l=models
    s=e.frozen(c,a,b,l)
    w=e.charts(a)
    u=e.arrays(a,"movement.npz",("z","delta"))
    need(e.hashes(w)==s.fx["fixed"]["front"] and e.hashes(u)==s.fx["fixed"]["motion"],
         "movement or front changed")
    return NS(models=models,s=s,stamps=model_pins(models),w=w,u=u)


def export(c,d,pairs,pre_sha):
    e=c.e
    report=dict(schema=SCHEMA,pre_gt_sha256=pre_sha,driver=c.position,jobs=[])
    for obj,refs,rows in pairs:
        total=[r for r in rows["effects"] if r["region"]=="all" and r["camera"]=="all"]
        delta=[r for r in rows["endpoints"] if r["region"]=="all"]
        notes=[r for r in rows["baseline"] if r["camera"]=="all"]
        report["jobs"].append(dict(scan=obj.s.n,N=obj.s.N,models=obj.stamps,gt=refs,
                                  baseline=notes,by_camera=delta,attribution=total))
    e.put(d/"report.json",report)
    for table in ("baseline","endpoints","nodes","transitions","effects"):
        with (d/(table+".csv")).open("x",newline="",encoding="utf8") as f:
            w=csv.DictWriter(f,fieldnames=list(pairs[0][2][table][0]),lineterminator="\n")
            w.writeheader()
            for _,_,rows in pairs:
                w.writerows(rows[table])
            f.flush()
            os.fsync(f.fileno())
    need(sha(d/"replay.json")==pre_sha and sha(HERE)==c.position and sha(e.HERE)==EVIDENCE,
         "replay record or code changed")
    seal=d/"complete.json"
    e.put(seal,dict(schema=SCHEMA,position=c.position,evidence=EVIDENCE,files=c.r.files(d),
                    pairs=[[q["scan"],q["N"]] for q in report["jobs"]]))
    pin=sha(seal)
    c.r.pinned(d,pin)
    return pin


def brief(obj,rows):
    n,N=obj.s.n,obj.s.N
    points=[r["net_1mm"] for r in rows["baseline"] if r["camera"]=="all"]
    by_cam=[r["net1"] for r in rows["endpoints"] if r["region"]=="all" and r["camera"]!="all"]
    print("Z179",n,N,"net1 measure/direct/Z/median",*points,"Z per cam",*by_cam,flush=True)
    for row in rows["effects"]:
        if row["camera"]=="all" and row["region"]=="all" and row["effect"] in (*COMPONENTS,"support","value"):
            print("PART179",row["effect"],"net1",round(row["net1"],2),
                  "range",row["net1_min"],row["net1_max"],"net5",round(row["net5"],2),flush=True)


def freeze_all(c,pending):
    import fcntl
    engine=pending[0].models[0].q["engine"]
    need(all(m.q["engine"]==engine for p in pending for m in p.models),"mixed engines")
    files=checked_sources(c,engine)
    log=safe(c.j,c.j/"logs/r173.lock")
    with log.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import torch
        C=historical(files,torch,c.h.cv2)
        C.precise()
        need(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(8,0),"R177 sm80 required")
        device=torch.cuda.get_device_name(0)
        need(all(m.q["device"]==device for p in pending for m in p.models),"different device")
        info=dict(device=device,torch=str(torch.__version__),cuda=torch.version.cuda,engine=engine,
                  scripts={k:dict(file=str(path),sha256=SOURCE[k][0],functions=SOURCE[k][1])
                           for k,path in files.items()})
        for obj in pending:
            torch.cuda.reset_peak_memory_stats()
            t0=time.monotonic()
            obj.z,proof=replay(c.e,C,obj.s,obj.w,obj.u)
            torch.cuda.synchronize()
            obj.proof=dict(proof,scan=obj.s.n,N=obj.s.N,models=obj.stamps,fixed=obj.s.fx["digest"],
                     auxiliary=obj.s.ob["digest"],field_link=obj.s.field_link,seconds=time.monotonic()-t0,
                     allocated_peak=torch.cuda.max_memory_allocated(),reserved_peak=torch.cuda.max_memory_reserved())
            print("FROZEN179",obj.s.n,obj.s.N,len(obj.z),"exact A+B",round(obj.proof["seconds"],3),
                  "peak",obj.proof["allocated_peak"],flush=True)
            del obj.w,obj.u
        C.cache.clear()
        torch.cuda.empty_cache()
    checked_sources(c,engine)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    arg=p.add_mutually_exclusive_group(required=True)
    arg.add_argument("--aux",type=Path,help="absolute R177 aux attempt directory, e.g. scan37-n5/aux/attempt-...")
    arg.add_argument("--index",type=Path,help="absolute R178 dispatch selection.json or index.json with DEV aux")
    p.add_argument("--sha256",required=True,help="SHA256 of B complete.json or of input selection/index")
    p.add_argument("--audit",type=Path,help="optional previous r179_evidence --source-gt complete.json")
    p.add_argument("--audit-sha256",help="trusted SHA256 of the prior audit complete.json")
    args=p.parse_args()
    need(re.fullmatch("[0-9a-f]{64}",args.sha256) and (args.audit is None)==(args.audit_sha256 is None),
         "input pin or evidence pair")
    c=context(args)
    e=c.e
    jobs=e.inputs(c,args)
    entry=safe(c.j/"out",args.aux/"complete.json" if args.aux else args.index)
    need(sha(entry)==args.sha256,"input digest")
    if args.audit:
        need(sha(safe(c.j/"out/R179/evidence",args.audit))==args.audit_sha256,"audit digest")
    pending=[original(c,job) for job in jobs]
    need(1<=len(pending)<=8,"DEV pairs only")
    info=freeze_all(c,pending)
    for obj in pending:
        verify_models(c,obj.models)
    pre=dict(schema=SCHEMA,position=c.position,evidence=EVIDENCE,engine=info,
        source=dict(file=str(entry),sha256=args.sha256),
        prior_evidence=dict(file=str(args.audit),sha256=args.audit_sha256) if args.audit else None,
        routes=ROUTES,exclusive=list(EXCLUSIVE),overlapping=list(OTHER),nodes=NODES,
        grouping=AGG,jobs=[obj.proof for obj in pending],
        definitions=dict(order="S shared change, N add, L drop. 000=A, 111=B.",
            Z="Diagnostic valid anchor with displacement 0 at frozen input depth, not a real observation.",
            factors="Mean of six three-factor paths. Z splits each add/drop into diagonal and RHS changes.",
            effects="Net hits and mean capped loss reductions, positive improves. Ranges are order sensitivity.",
            scope="Frozen position solver only. No GT consumed in solver, no fitted counterfactual, no holdout score."))
    d=safe(c.j,c.j/f"out/R179/position/{time.time_ns()}")
    d.mkdir(exist_ok=False,parents=True)
    e.put(d/"replay.json",pre)
    pin=sha(d/"replay.json")
    print("PREGT179",d,pin,flush=True)
    # Neither previous GT scores nor raw GT enter the process before the pre-GT receipt.
    audit=evidence_report(c,args.audit,args.audit_sha256)
    pairs=[]
    for obj in pending:
        q=match_reference(audit,obj.s,obj.stamps)
        gt,refs=e.source_truth(c,obj.s.n)
        need(refs["camera"]==obj.models[0].camera,"source camera drift")
        need(all(e.raw(z)==obj.proof["nodes"][name]["z"] for name,z in obj.z.items()),
             "pre-GT hash changed")
        rows=summarize(e,obj.s,np.stack(gt),obj.z)
        match_scores(q,rows,refs)
        brief(obj,rows)
        pairs.append((obj,refs,rows))
        del obj.z
    need(sha(entry)==args.sha256 and (not args.audit or sha(args.audit)==args.audit_sha256),
         "input reference changed")
    print("DONE179Z",d,export(c,d,pairs,pin),flush=True)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("REJECT179Z",type(exc).__name__,str(exc)[:350],file=sys.stderr,flush=True)
        raise
