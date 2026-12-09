"""Memory-bounded exact radius suppression for the pinned DTU evaluator."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from e1.io import read_json, sha, write_json
from . import matcha_mesh, stability


ARRAYS = ("data_down", "dist_d2s", "dist_s2d")
METRICS = ("accuracy_mm", "completeness_mm", "chamfer_mm", "surface_samples_down",
           "prediction_points_in_mask", "prediction_points_retained",
           "scan_points_above_plane", "scan_points_retained")
GROUPS = ("shared_native", "full_spatial", "full_selected", "depth_spatial", "depth_selected")
SCANS = (55, 63, 65, 69, 83, 97)


def fingerprint(array):
    a = np.ascontiguousarray(array)
    return dict(shape=list(a.shape), dtype=a.dtype.str,
                sha256=hashlib.sha256(memoryview(a).cast("B")).hexdigest())


def block_neighbors(nn, points, original, radius, chunk, live_only, counts):
    """Yield one row per original point in original order for eval.py's single global mask."""
    active = np.ones(len(points), dtype=bool) if live_only else None
    empty = np.empty(0, dtype=np.intp)
    counts.update(total=len(points), queried=0, blocks=0)
    for first in range(0, len(points), chunk):
        stop = min(first + chunk, len(points))
        ids = (first + np.flatnonzero(active[first:stop]) if live_only else
               np.arange(first, stop, dtype=np.intp))
        counts["blocks"] += 1
        counts["queried"] += len(ids)
        # All neighbor indices remain global: the KD tree is fitted once on every point.
        lookup = (original(nn, points[ids], radius=radius, return_distance=False)
                  if len(ids) else ())
        j = 0
        for idx in range(first, stop):
            if j < len(ids) and ids[j] == idx:
                neighbors = lookup[j]
                j += 1
                if live_only:
                    if not active[idx]:
                        yield empty
                        continue
                    active[neighbors] = False
                    active[idx] = True
                yield neighbors
            else:
                # This row was suppressed before this block; upstream ignores its neighbors.
                yield empty


def evaluate(a):
    import open3d
    import scipy
    import sklearn
    from sklearn.neighbors import NearestNeighbors

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    diag = out / "dtueval-trace.json"
    if (out / "metrics.json").exists():
        # Sole reuse authority is the original wrapper's evaluator/mesh/ground-truth/seed hash check.
        score = matcha_mesh.evaluate(a.mesh,a.dataset,a.eval_script,a.scan,out,a.workers,seed=a.seed)
        if diag.exists() and read_json(diag)["metrics_sha256"] != sha(out/"metrics.json"):
            raise ValueError("Trace belongs to a different metric file")
        print("verified cached metric", score["chamfer_mm"], flush=True)
        return
    original_query = NearestNeighbors.radius_neighbors
    original_run = runpy.run_path
    trace, counts = {}, {}

    def query(nn, X=None, radius=None, return_distance=True, sort_results=False):
        if (return_distance or sort_results or X is None or X.shape!=nn._fit_X.shape
                or (not np.shares_memory(X,nn._fit_X) and not np.array_equal(X,nn._fit_X))):
            raise ValueError("Pinned official evaluator self-neighborhood call changed")
        # Only the radius pass is single-threaded. Final KNN calls retain the official settings.
        def single_threaded(model, rows, **kw):
            with patch.object(model,"n_jobs",1):
                return original_query(model,rows,**kw)
        return block_neighbors(nn,X,single_threaded,radius,a.chunk,a.mode=="live",counts)

    def observed(*args, **kwargs):
        state = original_run(*args,**kwargs)
        trace.update({k:fingerprint(state[k]) for k in ARRAYS})
        trace["raw_sample_count"] = len(state["data_pcd"])
        return state

    with ExitStack() as stack:
        stack.enter_context(patch.object(runpy,"run_path",observed))
        if a.mode != "official":
            stack.enter_context(patch.object(NearestNeighbors,"radius_neighbors",query))
        score = matcha_mesh.evaluate(a.mesh,a.dataset,a.eval_script,a.scan,out,a.workers,seed=a.seed)
    if not all(k in trace for k in ARRAYS) or (a.mode!="official" and counts.get("total")!=trace["raw_sample_count"]):
        raise RuntimeError("Could not audit evaluation path")
    trace.update(metrics_sha256=sha(out/"metrics.json"), inputs=score["inputs"], mode=a.mode,
                 chunk=a.chunk if a.mode!="official" else None, radius_query=counts,
                 worker_count=a.workers, adapter_sha256=sha(__file__),
                 versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                               open3d=open3d.__version__,python=sys.version.split()[0]))
    write_json(diag,trace)
    print("completed",a.scan,score["chamfer_mm"],flush=True)


def proc_memory(pid):
    # RSS sums include fork-shared pages. Linux PSS divides these pages between readers.
    if sys.platform.startswith("linux"):
        pending, visited, rss, pss, all_pss = [pid], set(), {}, 0, True
        while pending:
            i = pending.pop()
            if i in visited:
                continue
            visited.add(i)
            proc=Path("/proc")/str(i)
            try:
                status = (proc/"status").read_text()
                rss[i] = next((int(row.split()[1])*1024 for row in status.splitlines()
                               if row.startswith("VmRSS:")),0)
                for task in (proc/"task").iterdir():
                    try:
                        pending.extend(map(int,(task/"children").read_text().split()))
                    except (ProcessLookupError,FileNotFoundError):
                        continue
                try:
                    lines=(proc/"smaps_rollup").read_text().splitlines()
                    pss += next(int(l.split()[1])*1024 for l in lines if l.startswith("Pss:"))
                except (StopIteration,PermissionError,FileNotFoundError,ProcessLookupError):
                    all_pss=False
            except (FileNotFoundError,ProcessLookupError):
                continue
        return rss.get(pid,0),sum(rss.values()),pss if all_pss else None
    import psutil
    try:
        parent=psutil.Process(pid)
        total=own=parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                total+=child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return own,total,None
    except psutil.NoSuchProcess:
        return 0,0,None


def run_unit(a):
    a.out.mkdir(parents=True,exist_ok=True)
    with stability.writer(a.out):
        cached=(a.out/"metrics.json").exists()
        cmd=[sys.executable,"-u","-m","experiments.dtueval_chunked","_worker",
             "--mesh",str(a.mesh),"--dataset",str(a.dataset),"--eval-script",str(a.eval_script),
             "--scan",str(a.scan),"--out",str(a.out),"--workers",str(a.workers),
             "--mode",a.mode,"--chunk",str(a.chunk),"--seed",str(a.seed)]
        run_id=time.time_ns()
        start=time.perf_counter()
        stamp=a.out/f"resource-{run_id}.json"
        log=a.out/f"score-{run_id}.log"
        row=dict(command=cmd,scan=a.scan,log=log.name,mode=a.mode,started_unix_ns=run_id,
                 reused_metrics=cached,poll_interval_s=.4,peak_main_rss_mib=0.,peak_tree_rss_mib=0.,
                 peak_tree_pss_mib=None)
        write_json(stamp,dict(row,status="started"))
        with log.open("wb") as stream:
            child=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
            last_write=start
            while child.poll() is None:
                own,tree,pss=proc_memory(child.pid)
                row["peak_main_rss_mib"]=max(row["peak_main_rss_mib"],own/2**20)
                row["peak_tree_rss_mib"]=max(row["peak_tree_rss_mib"],tree/2**20)
                if pss is not None:
                    row["peak_tree_pss_mib"]=max(row["peak_tree_pss_mib"] or 0,pss/2**20)
                if time.perf_counter()-last_write >= 10:
                    last_write=time.perf_counter()
                    write_json(stamp,dict(row,status="running",child_pid=child.pid,elapsed_s=last_write-start))
                try:
                    child.wait(timeout=.4)
                except subprocess.TimeoutExpired:
                    pass
        row.update(returncode=child.returncode,elapsed_s=time.perf_counter()-start,
                   status="complete" if child.returncode==0 else "failed")
        write_json(stamp,row)
        if child.returncode:
            raise RuntimeError(f"DTU score failed; see {log}")
        print(json.dumps({k:row[k] for k in ("scan","mode","elapsed_s","peak_tree_rss_mib","peak_tree_pss_mib","reused_metrics")}), flush=True)
        return row


def verify(a):
    a.out.mkdir(parents=True,exist_ok=True)
    completed=[]
    for seed in a.seeds:
        cases=[("official",a.chunks[0])] + [(mode,b) for b in a.chunks for mode in a.compare_modes]
        ref=None
        for mode,chunk in cases:
            work=a.out/f"seed{seed}"/("official" if mode=="official" else f"{mode}-{chunk}")
            sub=argparse.Namespace(**{**vars(a),"mode":mode,"chunk":chunk,"seed":seed,"out":work})
            resources=run_unit(sub)
            diag=read_json(work/"dtueval-trace.json")
            m=read_json(work/"metrics.json")
            if diag["mode"]!=mode or (mode!="official" and diag["chunk"]!=chunk):
                raise ValueError("Validation path was already scored with different settings")
            evidence=dict(inputs=m["inputs"],versions=diag["versions"],raw_sample_count=diag["raw_sample_count"],
                          arrays={k:diag[k] for k in ARRAYS},metrics={k:m[k] for k in METRICS})
            if ref is None:
                ref=evidence
            if evidence!=ref:
                raise ValueError(f"Exact DTU regression in {work}")
            completed.append(dict(seed=seed,mode=mode,chunk=diag["chunk"],evidence=evidence,resources=resources))
            write_json(a.out/"validation.json",dict(complete=False,verified=completed))
    write_json(a.out/"validation.json",dict(complete=True,verified=completed))


def batch(a):
    i,n=map(int,a.shard.split("/"))
    if not 0<=i<n:
        raise ValueError("Shard must be I/N with zero-based I<N")
    units=[(s,stage,g) for s in a.scans for stage in a.stages
           for g in (("native",*GROUPS) if stage=="final" else GROUPS)]
    if len(set(units))!=len(units):
        raise ValueError("Duplicate score units")
    assigned=units[i::n]
    identity=dict(scans=a.scans,stages=a.stages,shard=a.shard,mode=a.mode,chunk=a.chunk,
                  evaluator=sha(a.eval_script),dataset=str(a.dataset.resolve()))
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
    folder=a.root/"runs"/"round2_matcha"/"score-progress"/key
    with stability.writer(folder):
        rows=[]
        ledger=folder/"summary.json"
        # This file is an atomic snapshot of the latest pass. Prior unit logs remain archived.
        def snapshot():
            complete=len(rows)==len(assigned) and all(r["status"] in ("complete","cached") for r in rows)
            write_json(ledger,dict(identity=identity,expected=assigned,progress=rows,complete=complete))
            return complete
        snapshot()
        for scan,stage,group in assigned:
            row=dict(scan=scan,stage=stage,group=group,status="started")
            rows.append(row)
            snapshot()
            try:
                process_batch_unit(a,row)
            except (RuntimeError,ValueError,OSError) as exc:
                row.update(status="failed",error=str(exc))
                print("failed",row,flush=True)
            snapshot()
        if not snapshot():
            raise RuntimeError(f"Incomplete score shard; see {ledger}")


def process_batch_unit(a,row):
    scan,stage,group=(row[key] for key in ("scan","stage","group"))
    scene=a.root/"e2"/f"scan{scan}"
    path=(scene/"initial_meshes"/(group+".ply") if stage=="initial" else
          scene/"final_meshes"/group/"tetra_mesh_binary_search_7.ply")
    out=scene/"metrics"/stage/group
    if not path.is_file():
        row.update(status="missing_mesh",mesh=str(path))
        print("missing mesh",scan,stage,group,path,flush=True)
        return
    unit=argparse.Namespace(**{**vars(a),"scan":scan,"mesh":path,"out":out,"seed":23})
    resource=run_unit(unit)
    metrics=out/"metrics.json"
    result=read_json(metrics)
    row.update(status="cached" if resource["reused_metrics"] else "complete",mesh=str(path),
               mesh_sha256=result["inputs"]["mesh"],metrics=str(metrics),metrics_sha256=sha(metrics),
               sampled_tree_rss_mib=resource["peak_tree_rss_mib"],elapsed_s=resource["elapsed_s"],
               has_array_trace=(out/"dtueval-trace.json").is_file(),
               **{k:result[k] for k in METRICS})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest="stage",required=True)
    for key in ("score","_worker","verify","batch"):
        cmd=sp.add_parser(key)
        cmd.add_argument("--dataset",required=True,type=Path)
        cmd.add_argument("--eval-script",required=True,type=Path)
        cmd.add_argument("--workers",type=int,default=2)
        if key!="batch":
            cmd.add_argument("--out",required=True,type=Path)
            cmd.add_argument("--scan",required=True,type=int)
            cmd.add_argument("--mesh",required=True,type=Path)
        if key!="verify":
            cmd.add_argument("--mode",choices=("official","block","live"),default="live")
            cmd.add_argument("--chunk",type=int,default=8192)
            if key!="batch":
                cmd.add_argument("--seed",type=int,default=23)
        else:
            cmd.add_argument("--chunks",nargs="+",type=int,default=[4096])
            cmd.add_argument("--seeds",nargs="+",type=int,default=[23])
            cmd.add_argument("--compare-modes",nargs="+",choices=("block","live"),default=["live"])
        if key=="batch":
            cmd.add_argument("--root",type=Path,required=True)
            cmd.add_argument("--scans",type=int,nargs="+",choices=SCANS,default=SCANS)
            cmd.add_argument("--stages",nargs="+",choices=("initial","final"),default=("initial","final"))
            cmd.add_argument("--shard",default="0/1")
    a=p.parse_args()
    if a.workers<1 or min(getattr(a,"chunks",[getattr(a,"chunk",1)]))<1:
        p.error("positive workers and chunks are required")
    {"score":run_unit,"_worker":evaluate,"verify":verify,"batch":batch}[a.stage](a)


if __name__=="__main__":
    main()

