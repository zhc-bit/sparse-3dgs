"""Refine cached reciprocal matches without using commanded or fitted camera poses as hints."""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from e1 import readout
from e1.io import read_json, write_json, load_npz, sha
from .pose_probe import anchors, load_frames, check
from .real import save
from .video_audit import BATCHES
from .twins import pose_stats


def refine(ref, target, uv, matches):
    a,b=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (ref,target)]
    ids=np.flatnonzero(np.isfinite(matches).all(1) & readout._inside(uv,a.shape))
    dst=np.full_like(matches,np.nan)
    if len(ids):
        q,ok=readout._pair(a,b,uv[ids],matches[ids])
        if ok.any():
            ok[ok]=readout._similarity(a,b,uv[ids[ok]],q[ok])>.55
        dst[ids[ok]]=q[ok]
    return dst


def process(root, batch, out):
    probe = root / "runs" / ("pose_probe_"+batch)
    result = []
    out.mkdir(exist_ok=True,parents=True)
    for i in range(4):
        run = root / "runs" / batch / f"slot-{i}"
        scene = load_npz(root/f"cases/c{i}/input/scene.npz")
        state = read_json(run/"run.json")
        init = load_npz(run/"initial.npz")
        uv,xyz,held=anchors(scene,init)
        for key in ("control","fixed","active"):
            src = probe/f"slot{i}-{key}.npz"
            candidates = load_npz(src)["learned_tracks"]
            if key=="control":
                frames=scene["images"][1:]
            else:
                folder=run/state["policies"][key]["directory"]
                frames,digest=load_frames(folder/"clip")
                rec=read_json(src.with_suffix(".json"))
                if rec["raw"]!=sha(src) or rec["digest"]!=digest:
                    raise ValueError("Input integrity failure")
            if candidates.shape != (len(frames),len(uv),2):
                raise ValueError("Mismatch between frames and tracks")
            poses=np.full((len(frames),4,4),np.nan)
            checks=[]
            for j,im in enumerate(frames):
                q=refine(scene["images"][0],im,uv,candidates[j])
                pose,info=check(scene["K"][0],xyz,q,held)
                if pose is not None:
                    poses[j]=pose
                checks.append(info)
            save(out/f"slot{i}-{key}.npz",poses=poses)
            item=dict(slot=i,policy=key,checks=checks,source=sha(src))
            valid=np.isfinite(poses).all((1,2))
            item["valid"]=int(valid.sum())
            item["displacement_mm"]=(1000*np.linalg.norm(poses[valid,:3,3],axis=1)).tolist()
            if key!="control":
                item["audit"]=pose_stats(poses,np.asarray(read_json(folder/"command.json")["w2c"]),checks)
            result.append(item)
            write_json(out/f"slot{i}-{key}.json",item)
    summary={}
    for key in ("control","fixed","active"):
        rows=[v for v in result if v["policy"]==key]
        by_slot=[r["valid"] for r in rows]
        reasons=Counter(c["reason"] for v in rows for c in v["checks"])
        summary[key]=dict(by_slot=by_slot,valid=sum(by_slot),reasons=dict(reasons),
                          max_mm=max([n for v in rows for n in v["displacement_mm"]],default=None))
        print(batch,key,summary[key],flush=True)
    write_json(out/"summary.json",dict(summary=summary,rows=result,code=sha(__file__)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--batch",required=True,choices=[b for _,b in BATCHES]+["cami_scale025"])
    a=p.parse_args()
    process(a.root,a.batch,a.root/"runs"/("pose_refined_"+a.batch))
