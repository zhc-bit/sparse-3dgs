"""Replay final standard and/or shared exported PLY on the source rays only.

One row per expanded native A3 event. Assignment to a task uses the nearest
measured working pixel within 3 px. Unique projected pixels are meaningful
per camera; they are not a claim of unique scene-wide surface area.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from . import real_anchor_surface as io
from .r4_evidence_intervals import SERVER_ROOT, inside
from .r4_c4_local_mesh import subsequent_depth


TOL=.0002
THREADS=2
TAGS=("active_near","protected")


def inverse(view,xy):
    rows=np.argwhere(view["mapped_valid"])
    mapped=view["raster_xy"][rows[:,0],rows[:,1]]
    by_xy={tuple(k):r for k,r in zip(mapped,rows)}
    rc=np.asarray([by_xy[tuple(p)] for p in xy],dtype=np.int64).reshape(-1,2)
    return rc[:,::-1].copy(),np.ascontiguousarray(view["raster_rays"][rc[:,0],rc[:,1]],np.float32)


def first_and_second(scene,rays):
    z,faces,normal=io.cast(scene,rays,THREADS)
    z2=subsequent_depth(scene,rays,z,THREADS)
    return z,faces,normal,np.where(np.isfinite(z2),z2,np.nan)


def within(z,lo,hi):
    return np.isfinite(z)&(lo<=z)&(z<=hi)


def event_changes(old,new,lo,hi,g_before,g_after):
    old_ok=within(old,lo,hi)
    new_ok=within(new,lo,hi)
    return dict(M_parent_ok=old_ok,M_new_ok=new_ok,M_repaired=~old_ok&new_ok,
                M_broken=old_ok&~new_ok,G_parent_ok=g_before,G_new_ok=g_after,
                G_repaired=~g_before&g_after,G_broken=g_before&~g_after,
                both_parent_wrong=~old_ok&~g_before,both_repaired=(~old_ok&~g_before)&new_ok&g_after)


def channel(z):
    return float(z)*1000 if np.isfinite(z) else None


def footprint(view,refs,old,new):
    from scipy.spatial import cKDTree
    grid=np.indices((256,256))[::-1].reshape(2,-1).T
    rays=io.raw_rays(view,grid)
    z,f,n=io.cast(old,rays,THREADS)
    z2,_,_=io.cast(new,rays,THREADS)
    changed=(np.isfinite(z)!=np.isfinite(z2))|(np.abs(z-z2)>TOL)
    distances,nearest=cKDTree(refs).query(grid)
    residual=changed&(distances>3.)
    region=changed&~residual
    counts=np.bincount(nearest[region],minlength=len(refs))
    area_id=np.unique(f[region&(f>=0)])
    cosine=np.abs((n*rays[:,3:]).sum(1))
    # Integrate the front surface Jacobian only away from grazing incidence.
    valid=(cosine>.05)&np.isfinite(z)&region
    area=z[valid]**2/np.linalg.det(view["K"])/cosine[valid]*1e6
    mm=np.bincount(nearest[valid],weights=area,minlength=len(refs))
    return counts,mm,dict(changed_px=int(changed.sum()),within_3px=int(region.sum()),
                           outside_3px=int(residual.sum()),silhouette_change=int((np.isfinite(z)!=np.isfinite(z2)).sum()),
                           assigned_parent_area_mm2=float(mm.sum()),jacobian_valid_px=int(valid.sum()),
                           parent_faces_touched=len(area_id)),dict(parent=z,after=z2,mask=changed)


def view_report(cid,raw,ev,fixed,final,scene0,scene1,ledger,tag,scan,arrays):
    name=str(cid)
    prefixes=[f"{cid}_{x}_" for x in TAGS]
    value=lambda k:np.concatenate([fixed[p+k] for p in prefixes])
    post=lambda k:np.concatenate([final[p+k] for p in prefixes])
    xy=value("xy")
    working,nr=inverse(raw,xy)
    depth,face,_,second=first_and_second(scene0,nr)
    updated,newface,_,nextsecond=first_and_second(scene1,nr)
    lo,hi=value("lower"),value("upper")
    start,end=value("parent_lower_mass"),value("parent_upper_mass")
    low,high=post("lower_mass"),post("upper_mass")
    floor=value("band_floor")
    flag=event_changes(depth,updated,lo,hi,(start<=.050002)&(end-start>=floor-2e-6),
                        (low<=.050002)&(high-low>=floor-2e-6))
    counts,areas,rec,field=footprint(raw,working,scene0,scene1)
    arrays.update({tag+"_"+name+"_"+k:v for k,v in field.items()})
    arrays.update({tag+"_"+name+"_native_"+k:v for k,v in dict(ray=nr,
            z=depth,z2=second,face=face,after=updated,after2=nextsecond,after_face=newface).items()})
    all_rays=io.raw_rays(ev,ev["anchor_uv"])
    before,_,_=io.cast(scene0,all_rays,THREADS)
    after,_,_=io.cast(scene1,all_rays,THREADS)
    protected=within(before,ev["lower_z_m"],ev["upper_z_m"])
    held=within(after,ev["lower_z_m"],ev["upper_z_m"])
    shift=(np.abs(after-before)>TOL)|(np.isfinite(before)!=np.isfinite(after))
    pins=dict(all_measured=len(before),parent_in_band=int(protected.sum()),
              moved_protected=int((protected&shift).sum()),new_violations=int((protected&~held).sum()),
              newly_in_band=int((~protected&held).sum()),all_changed=int(shift.sum()))
    tracks,initial=value("track_id"),value("is_original_a2")
    num=len(fixed[prefixes[0]+"xy"])
    for i in range(len(xy)):
        ledger.append(dict(scan=scan,export=tag,camera=cid,task=str(tracks[i]),
                           role=TAGS[int(i>=num)],original_slot=int(initial[i]),
                           native_x=int(xy[i,0]),native_y=int(xy[i,1]),
                           parent_face=int(face[i]),export_face=int(newface[i]),
                           lower_mm=channel(lo[i]),upper_mm=channel(hi[i]),
                           old_mm=channel(depth[i]),new_mm=channel(updated[i]),
                           old_second_mm=channel(second[i]),new_second_mm=channel(nextsecond[i]),
                           G_old_pre=float(start[i]),G_old_band=float(end[i]-start[i]),
                           G_new_pre=float(low[i]),G_new_band=float(high[i]-low[i]),
                           assigned_changed_px=int(counts[i]),valid_parent_area_mm2=float(areas[i]),
                           **{k:int(v[i]) for k,v in flag.items()}))
    return dict(footprint=rec,pins=pins,events={key:int(value.sum()) for key,value in flag.items()},
                n_events=len(xy))


def execute(args):
    run=args.run
    proto=io.read(run/"protocol.json")
    scan=int(proto["scan"])
    if scan not in io.DEV or io.sha(args.parent_mesh)!=proto["parent_mesh_sha256"]:
        raise ValueError("Expected the parent mesh pinned at training")
    receipt=io.read(run/"complete.json")
    p=io.verified(run/"fixed-input-events.npz",receipt["fixed_events_sha256"])
    fixed=np.load(p,allow_pickle=False)
    final=np.load(run/"final-input-events.npz",allow_pickle=False)
    folder=args.source/"inputs"/f"scan{scan}"
    evdir=args.evidence/f"scan{scan}"
    src=io.read(io.verified(folder/"inputs.json",proto["r3_inputs_sha256"]))
    ev=io.read(io.verified(evdir/"evidence.json",proto["evidence_sha256"]))
    cams={}
    for cid in io.VIEWS:
        p=src["views"][str(cid)]
        q=ev["views"][str(cid)]
        views=io.verified(inside(io.source_path(folder,p["file"]),SERVER_ROOT),p["sha256"])
        measurements=io.verified(inside(evdir/q["file"],SERVER_ROOT),q["sha256"])
        with np.load(views,allow_pickle=False) as v,np.load(measurements,allow_pickle=False) as w:
            cams[cid]=({k:v[k] for k in ("w2c","K","mapped_valid","raster_xy","raster_rays")},
                       {k:w[k] for k in ("w2c","K","anchor_uv","lower_z_m","upper_z_m")})
    original,scene0=io.mesh_scene(args.parent_mesh,THREADS)
    del original
    outputs={}
    ledger=[]
    record={}
    for tag,path in (("standard",args.mesh),("shared",args.shared)):
        if path is None:
            continue
        mesh,scene=io.mesh_scene(path,THREADS)
        camscores={str(c):view_report(c,*cams[c],fixed,final,scene0,scene,ledger,tag,scan,record) for c in io.VIEWS}
        summary={k:sum(s["events"][k] for s in camscores.values()) for k in camscores["22"]["events"]}
        bad=sum(s["pins"]["new_violations"] for s in camscores.values())
        drifts=sum(s["pins"]["moved_protected"] for s in camscores.values())
        outputs[tag]=dict(path=str(path),sha256=io.sha(path),events=summary,pinned_new_violations=bad,
                        pinned_drift=drifts,views=camscores,
                        projected_footprint_px=sum(s["footprint"]["changed_px"] for s in camscores.values()),
                        source_pass=not (bad or drifts or summary["G_broken"] or summary["M_broken"]))
        print(scan,proto["arm"],tag,"moved pins",drifts,"violated pins",bad,
              "joint repairs",summary["both_repaired"],"of",summary["both_parent_wrong"],flush=True)
        del mesh,scene
    io.npz_atomic(args.out/"source-maps.npz",**record)
    tmp=args.out/"event-ledger.csv.partial"
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    os.replace(tmp,args.out/"event-ledger.csv")
    io.put(args.out/"surface-audit.json",dict(scan=scan,run=str(run),arm=proto["arm"],frontend=proto["frontend"],
           source_sha256=io.sha(Path(__file__)),checkpoint_receipt_sha256=io.sha(run/"complete.json"),
           export=outputs,all_events_sha256=io.sha(args.out/"event-ledger.csv"),
           replay_sha256=io.sha(args.out/"source-maps.npz"),source_only=True,
           scope="Native rays for intervals, raw pixels for pinned mesh motion, 256 crop for projected footprint. "
                 "Area estimated on parent above 0.05 incidence cosine. No independent geometric merit is implied."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("run","source","evidence","parent-mesh","mesh","shared","out"):
        p.add_argument("--"+k,type=Path,required=k not in ("mesh","shared"))
    cfg=p.parse_args()
    if not cfg.mesh and not cfg.shared:
        p.error("Supply --mesh and/or --shared")
    for k,v in vars(cfg).items():
        if v is None:
            continue
        path=v.resolve(strict=k!="out")
        if SERVER_ROOT not in path.parents:
            p.error("Use paths within VRLab")
        setattr(cfg,k,path)
    if cfg.out.exists() and any(cfg.out.iterdir()):
        p.error("Use a fresh output folder")
    cfg.out.mkdir(parents=True,exist_ok=True)
    execute(cfg)


if __name__=="__main__":
    main()
