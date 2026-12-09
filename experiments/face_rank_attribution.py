"""Attribute frozen edits to equal-budget geometric rankings using only the three input cameras."""
import argparse
import csv
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import real_anchor_surface as surface


POLICY=dict(views=list(surface.VIEWS),rays_per_view=256**2,pool="original face visible on at least one ray",
            budget="number of strictly joint deleted original faces",tie_break="ascending original face ID",
            area="square metres in original DTU world",occupancy="sum of first-hit pixels across three cameras",
            quality="4*sqrt(3)*area/sum(squared edge lengths)")


def triangle_measures(vertices,faces):
    p=vertices[faces];u=p[:,1]-p[:,0];v=p[:,2]-p[:,0]
    area=np.linalg.norm(np.cross(u,v),axis=1)*.5
    lengths=np.sort(np.stack([np.linalg.norm(x,axis=1) for x in (u,v,v-u)],1),axis=1)
    l,m,h=lengths.T
    cos=np.divide(m*m+h*h-l*l,2*m*h,out=np.ones(len(p)),where=m*h>0)
    angle=np.rad2deg(np.arccos(np.clip(cos,-1.,1.)))
    sq=(lengths**2).sum(1)
    quality=np.divide(4*np.sqrt(3.)*area,sq,out=np.zeros_like(area),where=sq>0)
    return area,lengths,angle,quality


def rankings(visible,values):
    ordered=visible[np.lexsort((visible,-values[visible]))]
    rank=np.zeros(len(values),np.int64)
    rank[ordered]=np.arange(1,len(ordered)+1)
    return ordered,rank


def overlap(left,right):
    a,b=set(map(int,left)),set(map(int,right))
    inter=len(a&b)
    return dict(left=len(a),right=len(b),intersection=inter,union=len(a|b),
                identical=(a==b) if a or b else None,
                jaccard=inter/len(a|b) if a or b else None,
                intersection_over_left=inter/len(a) if a else None,
                intersection_over_right=inter/len(b) if b else None)


def run(root,scan,threads):
    src=root/f"metrics/local-surface/scan{scan}";out=root/f"metrics/face-attribution/scan{scan}"
    raw,cameras,inputs=surface.load_input(root,scan)
    seal=surface.verify_seal(src,inputs)
    identity=dict(scan=scan,strict_seal=surface.sha(src/"sealed.json"),inputs=inputs,
                  original_mesh=surface.sha(raw),code=surface.sha(Path(__file__)),policy=POLICY)
    if identity["original_mesh"]!=seal["mesh"]:
        raise ValueError("Original geometry differs from submitted strict mesh")
    result=out/"overlap.json";table=out/"selected_faces.csv";evidence=out/"rankings.npz"
    if result.exists():
        cached=surface.read(result)
        if cached["inputs"]!=identity:
            raise ValueError("Changed sealed input for attribution")
        surface.verified(table,cached["table_sha256"]);surface.verified(evidence,cached["rankings_sha256"])
        return cached
    geom,scene=surface.mesh_scene(raw,threads)
    vertices=np.asarray(geom.vertices);faces=np.asarray(geom.triangles);n=len(faces)
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    counts=np.zeros((n,3),np.int32)
    for j,cid in enumerate(surface.VIEWS):
        ids=surface.cast(scene,surface.raw_rays(cameras[cid],uv),threads)[1]
        counts[:,j]=np.bincount(ids[ids>=0],minlength=n)
        if int(counts[:,j].sum())!=seal["per_view_dense"][str(cid)]["original_hit"]:
            raise ValueError(f"Input {cid} first-hit count changed")
    total=counts.sum(1)
    visible=np.flatnonzero(total)
    areas=np.zeros(n)
    for start in range(0,len(visible),65536):
        ids=visible[start:start+65536]
        a,_,_,_=triangle_measures(vertices,faces[ids]);areas[ids]=a
    ordered_area,rank_area=rankings(visible,areas)
    ordered_hits,rank_hits=rankings(visible,total)
    selection={}
    for label in ("anchor_gaussian","gaussian"):
        with np.load(src/label/"removed_face_ids.npz",allow_pickle=False) as d:
            chosen=d["original_triangle_ids"]
        if (len(chosen)!=seal["arms"][label]["removed"] or len(np.unique(chosen))!=len(chosen)
                or np.any((chosen<0)|(chosen>=n)) or np.any(total[chosen]<=0)):
            raise ValueError("Strictly removed face outside the visible candidate pool")
        selection[label]=chosen
    k=len(selection["anchor_gaussian"])
    selection.update(area_top_k=ordered_area[:k],hits_top_k=ordered_hits[:k])
    overlaps={a+"__"+b:overlap(selection[a],selection[b]) for a,b in combinations(selection,2)}
    picked=np.unique(np.concatenate(list(selection.values()))).astype(np.int64)
    area,lengths,angle,quality=triangle_measures(vertices,faces[picked])
    selected={name:set(map(int,items)) for name,items in selection.items()}
    cols=("face_id","area_m2","area_rank","total_pixels","occupancy_rank","view22","view25","view28",
          "short_edge_m","middle_edge_m","long_edge_m","min_angle_deg","quality",*selection)
    out.mkdir(parents=True,exist_ok=True)
    joint_rows=[]
    with NamedTemporaryFile(mode="w",encoding="utf8",newline="",dir=out,delete=False) as csvfile:
        writer=csv.writer(csvfile);writer.writerow(cols)
        for i,x in enumerate(picked):
            row=[int(x),float(area[i]),int(rank_area[x]),int(total[x]),int(rank_hits[x]),
                 *map(int,counts[x]),*map(float,lengths[i]),float(angle[i]),float(quality[i]),
                 *[int(x in items) for items in selected.values()]]
            writer.writerow(row)
            if x in selected["anchor_gaussian"]:
                joint_rows.append(dict(zip(cols,row)))
        csvfile.flush();os.fsync(csvfile.fileno());tmp=csvfile.name
    os.replace(tmp,table)
    surface.npz_atomic(evidence,original_face_ids=visible,area_m2=areas[visible],hits_22_25_28=counts[visible],
                       area_rank=rank_area[visible],occupancy_rank=rank_hits[visible],**selection)
    rec=dict(inputs=identity,budget=k,zero_budget=(k==0),source_faces=n,visible_faces=len(visible),
             hit_pixels_by_view=counts.sum(0).tolist(),selected_counts={a:len(x) for a,x in selection.items()},
             overlap=overlaps,joint_faces=joint_rows,table_sha256=surface.sha(table),
             rankings_sha256=surface.sha(evidence))
    surface.put(result,rec)
    return rec


def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--scan",type=int,choices=surface.DEV+surface.SEEN,required=True)
    parser.add_argument("--threads",type=int,default=3)
    args=parser.parse_args()
    if args.threads<=0:
        parser.error("Use positive worker count")
    root=args.run.resolve(strict=True);d=root/f"metrics/face-attribution/scan{args.scan}";d.mkdir(parents=True,exist_ok=True)
    with (d/"audit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        r=run(root,args.scan,args.threads)
        print(json.dumps({k:r[k] for k in ("budget","visible_faces","selected_counts","overlap","joint_faces")}),
              flush=True)


if __name__=="__main__":
    main()
