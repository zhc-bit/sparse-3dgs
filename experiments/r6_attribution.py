"""Input-frozen removal counterfactuals and independent post-freeze ray replay."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import r6_library as lib
from . import real_anchor_surface as s
from .r4_a1_face_baselines import select_area, verify_geometry

D=(lib.R/"attrib").resolve()
if lib.R not in D.parents:
    raise ValueError("Output must be below R6")
UV=np.indices((256,256))[::-1].reshape(2,-1).T
THREADS=2
MATERIAL=("g_count","g_area","g_guard","g_pair2225","g_pair2228","g_pair2528","g_three","g_sameface")


def same_identity(scene,v,n):
    z,id0,_=s.cast(scene,s.raw_rays(v,UV),THREADS)
    rays=v["raster_rays"].reshape(-1,6)
    i=np.flatnonzero(v["mapped_valid"].ravel()&np.isfinite(rays).all(1))
    t,idx,_=s.cast(scene,rays[i],THREADS)
    e=v["w2c"]
    pts=rays[i,:3]+rays[i,3:]*t[:,None]
    p=(pts@e[:3,:3].T+e[:3,3])@v["K"].T
    d=p[:,2]
    near=np.linalg.norm(p[:,:2]/d[:,None]-UV[i],axis=1)<=.5
    a=v["alpha"].ravel()[i]
    m=v["median_m"].ravel()[i]
    ok=(idx==id0[i])&(idx>=0)&near&(np.abs(d-z[i])<=.005)&(a>=.5)&(a<=1.00001)&np.isfinite(m)&(m-d>.020)
    return np.bincount(idx[ok],minlength=n)>0


def setup(n):
    key=f"scan{n}"
    folder=lib.R/"controls"/key
    stage=lib.R/"6A"/key/"local/staging"/key
    path,views,h=s.load_input(stage/"derived-r3",n)
    seal=s.verify_seal(folder,h)
    out=D/key
    out.mkdir(parents=True,exist_ok=True)
    frozen=out/"frozen.json"
    if frozen.exists():
        old=s.read(frozen)
        if old["source"]!=h or old["code"]!=s.sha(Path(__file__)):
            raise ValueError("Previous attribution freeze differs")
        return
    s.verified(lib.R4/"continuation-control"/key/"parent7000"/lib.M,seal["mesh"])
    variant=s.read(stage/"variant-inputs.json")["identity"]
    cloud=lib.checked(Path(variant["cloud_path"]))
    s.verified(cloud,variant["cloud_sha256"])
    expected=lib.R4/"replay-optimizer"/key/"point_cloud/iteration_7000/point_cloud.ply"
    mesh,scene=s.mesh_scene(path,THREADS)
    t=np.asarray(mesh.triangles)
    v=np.asarray(mesh.vertices)
    with np.load(folder/"votes.npz") as z:
        bits=z["gaussian_view_bits"]
        veto=z["gaussian_protected"]
        anchors=z["anchor_protected"]
    g=np.isin(bits,[3,5,6,7])&~veto
    with np.load(folder/"gaussian/removed_face_ids.npz") as f:
        if not np.array_equal(np.flatnonzero(g),f["original_triangle_ids"]):
            raise ValueError("Gaussian selection did not reproduce")
    counts=np.zeros(len(t),np.int64)
    strict=np.zeros(len(t),np.uint8)
    for cid in s.VIEWS:
        view=views[cid]
        _,ids,_=s.cast(scene,s.raw_rays(view,UV),THREADS)
        counts+=np.bincount(ids[ids>=0],minlength=len(t))
        strict+=same_identity(scene,view,len(t))
    visible=np.flatnonzero(counts)
    order=visible[np.lexsort((visible,-counts[visible]))]
    xyz=v[t[order]]
    area=np.zeros(len(t))
    area[order]=np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)*.5
    target=float(area[g].sum())
    if not np.isclose(target,seal["arms"]["gaussian"]["removed_area_m2"],atol=1.e-10):
        raise ValueError("Gaussian area changed")
    def mask(ids):
        result=np.zeros(len(t),bool)
        result[ids]=True
        return result
    hits=mask(order[:int(g.sum())])
    pool=dict(A0=np.zeros_like(g),gaussian=g,g_count=hits,g_area=mask(select_area(order,area[order],target)),
              g_guard=g&~anchors,g_vetoed=g&anchors,g_pair2225=g&((bits&3)==3),
              g_pair2228=g&((bits&5)==5),g_pair2528=g&((bits&6)==6),g_three=g&(bits==7),
              g_sameface=g&(strict>=2),g_overlap=g&hits,g_unique=g&~hits,h_unique=hits&~g,g_union=g|hits)
    top=order[g[order]][:3]
    for j,f in enumerate(top):
        pool[f"one{j}"]=mask([f])
        pool[f"restore{j}"]=g&~mask([f])
    records={}
    existing={}
    for label,remove in pool.items():
        ids=np.flatnonzero(remove)
        keysha=hashlib.sha256(ids.tobytes()).hexdigest()
        info=dict(removed=len(ids),area_m2=float(area[ids].sum()),input_hits=int(counts[ids].sum()),
                  protected_faces=int(anchors[ids].sum()),ids_sha256=keysha)
        if label in ("A0","gaussian"):
            name="original" if label=="A0" else "gaussian"
            info.update(path=str(folder/name/"mesh.ply"),sha=seal["arms"][name]["mesh_sha256"])
        elif label in MATERIAL:
            if keysha in existing:
                info.update(existing[keysha])
            else:
                sha=s.write_arm(mesh,path,out/label,remove)
                info.update(path=str(out/label/"mesh.ply"),sha=sha)
        if "path" in info:
            existing[keysha]=dict(path=info["path"],sha=info["sha"])
        records[label]=info
    s.npz_atomic(out/"ids.npz",**{k:np.flatnonzero(a) for k,a in pool.items()})
    rec=dict(scan=n,source=h,parent=seal["mesh"],cloud=str(cloud),cloud_sha=variant["cloud_sha256"],
             iteration=variant["iteration"],matches_replay_cloud=s.sha(expected)==variant["cloud_sha256"] if expected.exists() else None,
             code=s.sha(Path(__file__)),top_by_input_hits=top.tolist(),records=records,ids_sha=s.sha(out/"ids.npz"),
             status="Input-only negative and positive controls. Ray-only arms require post-freeze scoring.")
    s.put(frozen,rec)
    print("ATTR",n,"gaussian",records["gaussian"],"overlap",records["g_overlap"],"cloud",rec["matches_replay_cloud"],flush=True)


def index():
    extra={}
    for n in lib.N:
        key=f"scan{n}"
        arms=s.read(D/key/"frozen.json")["records"]
        extra[key]={a:str(s.verified(lib.checked(Path(arms[a]["path"])),arms[a]["sha"])) for a in MATERIAL}
    s.put(D/"extra.json",extra)


def hits(scene,rays):
    import open3d as o3d
    groups=[]
    for start in range(0,len(rays),32768):
        piece=np.ascontiguousarray(rays[start:start+32768],np.float32)
        a=scene.list_intersections(o3d.core.Tensor(piece),nthreads=THREADS)
        groups.append((a["ray_ids"].numpy().astype(np.int64)+start,
                       a["primitive_ids"].numpy().astype(np.int64),a["t_hit"].numpy().astype(float)*1000.))
    return tuple(np.concatenate(arr) for arr in zip(*groups))


def masked_depth(packet,mask,num,near=0.):
    ids,face,z=packet
    accepted=(z>near)&np.isfinite(z)&~mask[face]
    out=np.full(num,np.inf)
    np.minimum.at(out,ids[accepted],z[accepted])
    return np.where(np.isfinite(out),out,np.nan)


def discrepancy(x,y):
    common=np.isfinite(x)&np.isfinite(y)
    diff=np.abs(x[common]-y[common])
    return dict(missing=int((np.isfinite(x)!=np.isfinite(y)).sum()),drift_gt_0p01mm=int((diff>.01).sum()),
                max_delta_mm=float(diff.max(initial=0.)))


def loss(y,z):
    return np.minimum(lib.measures(y,z),200.)


def paired(y,z,z2):
    a=lib.measures(y,z)
    b=lib.measures(y,z2)
    gain=np.minimum(a,200.)-np.minimum(b,200.)
    hit=np.isfinite(z)
    new=np.isfinite(z2)
    row=dict(L200=float(loss(y,z2).mean()),gain=float(gain.mean()),**lib.compare(a,b),
               old_hit_to_miss=int((hit&~new).sum()),old_miss_to_hit=int((~hit&new).sum()),
               nearer_gt_0p01mm=int((z2<z-.01).sum()),farther_gt_0p01mm=int((z2>z+.01).sum()),
               worse_rays=int((gain<-.01).sum()),better_rays=int((gain>.01).sum()),
               harm_mm=float(np.maximum(-gain,0.).mean()))
    for name,m in (("lt200",z<200.),("200to400",(z>=200.)&(z<400.)),("ge400",z>=400.)):
        row["gain_"+name]=float(gain[m].sum()/len(y))
        row["n_"+name]=int(m.sum())
    return row


def score(n):
    key=f"scan{n}"
    out=D/key
    record=s.read(out/"frozen.json")
    if record["code"]!=s.sha(Path(__file__)):
        raise ValueError("Attribution code changed")
    records=record["records"]
    original=lib.checked(Path(records["A0"]["path"]))
    mesh,scene=s.mesh_scene(s.verified(original,record["parent"]),THREADS)
    tri=np.asarray(mesh.triangles)
    vertices=np.asarray(mesh.vertices)
    _,views,h=s.load_input(lib.R/"6A"/key/"local/staging"/key/"derived-r3",n)
    if h!=record["source"]:
        raise ValueError("Input changed")
    anchor_rays=np.concatenate([s.raw_rays(v,v["anchor_uv"]) for v in views.values()])
    anchor_z=np.concatenate([v["anchor_z_m"] for v in views.values()])*1000.
    a0=s.cast(scene,anchor_rays,THREADS)[0]*1000.
    trusted=np.abs(a0-anchor_z)<=5.
    anchor_packet=hits(scene,anchor_rays)
    y=[]
    rays=[]
    for cid in lib.HELD:
        gt=lib.pfm_source(lib.R1,lib.R2/"data/frozen-surface-truth",n,cid)[0].ravel()
        use=np.isfinite(gt)&(gt>0)
        camera=lib.camera(lib.R1/"data"/key/"cameras.npz",n,cid)
        y.append(gt[use])
        rays.append(s.raw_rays(camera,UV)[use])
    y=np.concatenate(y)
    rays=np.vstack(rays)
    if len(y)!=dict(zip(lib.N,[235653,208446,227972,176424]))[n]:
        raise ValueError("Different evaluation rays")
    packet=hits(scene,rays)
    parent,first,_=s.cast(scene,rays,THREADS)
    parent*=1000.
    near=masked_depth(packet,np.zeros(len(tri),bool),len(y),200.)
    outputs={}
    actual={}
    rows=[]
    full={}
    cache={}
    with np.load(s.verified(out/"ids.npz",record["ids_sha"])) as ids:
        for arm,entry in records.items():
            indices=ids[arm]
            if hashlib.sha256(indices.tobytes()).hexdigest()!=entry["ids_sha256"]:
                raise ValueError("Removal list changed")
            remove=np.zeros(len(tri),bool)
            remove[indices]=True
            ray_only=masked_depth(packet,remove,len(y))
            clipped=masked_depth(packet,remove,len(y),200.)
            depth=ray_only
            if "path" in entry:
                path=s.verified(lib.checked(Path(entry["path"])),entry["sha"])
                if entry["sha"] not in cache:
                    if arm=="A0":
                        fresh=parent
                    else:
                        verify_geometry(path,vertices,tri,remove)
                        m,live=s.mesh_scene(path,THREADS)
                        fresh=s.cast(live,rays,THREADS)[0]*1000.
                        del m,live
                    cache[entry["sha"]]=fresh
                depth=cache[entry["sha"]]
                actual[arm]=dict(serialized_vs_intersection=discrepancy(depth,ray_only))
                ref=lib.R/"score-cache"/key/(entry["sha"]+".npz")
                if ref.exists():
                    with np.load(ref) as data:
                        actual[arm]["fresh_vs_previous"]=discrepancy(depth,data["depth_mm"])
            z=masked_depth(anchor_packet,remove,len(a0))
            row=dict(scan=n,arm=arm,ply=int("path" in entry),removed=entry["removed"],
                     area_m2=entry["area_m2"],protected_faces=entry["protected_faces"],
                     pins=int(trusted.sum()),pin_breaks=int((trusted&~(np.abs(z-anchor_z)<=5.)).sum()),
                     pinned_shift=int((trusted&~(np.abs(z-a0)<=.2)).sum()),
                     near200_L200=float(loss(y,clipped).mean()),near200_gain=float((loss(y,near)-loss(y,clipped)).mean()),
                     **paired(y,parent,depth))
            rows.append(row)
            full[arm]=depth
            outputs[arm]=row
    g=full["gaussian"]
    gain=loss(y,parent)-loss(y,g)
    valid=first>=0
    per_face=np.bincount(first[valid],weights=gain[valid],minlength=len(tri))/len(y)
    details=[]
    for i,f in enumerate(record["top_by_input_hits"]):
        details.append(dict(face=f,net_gain_mm=float(per_face[f]),rays=int((first==f).sum()),
                            singleton_gain_mm=outputs[f"one{i}"]["gain"],
                            add_back_cost_mm=outputs["gaussian"]["gain"]-outputs[f"restore{i}"]["gain"]))
    s.npz_atomic(out/"independent-depth.npz",gt_mm=y,raw_first_face=first,per_face_gain_mm=per_face,**full)
    lib.table(out/"diagnostic.csv",rows)
    s.put(out/"diagnostic.json",dict(scan=n,freeze=s.sha(out/"frozen.json"),recast=actual,top=details,metrics=outputs,
          notes="Ply=0 is a ray counterfactual, not an exported mesh. Near clipping discards intersections up to 200 mm."))
    print("RECAST",n,outputs["gaussian"],actual["gaussian"],flush=True)


def report():
    groups={}
    rows=[]
    for n in lib.N:
        for a,row in s.read(D/f"scan{n}"/"diagnostic.json")["metrics"].items():
            groups.setdefault(a,[]).append(row)
            rows.append(row)
    summary=[]
    for a,data in groups.items():
        row=dict(arm=a,**{k:float(np.mean([x[k] for x in data])) for k in
            ("L200","gain","near200_L200","near200_gain","gain_lt200","gain_200to400","gain_ge400","harm_mm")})
        row.update(max_H=max(x["H"] for x in data),**{k:sum(x[k] for x in data) for k in
            ("removed","protected_faces","pin_breaks","pinned_shift","new","lost","rescued","old_hit_to_miss",
             "old_miss_to_hit","nearer_gt_0p01mm","farther_gt_0p01mm")})
        summary.append(row)
        print(a,round(row["L200"],6),round(row["near200_L200"],6),row["new"],row["lost"],row["old_hit_to_miss"],row["pin_breaks"])
    lib.table(D/"summary.csv",summary)
    lib.table(D/"by-scene.csv",rows)
    s.put(D/"summary.json",summary)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("setup","score","index","report","all"))
    p.add_argument("--scan",type=int,choices=lib.N,nargs="+",default=lib.N)
    a=p.parse_args()
    if a.action in ("setup","all"):
        for n in a.scan: setup(n)
    if a.action in ("index","report","all"): index()
    if a.action in ("score","all"):
        for n in a.scan: score(n)
    if a.action in ("report","all"): report()


if __name__=="__main__":
    main()
