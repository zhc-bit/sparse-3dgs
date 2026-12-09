"""Freeze actual local triangle removals using only the three in-sample images and their Gaussian render."""
import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

import numpy as np

from .ray_error_decomposition import put, sha


VIEWS = (22, 25, 28)
DEV = (24, 37, 40, 106)
SEEN = (55, 63, 65, 69, 83, 97)
ARMS = ("original", "backface", "gaussian", "anchor_gaussian")
PROTOCOL = dict(views=list(VIEWS), reference_track_camera=25, anchor_near_mm=5.,
                front_gap_mm=20., alpha_min=.5, gaussian_raster_agreement_mm=5.,
                gaussian_raster_alignment_px=.5, distinct_measured_tracks=2,
                distinct_anchor_cameras=2, distinct_gaussian_cameras=2,
                protection="any verified input anchor within 5mm; any trusted Gaussian median within 5mm",
                face_unit="original triangle first hit; no dilation or connected-component deletion",
                arms=list(ARMS), input_sources="22,25,28 RGB-derived triangulation plus fitted Gaussians only")


def read(path):
    return json.loads(path.read_bytes())


def verified(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return path


def npz_atomic(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name+".partial-", delete=False) as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def source_path(directory, filename):
    path = Path(filename)
    return path if path.is_absolute() else directory/path


def load_input(root, scan):
    d = root/"inputs"/f"scan{scan}"
    manifest = d/"inputs.json"
    spec = read(manifest)
    path = verified(source_path(d, spec["mesh"]), spec["mesh_sha256"])
    views = {}
    for camera in VIEWS:
        entry = spec["views"][str(camera)]
        f = verified(source_path(d, entry["file"]), entry["sha256"])
        with np.load(f, allow_pickle=False) as a:
            keys = ("K","w2c","median_m","alpha","mapped_valid","raster_rays",
                    "anchor_uv","anchor_z_m","anchor_xyz_world_m","anchor_sides","side_ids","anchor_side_uv")
            views[camera] = {k:a[k] for k in keys}
        v = views[camera]
        if (v["median_m"].shape != (256,256) or v["alpha"].shape != (256,256)
                or v["mapped_valid"].shape != (256,256) or v["raster_rays"].shape != (256,256,6)
                or v["K"].shape != (3,3) or v["w2c"].shape != (4,4)
                or v["anchor_uv"].shape != (len(v["anchor_z_m"]),2)
                or v["anchor_xyz_world_m"].shape != (len(v["anchor_z_m"]),3)
                or v["anchor_side_uv"].shape != (len(v["anchor_z_m"]),2,2)
                or sorted(v["side_ids"].tolist()) != sorted(set(VIEWS)-{camera})):
            raise ValueError(f"Invalid input arrays for camera {camera}")
        if not np.array_equal(np.isfinite(v["anchor_side_uv"]).all(2),v["anchor_sides"]):
            raise ValueError("Actual matched side pixels and presence flags disagree")
    return path, views, sha(manifest)


def raw_rays(view, uv):
    uv = np.asarray(uv, dtype=np.float64)
    e = view["w2c"]
    dirs = np.c_[uv, np.ones(len(uv))]@np.linalg.inv(view["K"]).T@e[:3,:3]
    origin = -e[:3,:3].T@e[:3,3]
    return np.ascontiguousarray(np.c_[np.broadcast_to(origin,dirs.shape),dirs], dtype=np.float32)


def mesh_scene(path, threads):
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(path))
    if (not len(mesh.triangles) or not np.isfinite(np.asarray(mesh.vertices)).all()):
        raise ValueError("Empty or invalid triangle mesh")
    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return mesh, scene


def cast(scene, rays, threads):
    import open3d as o3d
    if not len(rays):
        return np.empty(0), np.empty(0,dtype=np.int64), np.empty((0,3))
    data = scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays,np.float32)), nthreads=threads)
    t = data["t_hit"].numpy().astype(np.float64)
    ids = data["primitive_ids"].numpy().astype(np.int64)
    good = np.isfinite(t) & (t > 0.)
    return np.where(good,t,np.nan), np.where(good,ids,-1), data["primitive_normals"].numpy()


def dense_votes(scene, camera, nfaces, threads):
    uv = np.indices((256,256))[::-1].reshape(2,-1).T
    rays = raw_rays(camera, uv)
    t, idx, normals = cast(scene,rays,threads)
    viewing = np.einsum("ij,ij->i",rays[:,3:],normals)
    hit = idx>=0
    render_rays = camera["raster_rays"].reshape(-1,6)
    inside = camera["mapped_valid"].astype(bool).ravel() & np.isfinite(render_rays).all(1)
    z = np.full(len(rays),np.nan)
    uv_gap = np.full(len(rays),np.inf)
    tt, _, _ = cast(scene,render_rays[inside],threads)
    finite = np.isfinite(tt)
    slots = np.flatnonzero(inside)[finite]
    if len(slots):
        points = render_rays[slots,:3] + tt[finite,None]*render_rays[slots,3:]
        e = camera["w2c"]
        xc = points@e[:3,:3].T + e[:3,3]
        z[slots] = xc[:,2]
        p = xc@camera["K"].T
        uv_gap[slots] = np.linalg.norm(p[:,:2]/p[:,2,None]-uv[slots],axis=1)
    alpha, med = camera["alpha"].ravel(), camera["median_m"].ravel()
    aligned = hit & inside & (uv_gap <= .5) & (np.abs(z-t)<=.005)
    trustworthy = aligned & (alpha>=.5) & (alpha<=1.00001) & np.isfinite(med) & (med>0)
    def touched(mask):
        present = np.zeros(nfaces,bool)
        present[idx[mask]] = True
        return present
    return (touched(hit & (viewing>0)), touched(hit & (viewing<0)),
            touched(trustworthy & (med-z>.020)), touched(trustworthy & (abs(med-z)<=.005)),
            dict(original_hit=int(hit.sum()), physically_aligned=int(aligned.sum()),
                 gaussian_opaque_finite=int(trustworthy.sum())))


def triangulated_votes(scene, views, nfaces, threads):
    protected = np.zeros(nfaces,bool)
    back_mask = np.zeros(nfaces,np.uint8)
    track_hits = []
    counts = {}
    reference = views[25]
    n = len(reference["anchor_z_m"])
    for bit, cid in enumerate(VIEWS):
        v = views[cid]
        # Protect anchors triangulated from this image as reference, beyond the fixed track set used to propose.
        local_z, local_face, _ = cast(scene,raw_rays(v,v["anchor_uv"]),threads)
        supports = (local_face>=0) & (abs(local_z-v["anchor_z_m"])<=.005)
        protected[local_face[supports]] = True
        if cid == 25:
            slots = np.arange(n)
            pixel = reference["anchor_uv"]
        else:
            col = list(reference["side_ids"]).index(cid)
            slots = np.flatnonzero(reference["anchor_sides"][:,col])
            pixel = reference["anchor_side_uv"][slots,col]
        xyz = reference["anchor_xyz_world_m"][slots]
        xc = xyz@v["w2c"][:3,:3].T + v["w2c"][:3,3]
        p = xc@v["K"].T
        if len(xc) and (np.any(xc[:,2]<=0) or np.max(np.linalg.norm(p[:,:2]/p[:,2,None]-pixel,axis=1))>1.5001):
            raise ValueError(f"Triangulated track inconsistent with camera {cid}")
        depth, face, _ = cast(scene,raw_rays(v,pixel),threads)
        near = (face>=0) & (xc[:,2]-depth>.020)
        agrees = (face>=0) & (abs(xc[:,2]-depth)<=.005)
        protected[face[agrees]] = True
        back_mask[np.unique(face[near])] |= np.uint8(1<<bit)
        track_hits.extend(zip(face[near].tolist(),slots[near].tolist()))
        counts[str(cid)] = dict(tracks=len(slots), first_hit=int((face>=0).sum()), front=int(near.sum()),
                                support=int(agrees.sum()), other_origin_support=int(supports.sum()))
    # Seeing both endpoints of one triangulated correspondence is one track.
    supports = np.zeros(nfaces,np.int32)
    if track_hits:
        pairs = np.unique(np.array(track_hits,dtype=np.int64),axis=0)
        supports[:] = np.bincount(pairs[:,0],minlength=nfaces)
    return back_mask, supports, protected, counts


def decisions(back, front, gviews, gprotect, aviews, tracks, aprotect):
    distinct = np.asarray([bin(i).count("1") for i in range(8)],dtype=np.int8)
    gaussian = (distinct[gviews]>=2) & ~gprotect
    real = (distinct[aviews]>=2) & (tracks>=2) & ~aprotect
    masks = dict(original=np.zeros(len(tracks),bool),backface=back & ~front,gaussian=gaussian,
                 anchor_gaussian=gaussian & real)
    counts = dict(any_gaussian=(gviews!=0).sum(),two_gaussian_views=(distinct[gviews]>=2).sum(),
                  any_anchor=(aviews!=0).sum(),two_anchor_views=(distinct[aviews]>=2).sum(),
                  two_anchor_tracks=(tracks>=2).sum(),two_tracks_two_views=((distinct[aviews]>=2)&(tracks>=2)).sum(),
                  gaussian_veto=gprotect.sum(),anchor_veto=aprotect.sum(),real_eligible=real.sum(),
                  gaussian_eligible=gaussian.sum(),joint_eligible=masks["anchor_gaussian"].sum())
    return masks, {k:int(v) for k,v in counts.items()}


def write_arm(mesh, raw_path, output, remove):
    import open3d as o3d
    target = output/"mesh.ply"
    output.mkdir(parents=True,exist_ok=True)
    part = output/"mesh.partial.ply"
    if not remove.any():
        # On identical arms keep the original file bytes and share disk blocks when available.
        part.unlink(missing_ok=True)
        try:
            os.link(raw_path,part)
        except OSError:
            copyfile(raw_path,part)
    else:
        if remove.all():
            raise ValueError("Rule removed every triangle")
        next_mesh = o3d.geometry.TriangleMesh(mesh)
        next_mesh.remove_triangles_by_mask(remove)
        next_mesh.remove_unreferenced_vertices()
        if len(next_mesh.triangles)!=len(remove)-remove.sum() or not o3d.io.write_triangle_mesh(str(part),next_mesh):
            raise RuntimeError("Revised mesh did not preserve surviving triangles")
    os.replace(part,target)
    return sha(target)


def verify_seal(folder, source_hash=None):
    seal = read(folder/"sealed.json")
    if source_hash is not None and source_hash!=seal["input_manifest"]:
        raise ValueError("Repair input manifest changed")
    if seal["implementation"]!=sha(Path(__file__)) or seal["protocol"]!=PROTOCOL:
        raise ValueError("Frozen mesh uses another policy or implementation")
    verified(folder/"votes.npz",seal["votes"])
    for name, arm in seal["arms"].items():
        verified(folder/name/"mesh.ply",arm["mesh_sha256"])
        verified(folder/name/"removed_face_ids.npz",arm["face_ids_sha256"])
    return seal


def freeze(root,out,scan,threads):
    path, views, h = load_input(root,scan)
    folder = out/f"scan{scan}"
    if (folder/"sealed.json").exists():
        return verify_seal(folder,h)
    mesh, scene = mesh_scene(path,threads)
    tris, verts = np.asarray(mesh.triangles), np.asarray(mesh.vertices)
    n = len(tris)
    back=np.zeros(n,bool); front=back.copy(); gprotect=back.copy(); gviews=np.zeros(n,np.uint8)
    logs = {}
    for i,cid in enumerate(VIEWS):
        b,f,g,v,logs[str(cid)] = dense_votes(scene,views[cid],n,threads)
        back |= b; front |= f; gprotect |= v; gviews[g] |= np.uint8(1<<i)
    aviews, tracks, aprotect, counts = triangulated_votes(scene,views,n,threads)
    masks, stages = decisions(back,front,gviews,gprotect,aviews,tracks,aprotect)
    npz_atomic(folder/"votes.npz",back=back,front=front,gaussian_view_bits=gviews,gaussian_protected=gprotect,
               anchor_view_bits=aviews,distinct_track_count=tracks,anchor_protected=aprotect)
    area = np.empty(n)
    for j in range(0,n,65536):
        t = verts[tris[j:j+65536]]
        area[j:j+len(t)] = .5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    arms = {}
    for arm,remove in masks.items():
        f = folder/arm
        result = write_arm(mesh,path,f,remove)
        ids = f/"removed_face_ids.npz"
        npz_atomic(ids,original_triangle_ids=np.flatnonzero(remove).astype(np.int64))
        arms[arm] = dict(mesh_sha256=result, face_ids_sha256=sha(ids), removed=int(remove.sum()),
                         removed_area_m2=float(area[remove].sum()), kept=int((~remove).sum()))
    rec = dict(scan=scan,protocol=PROTOCOL,implementation=sha(Path(__file__)),input_manifest=h,
               mesh=sha(path),source_faces=n,source_area_m2=float(area.sum()),arms=arms,
               per_view_dense=logs,per_view_tracks=counts,stages=stages,votes=sha(folder/"votes.npz"))
    put(folder/"sealed.json",rec)
    return rec


def paired_rays(gt,before,after,mask):
    valid = mask & (gt>0) & np.isfinite(gt)
    x = valid & np.isfinite(before) & (before>0)
    y = valid & np.isfinite(after) & (after>0)
    pair = x & y
    eb,ea = abs(before[pair]-gt[pair]),abs(after[pair]-gt[pair])
    def mean(arr):
        return float(np.mean(arr)) if len(arr) else None
    return dict(valid=int(valid.sum()),before_hit=int(x.sum()),after_hit=int(y.sum()),paired=int(pair.sum()),
                lost=int((x&~y).sum()),gained=int((~x&y).sum()),before_paired_mae_mm=mean(eb),
                after_paired_mae_mm=mean(ea),delta_paired_mae_mm=mean(ea-eb),
                improved_gt5=int((ea<eb-5.).sum()),worsened_gt5=int((ea>eb+5.).sum()),
                rescued_20=int(((eb>20)&(ea<=20)).sum()),new_severe_20=int(((eb<=20)&(ea>20)).sum()),
                lost_previously_within20=int((x&~y&(abs(before-gt)<=20)).sum()))


def score(root,out,scan,threads,pfm,dataset,evaluator,workers,stage):
    from . import audit, dtu, matcha_mesh
    folder=out/f"scan{scan}"
    path, cameras, h=load_input(root,scan)
    seal=verify_seal(folder,h)
    if stage=="score-cd":
        # GT can be read only after all four intervention meshes and their face-ids have been sealed.
        records={}
        for arm in ARMS:
            f=folder/arm/"mesh.ply";digest=seal["arms"][arm]["mesh_sha256"]
            data=matcha_mesh.evaluate(f,dataset,evaluator,scan,folder/"official-dtu"/digest,workers)
            records[arm]={k:data[k] for k in ("accuracy_mm","completeness_mm","chamfer_mm",
                          "prediction_points_retained","scan_points_retained")}
        put(folder/"official-dtu.json",dict(seal=sha(folder/"sealed.json"),arms=records,evaluator=sha(evaluator)))
        return records
    pfm_sha=dtu.verify_truth(pfm,scan)
    gt=audit.read_depth(pfm)[0].astype(float)
    valid=np.isfinite(gt)&(gt>0)
    edge=np.zeros_like(valid)
    for axis in (0,1):
        a,b=(slice(None,-1),slice(1,None))
        i,j=(a,slice(None)),(b,slice(None))
        if axis==1: i,j=i[::-1],j[::-1]
        diff=valid[i]&valid[j]&(np.abs(gt[i]-gt[j])>20)
        edge[i]|=diff;edge[j]|=diff
    uv=np.indices(gt.shape)[::-1].reshape(2,-1).T
    camera=cameras[25];rays=raw_rays(camera,uv)
    by_h={};scores={}
    for arm in ARMS:
        digest=seal["arms"][arm]["mesh_sha256"]
        if digest not in by_h:
            _,s=mesh_scene(folder/arm/"mesh.ply",threads)
            hm=cast(s,rays,threads)[0].reshape(gt.shape)*1000.
            anchors={}
            for cid,v in cameras.items():
                z,_,_=cast(s,raw_rays(v,v["anchor_uv"]),threads)
                anchors[str(cid)]=z*1000.
            by_h[digest]=(hm,anchors)
        new,new_anchor=by_h[digest]
        if arm=="original":
            base,baseline_anchors=new,new_anchor
        scores[arm]=dict(all=paired_rays(gt,base,new,valid),gt_depth_boundary=paired_rays(gt,base,new,edge),
                         input_anchor_checks={str(cid):paired_rays(1000.*v["anchor_z_m"],baseline_anchors[str(cid)],
                                                    new_anchor[str(cid)],np.ones(len(v["anchor_z_m"]),bool))
                                              for cid,v in cameras.items()})
    put(folder/"rays.json",dict(seal=sha(folder/"sealed.json"),pfm_sha=pfm_sha,arms=scores,
                                scope="Four-neighbor GT depth discontinuity >20 mm is an edge proxy; physical thin-sheet truth unavailable."))
    return {k:v["all"] for k,v in scores.items()}


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","score-rays","score-cd"))
    p.add_argument("--run",required=True,type=Path,help="Round-three root containing inputs/scanNN/inputs.json")
    p.add_argument("--out",type=Path,help="Defaults to RUN/metrics/local-surface")
    p.add_argument("--scan",required=True,type=int,choices=DEV+SEEN)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--pfm",type=Path)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--evaluator",type=Path)
    a=p.parse_args()
    if (a.threads<1 or a.workers<1 or (a.stage=="score-rays" and not a.pfm)
            or (a.stage=="score-cd" and not (a.dataset and a.evaluator))):
        p.error("Positive worker counts and stage-specific truth inputs are required")
    root=a.run.resolve(strict=True);out=a.out or root/"metrics/local-surface"
    d=out/f"scan{a.scan}";d.mkdir(parents=True,exist_ok=True)
    with (d/(a.stage+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.stage=="freeze":
            rec=freeze(root,out,a.scan,a.threads)
            print("SEALED",a.scan,rec["stages"],{k:v["removed"] for k,v in rec["arms"].items()},flush=True)
        else:
            result=score(root,out,a.scan,a.threads,a.pfm,a.dataset,a.evaluator,a.workers,a.stage)
            print(a.stage,a.scan,json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
