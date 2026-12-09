"""Blinded fallback for independent real-track contacts split across adjacent triangles."""
import argparse
from collections import defaultdict
from heapq import heappop, heappush
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import real_anchor_surface as strict


ARMS = ("original", "strict_joint", "position_gaussian", "track_gaussian")
PROTOCOL = dict(trigger_max_strict_faces=4, trigger_min_front_tracks=2, trigger_min_cameras=2,
                gap_m=.020, rear_anchor_tolerance_m=.020, contact_radius_m=.010,
                center_corridor_m=.002, max_plane_m=.002, max_vertex_to_segment_m=.010,
                max_normal_angle_deg=15., gaussian_views_per_face=1, gaussian_views_per_path=2,
                source="same verified first-round track IDs and three raw optical-z cameras as strict",
                proposals="distinct tracks each with measured side match; different cameras and original triangles",
                graph="original two-manifold edges, same oriented patch; shortest centroid-distance path",
                veto="reject whole proposal touching any strictly protected face",
                rear="every affected ray in three full input grids and both endpoints has >20 mm clearance",
                joint="both endpoints had >20 mm contradiction and each new hit is within 20 mm of its measured track",
                fallback="after initial rear rejection recheck union; if inconsistent discard remaining arm")


def observed_contacts(scene, views, threads):
    reference = views[25]
    entries = defaultdict(list)
    for cid in strict.VIEWS:
        v = views[cid]
        if cid == 25:
            idx = np.flatnonzero(reference["anchor_sides"].any(1))
            uv = reference["anchor_uv"][idx]
        else:
            col = list(reference["side_ids"]).index(cid)
            idx = np.flatnonzero(reference["anchor_sides"][:,col])
            uv = reference["anchor_side_uv"][idx,col]
        xyz = reference["anchor_xyz_world_m"][idx]
        xc = xyz @ v["w2c"][:3,:3].T + v["w2c"][:3,3]
        p = xc @ v["K"].T
        if len(idx) and (np.any(xc[:,2] <= 0) or
                np.max(np.linalg.norm(p[:,:2] / p[:,2,None] - uv, axis=1)) > 1.5001):
            raise ValueError(f"Invalid measured track projection in camera {cid}")
        rays = strict.raw_rays(v, uv)
        z, face, _ = strict.cast(scene, rays, threads)
        use = face >= 0
        for k, a in dict(camera=np.full(len(idx),cid,np.int32),track=idx,face=face,
                         rays=rays,z=z,target=xc[:,2],xyz=rays[:,:3]+rays[:,3:]*z[:,None]).items():
            entries[k].append(a[use])
    return {k:np.concatenate(parts) for k,parts in entries.items()}


def edge_codes(tri, nverts):
    nxt = np.roll(tri,-1,axis=1)
    return np.minimum(tri,nxt).astype(np.int64) * nverts + np.maximum(tri,nxt)


class PatchGraph:
    def __init__(self, vertices, faces, eligible):
        self.vertices = vertices
        self.faces = faces
        self.ids = np.flatnonzero(eligible)
        self.local = {int(f):i for i,f in enumerate(self.ids)}
        points = vertices[faces[self.ids]]
        self.center = points.mean(1)
        self.normal = np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
        length = np.linalg.norm(self.normal,axis=1)
        self.normal /= np.where(length>0,length,1.)[:,None]
        self.area = length*.5
        self.neighbor = defaultdict(list)
        if not len(points):
            return
        keys = edge_codes(faces[self.ids],len(vertices)).ravel()
        order = np.argsort(keys,kind="stable")
        key, first, count = np.unique(keys[order],return_index=True,return_counts=True)
        twin = count==2
        key = key[twin]
        if not len(key):
            return
        start = first[twin]
        # A third, ineligible incident triangle still makes this a non-manifold edge.
        valid = np.ones(len(key),bool)
        for off in range(0,len(faces),65536):
            other = faces[off:off+65536][~eligible[off:off+65536]]
            codes = edge_codes(other,len(vertices)).ravel()
            hit = np.searchsorted(key,codes).clip(0,len(key)-1)
            valid[hit[key[hit]==codes]] = False
        for a,b in zip(order[start[valid]]//3,order[start[valid]+1]//3):
            if a!=b:
                length = float(np.linalg.norm(self.center[a]-self.center[b]))
                self.neighbor[a].append((int(b),length))
                self.neighbor[b].append((int(a),length))

    def corridor(self, first, last, x, y):
        a, b = self.local[int(first)], self.local[int(last)]
        d = y-x
        length2 = float(d@d)
        if a==b or length2 < 1.e-14:
            return None
        def distance(p):
            amount = np.clip((p-x)@d/length2,0.,1.)
            return np.linalg.norm((p-x)-amount[...,None]*d,axis=-1)
        def inside(i):
            tri = self.vertices[self.faces[self.ids[i]]]
            return (self.normal[a]@self.normal[i]>=np.cos(np.deg2rad(15.))
                    and np.max(np.abs((tri-x)@self.normal[a]))<=.002
                    and distance(self.center[i])<=.002 and np.max(distance(tri))<=.010)
        if not inside(a) or not inside(b):
            return None
        # Heap tuple uses original-order face index for deterministic ties.
        work=[(0.,a)]; previous={a:None};cost={a:0.}
        while work:
            total,i=heappop(work)
            if total!=cost[i]:
                continue
            if i==b:
                path=[]
                while i is not None:
                    path.append(int(self.ids[i]));i=previous[i]
                return path[::-1]
            for j,weight in self.neighbor[i]:
                n=total+weight
                if n<cost.get(j,float("inf")) and inside(j):
                    previous[j]=i;cost[j]=n;heappush(work,(n,j))
        return None


def candidates(mesh, obs, votes):
    g=votes["gaussian_view_bits"]
    eligible=(g!=0)&~votes["anchor_protected"]&~votes["gaussian_protected"]
    faces=np.asarray(mesh.triangles)
    graph=PatchGraph(np.asarray(mesh.vertices),faces,eligible)
    ids=np.flatnonzero(eligible[obs["face"]])
    pairs=cKDTree(obs["xyz"][ids]).query_pairs(.010,output_type="ndarray")
    prs=[];paths=[];counts=dict(radius_pairs=len(pairs),distinct_track_camera_face=0,geometric_paths=0)
    for i,j in ids[pairs]:
        if (obs["track"][i]==obs["track"][j] or obs["camera"][i]==obs["camera"][j]
                or obs["face"][i]==obs["face"][j]):
            continue
        counts["distinct_track_camera_face"]+=1
        path=graph.corridor(obs["face"][i],obs["face"][j],obs["xyz"][i],obs["xyz"][j])
        if path is None:
            continue
        counts["geometric_paths"]+=1
        if bin(int(np.bitwise_or.reduce(g[path]))).count("1")>=2:
            prs.append((i,j));paths.append(np.array(path,np.int64))
    counts["gaussian_paths"]=len(paths)
    return np.array(prs,np.int64).reshape(-1,2),paths,counts


def ray_grid(scene, views, threads):
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    rays=np.concatenate([strict.raw_rays(views[c],uv) for c in strict.VIEWS])
    z,face,_=strict.cast(scene,rays,threads)
    return rays,z,face


def rear_check(mesh, paths, pairs, obs, grid, accepted, threads, joint):
    """Reject whole path for any of its failed rays; check again after restoring faces."""
    import open3d as o3d
    n=len(mesh.triangles)
    good=accepted.copy()
    rolled_back=False
    for pass_id in range(2):
        selection=np.flatnonzero(good)
        if not len(selection):
            break
        remove=np.zeros(n,bool)
        for i in selection:
            remove[paths[i]]=True
        if remove.all():
            good[:]=False; rolled_back=True; break
        m=o3d.geometry.TriangleMesh(mesh)
        m.remove_triangles_by_mask(remove)
        scene=o3d.t.geometry.RaycastingScene(nthreads=threads)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m))
        rays,z,face=grid
        mask=(face>=0)&remove[np.maximum(face,0)]
        next_z=strict.cast(scene,rays[mask],threads)[0]
        bad_faces=np.zeros(n,bool)
        bad_faces[face[mask][~np.isfinite(next_z)|(next_z-z[mask]<=.020)]]=True
        endpoints=np.unique(pairs[selection])
        next_z=strict.cast(scene,obs["rays"][endpoints],threads)[0]
        bad_end=np.zeros(len(obs["z"]),bool)
        failed=~np.isfinite(next_z)|(next_z-obs["z"][endpoints]<=.020)
        if joint:
            failed|=abs(next_z-obs["target"][endpoints])>.020
        bad_end[endpoints]=failed
        reject=[i for i in selection if bad_faces[paths[i]].any() or bad_end[pairs[i]].any()]
        if not reject:
            break
        if pass_id==1:
            good[:]=False;rolled_back=True;break
        good[reject]=False
    return good,rolled_back


def locations(root,scan):
    key=f"scan{scan}"
    return root/"metrics/local-surface"/key,root/"metrics/local-corridor"/key


def check(root,scan):
    prior,out=locations(root,scan)
    _,_,h=strict.load_input(root,scan)
    before=strict.verify_seal(prior,h)
    seal=strict.read(out/"sealed.json")
    if (seal["implementation"]!=strict.sha(Path(__file__)) or seal["protocol"]!=PROTOCOL
            or seal["strict_seal"]!=strict.sha(prior/"sealed.json") or seal["inputs"]!=h):
        raise ValueError("Corridor protocol or frozen upstream inputs changed")
    strict.verified(out/"proposals.npz",seal["proposals"])
    for arm,r in seal["arms"].items():
        strict.verified(out/arm/"mesh.ply",r["mesh"])
        strict.verified(out/arm/"removed_face_ids.npz",r["face_ids"])
    if before["mesh"]!=seal["arms"]["original"]["mesh"]:
        raise ValueError("Original mesh disagrees with strict seal")
    return seal


def freeze(root,scan,threads):
    prior,out=locations(root,scan)
    if (out/"sealed.json").exists():
        return check(root,scan)
    path,views,h=strict.load_input(root,scan)
    before=strict.verify_seal(prior,h)
    if before["mesh"]!=strict.sha(path):
        raise ValueError("Strict seal refers to another source mesh")
    mesh,scene=strict.mesh_scene(path,threads)
    obs=observed_contacts(scene,views,threads)
    front=obs["target"]-obs["z"]>.020
    tracks=len(np.unique(obs["track"][front]));cameras=len(np.unique(obs["camera"][front]))
    prev=before["arms"]["anchor_gaussian"]["removed"]
    trigger=bool(tracks>=2 and cameras>=2 and prev<=4)
    log=dict(contradicting_tracks=tracks,contradicting_cameras=cameras,strict_removed=prev,trigger=trigger)
    pairs=np.empty((0,2),np.int64); paths=[]
    if trigger:
        with np.load(prior/"votes.npz",allow_pickle=False) as v:
            pairs,paths,counts=candidates(mesh,obs,v)
        log.update(counts)
    grid=ray_grid(scene,views,threads) if paths else None
    output={}; voting={}
    n=len(mesh.triangles)
    vertices=np.asarray(mesh.vertices); triangles=np.asarray(mesh.triangles)
    for name in ARMS:
        remove=np.zeros(n,bool)
        if name=="strict_joint":
            with np.load(prior/"anchor_gaussian/removed_face_ids.npz") as z:
                remove[z["original_triangle_ids"]]=True
        elif name in ("position_gaussian","track_gaussian"):
            joint=name=="track_gaussian"
            requests=front[pairs].all(1) if joint else np.ones(len(paths),bool)
            ok,rolled_back=rear_check(mesh,paths,pairs,obs,grid,requests,threads,joint)
            voting[name+"_requested"]=requests;voting[name+"_accepted"]=ok
            log[name]=dict(before_rear_check=int(requests.sum()),accepted=int(ok.sum()),rolled_back=rolled_back)
            for i in np.flatnonzero(ok):
                remove[paths[i]]=True
        d=out/name
        if name=="strict_joint":
            # Preserve the strict result bytes, including the writer and triangle order.
            digest=strict.write_arm(mesh,prior/"anchor_gaussian/mesh.ply",d,np.zeros(n,bool))
        else:
            digest=strict.write_arm(mesh,path,d,remove)
        ids=d/"removed_face_ids.npz"
        strict.npz_atomic(ids,original_triangle_ids=np.flatnonzero(remove))
        t=vertices[triangles[remove]]
        area=.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum()
        output[name]=dict(mesh=digest,face_ids=strict.sha(ids),removed=int(remove.sum()),area_m2=float(area))
    p=out/"proposals.npz"
    strict.npz_atomic(p,**{"obs_"+k:a for k,a in obs.items()},pair_obs=pairs,
                      path_offsets=np.cumsum([0]+[len(x) for x in paths],dtype=np.int64),
                      path_faces=np.concatenate(paths) if paths else np.empty(0,np.int64),**voting)
    result=dict(scan=scan,implementation=strict.sha(Path(__file__)),protocol=PROTOCOL,
                strict_seal=strict.sha(prior/"sealed.json"),inputs=h,proposals=strict.sha(p),stages=log,arms=output)
    strict.put(out/"sealed.json",result)
    return result


def ray_metrics(cameras, gt, out, seal, threads):
    valid=np.isfinite(gt)&(gt>0)
    edge=np.zeros_like(valid)
    for axis in (0,1):
        left=(slice(None,-1),slice(None));right=(slice(1,None),slice(None))
        if axis==1:
            left=left[::-1];right=right[::-1]
        jump=valid[left]&valid[right]&(abs(gt[left]-gt[right])>20.)
        edge[left]|=jump;edge[right]|=jump
    uv=np.indices(gt.shape)[::-1].reshape(2,-1).T
    all_rays=[strict.raw_rays(cameras[25],uv)]
    all_rays.extend(strict.raw_rays(cameras[c],cameras[c]["anchor_uv"]) for c in strict.VIEWS)
    cuts=np.cumsum([len(a) for a in all_rays])[:-1]
    rays=np.concatenate(all_rays)
    by_sha={};results={}
    for arm in ARMS:
        digest=seal["arms"][arm]["mesh"]
        if digest not in by_sha:
            _,scene=strict.mesh_scene(out/arm/"mesh.ply",threads)
            z=strict.cast(scene,rays,threads)[0]*1000.
            primary,*anchors=np.split(z,cuts)
            by_sha[digest]=(primary.reshape(gt.shape),anchors)
        current,anchors=by_sha[digest]
        if arm=="original":
            base,base_anchors=current,anchors
        anchor_scores={}
        for c,old,new in zip(strict.VIEWS,base_anchors,anchors):
            target=cameras[c]["anchor_z_m"]*1000.
            anchor_scores[str(c)]=strict.paired_rays(target,old,new,np.ones(len(target),bool))
        results[arm]=dict(all=strict.paired_rays(gt,base,current,valid),
                          gt_depth_boundary=strict.paired_rays(gt,base,current,edge),
                          input_anchor_checks=anchor_scores)
    return results


def score(root,scan,threads,pfm,dataset,evaluator,workers):
    from . import audit,dtu,matcha_mesh
    prior,out=locations(root,scan)
    seal=check(root,scan)
    seal_hash=strict.sha(out/"sealed.json")
    if pfm is not None:
        h=dtu.verify_truth(pfm,scan)
        target=out/"rays.json"
        if target.exists():
            previous=strict.read(target)
            if previous["seal"]!=seal_hash or previous["pfm_sha"]!=h:
                raise ValueError("Existing ray scores used different frozen inputs")
            return previous
        _,cameras,_=strict.load_input(root,scan)
        result=dict(seal=seal_hash,pfm_sha=h,
                    arms=ray_metrics(cameras,audit.read_depth(pfm)[0].astype(float),out,seal,threads))
    else:
        metrics={}
        for arm in ARMS:
            digest=seal["arms"][arm]["mesh"]
            # The pinned evaluator fingerprints truth, sampling, and mesh SHA before reusing any scores.
            cache=prior/"official-dtu"/digest
            if not (cache/"metrics.json").is_file():
                cache=out/"official-dtu"/digest
            rec=matcha_mesh.evaluate(out/arm/"mesh.ply",dataset,evaluator,scan,cache,workers)
            metrics[arm]={k:rec[k] for k in ("accuracy_mm","completeness_mm","chamfer_mm",
                         "prediction_points_retained","scan_points_retained")}
        target=out/"official-dtu.json"
        result=dict(seal=seal_hash,evaluator=matcha_mesh.EVALUATOR,arms=metrics)
    strict.put(target,result)
    return result


def main():
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","score-rays","score-cd"))
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--scan",required=True,type=int,choices=strict.DEV+strict.SEEN)
    p.add_argument("--threads",default=3,type=int)
    p.add_argument("--workers",default=2,type=int)
    p.add_argument("--pfm",type=Path)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--evaluator",type=Path)
    a=p.parse_args()
    if a.threads<1 or a.workers<1 or (a.stage=="score-rays" and a.pfm is None) or (
            a.stage=="score-cd" and (a.pfm is not None or not (a.dataset and a.evaluator))) or (
            a.stage=="freeze" and any(x is not None for x in (a.pfm,a.dataset,a.evaluator))):
        p.error("Supply positive worker counts and stage-appropriate inputs")
    root=a.run.resolve(strict=True)
    _,out=locations(root,a.scan);out.mkdir(parents=True,exist_ok=True)
    with (out/"process.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if a.stage=="freeze":
            result=freeze(root,a.scan,a.threads)
            report=dict(stages=result["stages"],arms={k:v["removed"] for k,v in result["arms"].items()})
        else:
            result=score(root,a.scan,a.threads,a.pfm,a.dataset,a.evaluator,a.workers)
            report={k:v.get("all",v) for k,v in result["arms"].items()}
        print(a.stage,a.scan,json.dumps(report),flush=True)


if __name__=="__main__":
    main()
