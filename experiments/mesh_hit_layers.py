"""Locate the triangles responsible for a camera-25 discrepancy and test alternate visible layers."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import mesh_frame_probe as probe, round2_results as results
from .ray_error_decomposition import put, sha


def mask_predicates(xyz,obs,bb,res,distance):
    bbox=np.all((xyz>=bb[0]-60.) & (xyz<bb[1]+120.),axis=1)
    grid=np.rint((xyz-bb[0])/res).astype(np.int64)
    inside=bbox & np.all((grid>=0)&(grid<np.array(obs.shape)),axis=1)
    hit=np.zeros(len(xyz),bool)
    hit[inside]=obs[tuple(grid[inside].T)]
    return dict(inside_padded_bbox=bbox,inside_obs_mask=hit,in_mask_nearest_scan_lt20=hit & (distance<20.),
                outside_obs_mask=~hit,in_mask_nearest_scan_ge20=hit & (distance>=20.))


def project256(p,world_mm):
    q=world_mm@p[:,:3].T+p[:,3]
    z=q[:,2]
    uv=(q[:,:2]/np.where(z!=0,z,np.nan)[:,None]-[200.,0.]+.5)*(256./1200.)-.5
    return uv,z


def summarize_flags(flags,mask):
    return dict(n=int(mask.sum()),**{name:int((mask & selectors).sum()) for name,selectors in flags.items()})


def ray_tensor(o3d,origin,directions):
    inp=np.column_stack([np.broadcast_to(origin,directions.shape),directions]).astype(np.float32)
    return o3d.core.Tensor(np.ascontiguousarray(inp))


def scanner_patches(p,cloud,queries):
    from scipy.spatial import cKDTree
    uv,z=project256(p,cloud)
    keep=(z>0) & np.isfinite(uv).all(1) & (uv>=-1.5).all(1) & (uv<=256.5).all(1)
    z=z[keep]
    tree=cKDTree(uv[keep])
    rows=tree.query_ball_point(queries,.75)
    ret=[]
    for idx in rows:
        if len(idx)<3:
            ret.append(None)
            continue
        q10,med,q90=np.percentile(z[idx],[10,50,90])
        ret.append(dict(points=len(idx),median_mm=float(med),p90_minus_p10_mm=float(q90-q10),
                        stable=bool(q90-q10<=10.)))
    return ret


def run(root,scan,groups,batch):
    import open3d as o3d
    from scipy.io import loadmat
    from scipy.spatial import cKDTree
    from . import dtu, audit
    src=results.Sources(root)
    hashes={}
    site=results.site(scan)
    layout=site+"/metrics/final/visible"
    vr=src.read(layout+"/metrics.json")
    cameras=probe.source(root,f"e2/data/scan{scan}/cameras.npz",hashes,dtu.HASHES[scan][0])
    with np.load(cameras,allow_pickle=False) as f:
        cams={v:probe.physical_camera(f[f"world_mat_{v}"]) for v in (22,25,28)}
    pfm=probe.source(root,f"e2/data/audit/scan{scan}_25.pfm",hashes,vr["gt_sha"])
    dtu.verify_truth(pfm,scan)
    gt=audit.read_depth(pfm)[0].astype(np.float64)
    fmap=probe.source(root,layout+"/first_hits.npz",hashes,vr["first_hits_sha"])
    with np.load(fmap,allow_pickle=False) as f:
        a,b=[f[g].astype(np.float64)*1000 for g in groups]
    common=np.isfinite(a)&np.isfinite(b)&np.isfinite(gt)&(gt>0)
    coords=np.argwhere(common)[:,::-1]
    depth=(a[common],b[common])
    z=gt[common]
    delta=np.abs(depth[1]-z)-np.abs(depth[0]-z)
    regions=dict(all_common=np.ones(len(delta),bool),large=np.abs(delta)>100.,
                 improved_gt100=delta < -100.,worsened_gt100=delta>100.,small=np.abs(delta)<=100.)
    candidates=np.flatnonzero(regions["large"])
    rng=np.random.default_rng(911430)
    sampled=np.sort(rng.choice(candidates,min(batch,len(candidates)),replace=False)) if len(candidates) else np.empty(0,int)
    if not len(sampled):
        raise ValueError("No >100mm anomalous common rays")
    p,c=cams[25]
    directions=probe.raw_rays(p,coords)
    reference=src.read(site+f"/metrics/final/{groups[0]}/metrics.json")
    base="e2/data/dtu_mesh_eval"
    sname=f"stl{scan:03d}_total.ply"
    scancloud=probe.source(root,f"{base}/Points/stl/{sname}",hashes,reference["inputs"]["truth"][sname])
    cname=f"ObsMask{scan}_10.mat"
    obspath=probe.source(root,f"{base}/ObsMask/{cname}",hashes,reference["inputs"]["truth"][cname])
    mat=loadmat(obspath)
    obs=np.asarray(mat["ObsMask"],dtype=bool)
    bb,spacing=np.asarray(mat["BB"],np.float32),np.asarray(mat["Res"]).reshape(-1)
    rawcloud=o3d.io.read_point_cloud(str(scancloud))
    cloud=np.asarray(rawcloud.points)
    tree=cKDTree(cloud)
    out=dict(scan=scan,pair=groups,common=len(delta),large=len(candidates),sampled_large=len(sampled),meshes={},
             thresholds=dict(large_abs_change_in_absolute_error_mm=100.,close_to_pfm_mm=20.,
                distinct_depth_layer_mm=.05,scanner_projection_radius_px256=.75,scanner_spread_limit_mm=10.),
             scope="Each ray count is camera-25 image area, not official DTU area weighting. Cross-view scanner patches are projections of one 3D scan, not separate measurements.")
    # Each group's same physical point is projected into each original input camera.
    all_queries={g:{v:project256(cam[0],c+directions[sampled]*saved[sampled,None])[0] for v,cam in cams.items()}
                 for g,saved in zip(groups,depth)}
    patches={}
    for v,cam in cams.items():
        pairs=np.concatenate([all_queries[g][v] for g in groups])
        good=np.isfinite(pairs).all(1)
        safe=np.where(good[:,None],pairs,0.)
        rows=scanner_patches(cam[0],cloud,safe)
        rows=[i if ok else None for i,ok in zip(rows,good)]
        patches[v]=[rows[:len(sampled)],rows[len(sampled):]]
    for j,(g,saved) in enumerate(zip(groups,depth)):
        score=src.read(site+f"/metrics/final/{g}/metrics.json")
        mr=src.read(site+f"/final_meshes/{g}/round2-mesh.json")
        fname="tetra_mesh_binary_search_7.ply"
        hh=mr["artifacts"][fname]
        if hh!=score["inputs"]["mesh"] or hh!=vr["meshes"][g] or score["inputs"]["truth"]!=reference["inputs"]["truth"]:
            raise ValueError("Observation-mask, extraction and score identities differ")
        meshfile=probe.source(root,site+f"/final_meshes/{g}/"+fname,hashes,hh)
        mesh=o3d.io.read_triangle_mesh(str(meshfile))
        verts=np.asarray(mesh.vertices)
        faces=np.asarray(mesh.triangles)
        scene=o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        rays=ray_tensor(o3d,c*.001,directions)
        first=scene.cast_rays(rays)
        current=first["t_hit"].numpy().astype(float)*1000.
        mesh_hit=np.isfinite(current)
        ids=first["primitive_ids"].numpy().astype(np.int64)
        if not mesh_hit.all():
            # Keep the denominator of the archived common support and explicitly flag any failed replay.
            ids[~mesh_hit]=0
        xyz=c+directions*saved[:,None]
        distances=tree.query(xyz)[0]
        flags=mask_predicates(xyz,obs,bb,spacing,distances)
        actual=verts[faces[ids]]
        normals=np.cross(actual[:,1]-actual[:,0],actual[:,2]-actual[:,0])
        norm=np.einsum("ij,ij->i",normals,directions)
        flags.update(winding_front=mesh_hit & (norm<0),winding_back=mesh_hit & (norm>0),
                     hit_before_GT_gt20=saved<z-20.,hit_behind_GT_gt20=saved>z+20.)
        components,nfaces,areas=mesh.cluster_connected_triangles()
        comp=np.asarray(components)[ids]
        evidence={}
        for key,mask in regions.items():
            counts=np.bincount(comp[mask & mesh_hit],minlength=len(nfaces))
            top=np.argsort(counts)[::-1][:5]
            evidence[key]=dict(**summarize_flags(flags,mask),nearest_scanner_mm=probe.quantile(distances[mask]),
                distinct_first_triangles=int(np.unique(ids[mask & mesh_hit]).size),
                dominant_components=[dict(component=int(k),rays=int(counts[k]),faces=int(nfaces[k]),area_m2=float(areas[k]))
                    for k in top if counts[k]])
        subset=ray_tensor(o3d,c*.001,directions[sampled])
        try:
            intersections=scene.list_intersections(subset)
            groups_of=intersections["ray_ids"].numpy()
            all_depth=1000.*intersections["t_hit"].numpy().astype(float)
            all_tri=intersections["primitive_ids"].numpy().astype(int)
            method="Open3D list_intersections"
        except (AttributeError,RuntimeError,NotImplementedError):
            # Open3D versions without list_intersections: enumerate all true triangles for the sampled rays.
            groups_of,all_depth,all_tri=all_numpy_intersections(verts*1000.,faces,c,directions[sampled])
            method="NumPy double-sided Moller-Trumbore on all faces"
        examples=[]
        for k,idx in enumerate(sampled):
            use=groups_of==k
            ds=all_depth[use]
            ts=all_tri[use]
            order=np.argsort(ds)
            ds,ts=ds[order],ts[order]
            distinct=np.r_[True,np.diff(ds)>.05] if len(ds) else np.empty(0,bool)
            ds,ts=ds[distinct],ts[distinct]
            triangles=verts[faces[ts]]
            normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            signs=normals @ directions[idx]
            front_depths=ds[signs<0]
            anchor=xyz[idx]
            meshrow=dict(uv25=coords[idx].tolist(),gt_mm=float(z[idx]),saved_mm=float(saved[idx]),
                signed_delta_in_abs_error_mm=float(delta[idx]),depth_layers_mm=ds.tolist(),triangle_ids=ts.tolist(),
                closest_layer_to_gt_mm=(float(ds[np.argmin(np.abs(ds-z[idx]))]) if len(ds) else None),
                winding_per_layer=["front" if sign<0 else "back" if sign>0 else "edge" for sign in signs],
                nearest_winding_front_mm=float(front_depths[0]) if len(front_depths) else None,
                first_back_and_front_only_recovers_within20mm=bool(len(front_depths) and signs[0]>0
                    and abs(ds[0]-z[idx])>20. and abs(front_depths[0]-z[idx])<=20.),
                later_layer_within20mm=bool((np.abs(ds[1:]-z[idx])<=20.).any()),
                first_actual_triangle=(verts[faces[ts[0]]]*1000.).tolist() if len(ts) else None,
                first_winding_inner_product=float(norm[idx]) if mesh_hit[idx] else None,
                nearest_scanner_mm=float(distances[idx]),original_xyz_mm=anchor.tolist(),views={})
            examples.append(meshrow)
        views={}
        for v,(pv,cv) in cams.items():
            uv=all_queries[g][v]
            zv=project256(pv,xyz[sampled])[1]
            real=(zv>0) & np.isfinite(uv).all(1) & (uv>=-.5).all(1)&(uv<255.5).all(1)
            side=np.full(len(uv),np.nan)
            if real.any():
                side[real]=scene.cast_rays(ray_tensor(o3d,cv*.001,probe.raw_rays(pv,uv[real])))["t_hit"].numpy()*1000.
            stable=np.zeros(len(uv),bool)
            front_scan=np.zeros(len(uv),bool)
            for k,(ex,patch) in enumerate(zip(examples,patches[v][j])):
                stable[k]=bool(real[k] and patch and patch["stable"])
                front_scan[k]=bool(stable[k] and patch["median_mm"]>zv[k]+20)
                ex["views"][str(v)]=dict(in_crop=bool(real[k]),point_z_mm=float(zv[k]),
                    mesh_first_z_mm=float(side[k]) if np.isfinite(side[k]) else None,scanner_patch=patch)
            views[str(v)]=dict(sampled=len(uv),in_crop=int(real.sum()),
                visible_as_mesh_first_within2mm=int((real & (np.abs(side-zv)<=2.)).sum()),
                occluded_by_mesh_more_than2mm=int((real & (side<zv-2.)).sum()),
                stable_scanner_patch=int(stable.sum()),point_in_front_of_stable_scan_patch_gt20mm=int(front_scan.sum()),
                same_mesh_first_and_in_front_of_stable_scan_patch_gt20mm=int((front_scan & (np.abs(side-zv)<=2.)).sum()))
        out["meshes"][g]=dict(full_common_first_hit_reproduced=int(mesh_hit.sum()),
            saved_hit_replay_abs_error_mm=probe.quantile(np.abs(current[mesh_hit]-saved[mesh_hit])),
            partitions=evidence,multi_input_sampled=views,layer_algorithm=method,
            sampled_first_hits_with_later_surface_within20mm=int(sum(r["later_layer_within20mm"] for r in examples)),
            sampled_first_back_and_front_only_recovers_within20mm=int(sum(r["first_back_and_front_only_recovers_within20mm"] for r in examples)),
            examples=examples)
    out["source_sha256"]={**hashes,**{k:v["sha256"] for k,v in src.hashes.items()}}
    out["implementation_sha256"]=sha(Path(__file__))
    return out


def all_numpy_intersections(verts,faces,center,rays):
    ray_ids=[]
    depth=[]
    ids=[]
    for first in range(0,len(faces),32768):
        tri=verts[faces[first:first+32768]]
        e1,e2=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
        s=center-tri[:,0]
        q=np.cross(s,e1)
        numerator=np.einsum("ij,ij->i",e2,q)
        for k,ray in enumerate(rays):
            h=np.cross(ray,e2)
            det=np.einsum("ij,ij->i",e1,h)
            inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1.e-12)
            u=np.einsum("ij,ij->i",s,h)*inv
            v=np.einsum("ij,j->i",q,ray)*inv
            t=numerator*inv
            keep=(inv!=0)&(u>=-1e-9)&(v>=-1e-9)&(u+v<=1+1.e-9)&(t>0)
            found=np.flatnonzero(keep)
            if len(found):
                ray_ids.extend([k]*len(found))
                depth.extend(t[found])
                ids.extend(first+found)
    return np.asarray(ray_ids,dtype=int),np.asarray(depth,dtype=float),np.asarray(ids,dtype=int)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--scan",type=int,required=True,choices=results.SCANS)
    p.add_argument("--groups",nargs=2,choices=results.GROUPS,default=("full_spatial","full_selected"))
    p.add_argument("--sample",type=int,default=32)
    a=p.parse_args()
    if a.sample<1 or a.groups[0]==a.groups[1]:
        p.error("Supply different groups and a positive sample count")
    root=a.run.resolve(strict=True)
    out=run(root,a.scan,a.groups,a.sample)
    path=root/"metrics/mesh-frame-probe"/f"layers-scan{a.scan}-{results.digest(results.encode(out))[:16]}.json"
    put(path,out)
    print(json.dumps(dict(path=str(path),common=out["common"],large=out["large"],sampled=out["sampled_large"],
        groups={k:dict(summary=v["partitions"]["large"],views=v["multi_input_sampled"],
                       later_layer_within20mm=v["sampled_first_hits_with_later_surface_within20mm"]) for k,v in out["meshes"].items()})),flush=True)


if __name__=="__main__":
    main()
