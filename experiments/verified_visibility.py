"""DTU scoring only: certify visible depth, observed free space, and held-out hidden cells."""
import numpy as np

from e1.io import backproject, project, read_json, sha
from e1.policy import lattice
from e1.prepare import _calibration, _roi
from .audit import read_depth
from .cami_interface import development_scan
from .dtu import verify_truth


def depth_views(args, scene):
    if not args.truth and not args.reference_pfm:
        return {},[]
    scan=development_scan(args.reference)
    cameras=(args.raw_scan or args.assets/"data"/args.reference)/"cameras.npz"
    if args.truth:
        manifest=read_json(args.truth)
        if manifest.get("scan")!=scan or manifest["cameras_sha256"]!=sha(cameras):
            raise ValueError("Truth manifest references different scan or cameras")
        maps={}
        for item in manifest["views"]:
            i=int(item["camera"])
            if i in maps:
                raise ValueError("Repeated camera")
            path=(args.truth.parent/item["pfm"]).resolve(strict=True)
            if sha(path)!=item["sha256"]:
                raise ValueError(f"Depth fingerprint mismatch for camera {i}")
            maps[i]=path
        held=[int(i) for i in manifest.get("held_out",[])]
        if len(held)!=len(set(held)) or any(i in (22,25,28) or i not in maps for i in held):
            raise ValueError("Invalid held-out camera list")
    else:
        verify_truth(args.reference_pfm,scan)
        maps={25:args.reference_pfm}
        held=[]
    out={}
    _,crop=_roi(dict(size=[1600,1200]),(1200,1600))
    with np.load(cameras, allow_pickle=False) as cc:
        def camera(i):
            k,e,_,_=_calibration(dict(camera_id=i),cc)
            e[:3,3]*=.001
            return crop@k,e
        ref=camera(25)[1]
        for i,path in maps.items():
            K,E=camera(i)
            E=E@np.linalg.inv(ref)
            if i in (25,22,28):
                k=(25,22,28).index(i)
                if not np.allclose(K,scene["K"][k],atol=.005) or not np.allclose(E,scene["w2c"][k],atol=1e-5):
                    raise ValueError("Depth and input coordinates differ")
            out[i]=(K,E,read_depth(path)[0].astype(float)*.001)
    return out,held


def depth_test(points, view, margin):
    """Classify only projections intact in a 3x3 neighborhood at a depth boundary."""
    K,E,d=view
    uv,z=project(points,K,E)
    inside=(z>0)&((uv>=1)&(uv<254)).all(1)
    support=np.zeros(len(z),bool)
    observed=np.full(len(z),np.nan)
    ids=np.flatnonzero(inside)
    if len(ids):
        x,y=np.rint(uv[ids]).astype(int).T
        vals=np.stack([d[y+dy,x+dx] for dy in (-1,0,1) for dx in (-1,0,1)],1)
        good=np.isfinite(vals).all(1)&(vals.min(1)>0)&(np.ptp(vals,axis=1)<=2*margin)
        support[ids[good]]=True
        observed[ids[good]]=d[y[good],x[good]]
    return dict(seen=support&(np.abs(z-observed)<=margin),free=support&(z<observed-margin),
                behind=support&(z>observed+margin),valid=support)


def hidden_grid(box, views, held, margin):
    """Only held-out surface samples occluded behind all three measured input fronts."""
    available=all(i in views for i in (25,22,28)) and bool(held)
    grid=np.full(1024,np.nan)
    if not available:
        return None
    _,step=lattice(box)
    bins=[[] for _ in range(1024)]
    for i in held:
        K,E,d=views[i]
        y,x=np.nonzero(np.isfinite(d)&(d>0))
        cam=backproject(np.c_[x,y],d[y,x],K)
        points=(cam-E[:3,3])@E[:3,:3]
        points=points[((points>=box[0])&(points<box[1])).all(1)]
        safe=np.ones(len(points),bool)
        for j in (25,22,28):
            safe &= depth_test(points,views[j],margin)["behind"]
        points=points[safe]
        if len(points):
            cells=np.floor((points[:,:2]-box[0,:2])/step).astype(int)
            for (u,v),depth in zip(cells,points[:,2]):
                bins[32*v+u].append(depth)
    for i,z in enumerate(bins):
        if len(z)>=2 and np.ptp(z)<=2*margin:
            grid[i]=np.median(z)
    return grid


def score(scene,init,pred,views,held,margin=.005):
    result=dict(camera_ids=sorted(views),held_out=held,depth_tolerance_m=margin,
                scope="audited input depth and independently observed cells within frozen local box")
    if 25 in views:
        _,_,d=views[25]
        use=scene["weak"]&np.isfinite(d)&(d>0)&np.isfinite(init["depth"])&np.isfinite(pred["depth"])
        old=np.abs(d[use]-init["depth"][use]); new=np.abs(d[use]-pred["depth"][use])
        delta=old-new
        K=scene["K"][0]
        area=d[use]**2/(K[0,0]*K[1,1])
        result["weak"]=dict(requested=int(scene["weak"].sum()),valid=int(use.sum()),
            mae_before_mm=float(old.mean()*1000) if len(old) else None,
            mae_after_mm=float(new.mean()*1000) if len(new) else None,
            better_m2=float(area[delta>margin].sum()),worse_m2=float(area[delta < -margin].sum()))
    points=pred["hidden_xyz"]
    all_obs=[depth_test(points,v,margin) for v in views.values()]
    seen=np.logical_or.reduce([v["seen"] for v in all_obs]) if all_obs else np.zeros(len(points),bool)
    free=np.logical_or.reduce([v["free"] for v in all_obs]) if all_obs else np.zeros(len(points),bool)
    xy,step=lattice(scene["hidden_box"])
    cell_area=float(np.prod(step))
    result["proposed_cells"]=dict(total=len(points),surface_supported=int((seen&~free).sum()),
       verified_free=int((free&~seen).sum()),unverified=int((~seen&~free).sum()),conflicting=int((free&seen).sum()),
       verified_free_xy_area_m2=float((free&~seen).sum()*cell_area),cell_area_m2=cell_area)
    gt=hidden_grid(scene["hidden_box"],views,held,margin)
    if gt is None or not np.isfinite(gt).any():
        result["hidden_recall"]=None
        result["covered_heldout_hidden_cells"]=None if gt is None else 0
    else:
        grid=np.full(len(xy),np.nan)
        if len(points):
            cells=np.floor((points[:,:2]-scene["hidden_box"][0,:2])/step).astype(int)
            grid[32*cells[:,1]+cells[:,0]]=points[:,2]
        truth=np.isfinite(gt)
        result["covered_heldout_hidden_cells"]=int(truth.sum())
        result["hidden_recall"]=float(np.mean(np.abs(grid[truth]-gt[truth])<=margin))
    return result
