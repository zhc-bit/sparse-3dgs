"""Score frozen target pixels against two *specified* depths, without fitting a surface."""
import numpy as np

from e1.io import backproject,project


def input_checks(uv,z,K,E,matches):
    """Use original 22/28 measured correspondences only at their own chart pixels."""
    state=np.zeros((len(uv),2,2),np.int8)  # 0 unavailable, 1 all agree, -1 at least one conflict
    for j,pixel in enumerate(uv):
        use=np.isfinite(matches).all(1)&(np.rint(matches[:,1:3])==np.rint(pixel)).all(1)
        use &= np.linalg.norm(matches[:,1:3]-pixel,axis=1)<=.5
        for camera in (1,2):
            rows=matches[use&(matches[:,0]==camera)]
            if not len(rows):
                continue
            for variant,depth in enumerate(z[j]):
                xyz=backproject(rows[:,1:3],np.full(len(rows),depth),K[0])
                xy,cz=project(xyz,K[camera],E[camera])
                good=(cz>0)&(np.linalg.norm(xy-rows[:,3:5],axis=1)<=1.5)
                state[j,camera-1,variant]=1 if good.all() else -1
    return state


def choose(uv,z,K,poses,tracks,noise,original):
    """Four exposures selected by sequence position before pose/track validity is known."""
    if (tracks.shape!=(len(poses),len(uv),2) or len(poses)<4 or noise.shape!=(len(poses),)
            or z.shape!=(len(uv),2) or original.shape!=(len(uv),2,2)):
        raise ValueError("Unexpected weak target arrays or fewer than four supplied exposures")
    ids=np.ceil(np.arange(1,5)*len(poses)/4).astype(int)-1
    eps=np.maximum(2.,2.5*noise[ids])
    rays=[backproject(uv,z[:,k],K) for k in (0,1)]
    error=np.full((len(uv),4,2),np.nan)
    gap=np.full((len(uv),4),np.nan)
    possible=np.full_like(gap,np.nan)
    # Finite gate, cheirality and in-frame checks apply to *both* candidates.
    for j,f in enumerate(ids):
        if not np.isfinite(poses[f]).all() or not np.isfinite(eps[j]):
            continue
        if noise[f]<0:
            raise ValueError("Negative held-anchor reprojection noise")
        geometry_ok=np.ones(len(uv),bool)
        points=[]
        for ray in rays:
            xy,depth=project(ray,K,poses[f]); points.append(xy)
            geometry_ok &= (depth>0)&np.isfinite(xy).all(1)&((xy>=0)&(xy<=255)).all(1)
        possible[geometry_ok,j]=np.linalg.norm(points[0][geometry_ok]-points[1][geometry_ok],axis=1)
        ok=geometry_ok&np.isfinite(tracks[f]).all(1)&((tracks[f]>=0)&(tracks[f]<=255)).all(1)
        gap[ok,j]=possible[ok,j]
        for k in (0,1):
            error[ok,j,k]=np.linalg.norm(points[k][ok]-tracks[f,ok],axis=1)
    votes=np.zeros((len(uv),4),np.int8)
    for k in (0,1):
        winner,loser=error[:,:,k],error[:,:,1-k]
        vote=(gap>=2*eps)&(winner<=eps)&(loser>eps)&(loser-winner>=eps)
        votes[vote]=1 if k==1 else -1
    spatial=(votes==-1).sum(1);joint=(votes==1).sum(1)
    verdict=np.zeros(len(uv),np.int8)
    verdict[(spatial>=2)&(joint==0)]=-1
    verdict[(joint>=2)&(spatial==0)]=1
    veto=(original[:,:,1]<0).any(1)
    selection=(verdict==1)&~veto
    return dict(exposure_ids=ids,noise_floor_px=eps,reprojection_px=error,candidate_separation_px=gap,
        separation_without_target_track_px=possible,theoretically_separable_frames=(possible>=2*eps).sum(1),
        votes=votes,verdict=verdict,select_joint=selection,original_input_state=original,
        certified_pair=(original==1).all((1,2)),joint_input_contradiction=veto,
        separable_frames=(gap>=2*eps).sum(1),tracked_pose_frames=np.isfinite(gap).sum(1))


def score(d,truth):
    xy=np.rint(d["uv"]).astype(int);gt=truth[xy[:,1],xy[:,0]]
    ok=np.isfinite(gt)&(gt>0)
    errs=abs(d["candidates_m"]*1000-gt[:,None])
    a,b=errs[ok].T;v=d["verdict"][ok];take=d["select_joint"][ok]
    selected=np.where(take,b,a);delta=selected-a
    strict=np.where(take&d["certified_pair"][ok],b,a)
    mean=lambda y:float(np.mean(y)) if len(y) else None
    decided=v!=0;unequal=d["candidates_m"][ok,0]!=d["candidates_m"][ok,1]
    favored=np.where(v==1,b,a);other=np.where(v==1,a,b)
    right=decided&(favored<other);wrong=decided&(favored>other)
    rows=[]
    for j,(x,y) in enumerate(xy[ok]):
        rows.append(dict(x=int(x),y=int(y),spatial_error_mm=float(a[j]),joint_error_mm=float(b[j]),
            selected_error_mm=float(selected[j]),strict_selected_error_mm=float(strict[j]),selected_joint=bool(take[j])))
    return dict(seeds=len(xy),valid_gt=int(ok.sum()),effective_switches=int(take.sum()),
        coverage=mean(take),video_spatial=int((v==-1).sum()),video_joint=int((v==1).sum()),
        video_abstained=int((v==0).sum()),unequal_valid=int(unequal.sum()),decided=int(decided.sum()),
        correct_verdict=int(right.sum()),incorrect_verdict=int(wrong.sum()),tied_truth_verdict=int((decided&(favored==other)).sum()),
        winner_accuracy_excluding_ties=mean(right[right|wrong]),decided_coverage_on_unequal=mean(decided[unequal]),
        correct_spatial=int((right&(v==-1)).sum()),incorrect_spatial=int((wrong&(v==-1)).sum()),
        correct_joint=int((right&(v==1)).sum()),incorrect_joint=int((wrong&(v==1)).sum()),switched_better=int((delta<0).sum()),
        switched_worse=int((delta>0).sum()),switched_equal=int((take&(delta==0)).sum()),
        harm_gt5mm=int((delta>5).sum()),harm_gt20mm=int((delta>20).sum()),
        benefit_gt5mm=int((delta< -5).sum()),benefit_gt20mm=int((delta< -20).sum()),
        dual_input_verified=int(d["certified_pair"][ok].sum()),switches_dual_verified=int((take&d["certified_pair"][ok]).sum()),
        video_match_but_input_veto=int(((v==1)&d["joint_input_contradiction"][ok]).sum()),
        spatial_mae_mm=mean(a),joint_only_mae_mm=mean(b),selected_mae_mm=mean(selected),
        strict_selected_mae_mm=mean(strict),two_candidate_oracle_mae_mm=mean(np.minimum(a,b)),
        net_benefit_mm=mean(-delta)),rows
