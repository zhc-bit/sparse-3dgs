"""Equal-visibility, equal-baseline synthetic counterfactual. Planner cannot inspect the observed query."""
import argparse
from itertools import product
import hashlib
from pathlib import Path

import cv2
import numpy as np

from e1.io import project, read_json, sha, write_json
from .real import save


DEV=tuple(range(6120,6126))
TEST=tuple(range(7280,7292))
B={"short":.055,"long":.135,"rotation_null":0.}
NOISE=("clean","joint")
POLICIES=("fixed","visibility","translation","generic_mean_flow","generic_max_flow","weighted_flow","competition")
T=12
F=76.
N=96
C=(N-1)/2
K=np.array([[F,0,C],[0,F,C],[0,0,1.]])
TARGET=np.array([[-.31,-.087],[-.31,.087],[.31,-.087],[.31,.087]])
ANCHOR=np.array([[-.45,-.36],[-.15,-.37],[.17,-.36],[.45,-.35],[-.44,.37],[-.14,.36],[.16,.37],[.44,.36]])
Z_ANCHOR=np.array([1.35,2.7,1.65,2.4,2.4,1.65,2.7,1.35])
CENTER=np.vstack([TARGET,ANCHOR])*F+C
YY,XX=np.indices((N,N),dtype=np.float32)
GAP=.14
SIGMA=1.0


def xyz(ray,z):
    return np.c_[ray,np.ones(len(ray))]*np.asarray(z)[:,None]


def fixture(seed):
    rng=np.random.default_rng(seed)
    rho=rng.uniform(.48,.63)
    return dict(rho=rho,wide=rng.uniform(.22,.32),narrow=rng.uniform(.015,.045),
                order=rng.permutation([-1,1]).tolist(), sign=rng.choice([-1.,1.]),
                amp=rng.uniform(.45,1.3),phase=rng.uniform(0,2*np.pi),
                x_bias=rng.uniform(-1,1),y_bias=rng.uniform(-.4,.4))


def candidates(w,wide_side):
    drho=np.where(np.arange(4)//2==wide_side,w["wide"],w["narrow"])
    return np.stack([xyz(TARGET,1/(w["rho"]+sign*drho/2)) for sign in (-1,1)])


def yaw(phi):
    c,s=np.cos(phi),np.sin(phi)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


def nominal(w,route,tag,t):
    sign=w["order"][route]
    if tag=="rotation_null":
        return np.zeros(3),yaw(t*sign*.035)
    direction=np.array([sign*.31,0,1.])/np.sqrt(1+.31**2)
    return t*B[tag]*direction,np.eye(3)


def projection(points,R,c):
    e=np.eye(4)
    e[:3,:3]=R
    e[:3,3]=-R@c
    return project(points,K,e)[0]


def plan(w,pair,tag):
    # Only geometry of the feasible pair, nominal cameras, and a uniform reference-depth surrogate.
    common=xyz(TARGET,np.full(4,1/w["rho"]))
    drho=np.abs(1/pair[0,:,2]-1/pair[1,:,2])
    scores=[]
    for route in (0,1):
        sep=[];flow=[];visible=[]
        for t in np.linspace(0,1,T):
            c,R=nominal(w,route,tag,t)
            p,q=[projection(z,R,c) for z in pair]
            edges=np.vstack([p,q])
            visible.append(np.all((edges>=5)&(edges<N-5)))
            sep.append(np.linalg.norm(p-q,axis=1))
            flow.append(np.linalg.norm(projection(common,R,c)-CENTER[:4],axis=1))
        if not all(visible):
            raise ValueError("A candidate target leaves the sensor")
        scores.append(dict(fixed=0.,visibility=1.,translation=B[tag],
                      generic_mean_flow=float(np.mean(flow)),generic_max_flow=float(np.max(flow)),
                      weighted_flow=float(np.sqrt(np.mean((np.asarray(flow)*drho)**2))),
                      competition=float(np.sqrt(np.mean(np.square(sep))))))
    for k in ("visibility","translation","generic_mean_flow","generic_max_flow"):
        if not np.isclose(scores[0][k],scores[1][k],rtol=0,atol=1e-10):
            raise ValueError("Unmatched candidate-free baseline: "+k)
    return scores,{k:int(np.argmax(np.round([r[k] for r in scores],9))) for k in POLICIES}


def render(points,c,R):
    # Physical Gaussian ink dots on frontoparallel small planes. Inverse ray/plane texture sampling.
    uv=points[:,:2]/points[:,2:]*F+C
    dots=np.vstack([points,xyz(ANCHOR,Z_ANCHOR)])
    tex=np.vstack([uv,CENTER[4:]])
    camera=(dots-c)@R.T
    centres=F*camera[:,:2]/camera[:,2:]+C
    if not np.all((centres>=4)&(centres<N-4)):
        raise ValueError("True dot should be visible throughout a query")
    im=np.full((N,N),24.)
    for (x,y),(u,v),z in zip(centres,tex,dots[:,2]):
        x0,x1=max(0,int(x)-4),min(N,int(x)+6)
        y0,y1=max(0,int(y)-4),min(N,int(y)+6)
        rx=(XX[y0:y1,x0:x1].astype(float)-C)/F
        ry=(YY[y0:y1,x0:x1].astype(float)-C)/F
        rays=np.stack([rx,ry,np.ones_like(rx)],axis=-1)@R
        hits=c+rays*((z-c[2])/rays[:,:,2:3])
        delta=F*hits[:,:,:2]/z+C-[u,v]
        ink=205*np.exp(-np.sum(delta**2,axis=-1)/(2*SIGMA**2))
        patch=im[y0:y1,x0:x1]
        np.maximum(patch,24+ink,out=patch)
    return np.rint(im).astype(np.uint8)


def references(pair):
    inputs=[]
    for points in pair:
        inputs.append(np.stack([render(points,np.zeros(3),yaw(t)) for t in (0.,.019,-.019)]))
    if not np.array_equal(*inputs):
        raise ValueError("Three input photographs reveal the proposed depth difference")
    return hashlib.sha256(inputs[0].tobytes()).hexdigest()


def sensor_clip(w,points,route,tag,noise,seed):
    # No template, route score, competing geometry, or truth index enters this renderer.
    rng=np.random.default_rng([seed,8301])
    images=[];rotations=[]
    for t in np.linspace(0,1,T):
        c,R=nominal(w,route,tag,t)
        im=render(points,c,R)
        if noise=="joint":
            # Smooth central image distortion plus time-correlated drift, common to both twins/queries.
            env=np.exp(-((YY-C)/15)**2)
            temporal=t*(.8+.2*np.sin(2*np.pi*t+w["phase"]))
            dx=w["amp"]*temporal*env*(w["sign"]*(XX-C)/26+w["x_bias"])
            dy=w["amp"]*temporal*env*w["y_bias"]
            im=cv2.remap(im,(XX-dx).astype("float32"),(YY-dy).astype("float32"),cv2.INTER_LINEAR)
            im=np.rint(np.clip(im.astype(float)+rng.normal(0,3.5,im.shape),0,255)).astype("uint8")
        images.append(im);rotations.append(R)
    return np.stack(images),np.stack(rotations)


def track_frames(frames):
    tracks=[];prev=CENTER.copy()
    for im in frames:
        points=[]
        for u,v in prev:
            x,y=np.rint([u,v]).astype(int)
            patch=im[y-4:y+5,x-4:x+5].astype(float)
            if patch.shape!=(9,9):
                return None
            w=np.maximum(patch-42,0)
            if w.sum()<120:
                return None
            points.append([x-4+(w.sum(0)@np.arange(9))/w.sum(),y-4+(w.sum(1)@np.arange(9))/w.sum()])
        prev=np.array(points);tracks.append(prev)
    return np.stack(tracks)


def fit_pose(anchor_pixels,R):
    obs=(anchor_pixels-C)/F
    coords=xyz(ANCHOR,Z_ANCHOR)@R.T
    # Known calibrated rotation; metric translation solved only from eight external fiducials.
    A=np.zeros((len(ANCHOR),2,3))
    A[:,0,0]=A[:,1,1]=1.
    A[:,:,2]=-obs
    b=obs*coords[:,2:]-coords[:,:2]
    t,_,rank,_=np.linalg.lstsq(A.reshape(-1,3),b.ravel(),rcond=None)
    if rank!=3:
        return None
    return -R.T@t


def read_clip(frames,rotations,pair):
    tracks=track_frames(frames)
    if tracks is None:
        return dict(answer=None,reason="track_failed")
    poses=[];errors=[[],[]]
    for track,R in zip(tracks,rotations):
        c=fit_pose(track[4:],R)
        if c is None:
            return dict(answer=None,reason="pose_failed")
        poses.append(c)
        for k,z in enumerate(pair):
            errors[k].append(np.linalg.norm(projection(z,R,c)-track[:4],axis=1))
    loss=np.sqrt(np.mean(np.square(errors),axis=(1,2)))
    verdict=None if abs(loss[0]-loss[1])<=GAP else int(loss.argmin())
    return dict(answer=verdict,reason="small_gap" if verdict is None else "decided",
                loss_px=loss.tolist(),estimated_endpoint_m=poses[-1].tolist(),
                observed_target_hash=hashlib.sha256(tracks[:,:4].tobytes()).hexdigest())


def spec():
    return dict(dev=list(DEV),holdout=list(TEST),T=T,focal=F,size=N,baselines=B,noise=list(NOISE),policies=list(POLICIES),
                score="RMS competing hypothesis screen separation; all 4 targets visible under both",
                rotation_input="same centre, calibrated yaw 0/+0.019/-0.019 radians, shared exposing both hypotheses",
                gap_px=GAP,fit="no fitted thresholds",primary="joint noise, translating heldout, correct/wrong/abstain",
                negative_control="known rotation only; estimated translation still fitted from observed anchors",
                primary_reference="generic mean/max flow at uniform nominal depth; matched visibility, duration, baseline",
                correlation="bootstrap whole paired nuisance seed, preserve geometry side/twin/noise/route",
                code=sha(__file__),numpy=np.__version__,opencv=cv2.__version__)


def write_fixed(path,value):
    if path.exists() and read_json(path)!=value:
        raise ValueError("Frozen content has changed, choose a new run")
    write_json(path,value)


def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    write_fixed(out/"protocol.json",spec())
    hashes={}
    for seed in DEV+TEST:
        w=fixture(seed)
        rows={}
        for side in (0,1):
            pair=candidates(w,side);same=references(pair)
            for tag in B:
                scores,picks=plan(w,pair,tag)
                rows[f"{side}-{tag}"]=dict(scores=scores,picks=picks,input_sha256=same)
        f=out/f"plan-{seed}.json"
        write_fixed(f,dict(seed=seed,protocol=sha(out/"protocol.json"),directions=w["order"],rows=rows))
        hashes[str(seed)]=sha(f)
    write_fixed(out/"sealed.json",dict(protocol=sha(out/"protocol.json"),plans=hashes))
    print("sealed",len(hashes)*6,"route choices",flush=True)


def evaluate(out,split):
    seal=read_json(out/"sealed.json")
    if (read_json(out/"protocol.json")!=spec() or seal["protocol"]!=sha(out/"protocol.json")
            or set(seal["plans"])!={str(s) for s in DEV+TEST}
            or any(sha(out/f"plan-{s}.json")!=h for s,h in seal["plans"].items())):
        raise ValueError("Plan or source changed")
    for seed in (DEV if split=="development" else TEST):
        path=out/f"score-{seed}.json";file=out/f"clips-{seed}.npz"
        if path.exists():
            old=read_json(path)
            if old["sealed"]!=sha(out/"sealed.json") or sha(file)!=old["archive"] or len(old["cases"])!=24:
                raise ValueError("Invalid prior readout")
            continue
        w=fixture(seed);plans=read_json(out/f"plan-{seed}.json")["rows"];records=[];clips={}
        for side,tag,noise,truth in product((0,1),B,NOISE,(0,1)):
            pair=candidates(w,side);by_route=[]
            for rid in (0,1):
                frames,rot=sensor_clip(w,pair[truth],rid,tag,noise,seed)
                key=f"s{side}-{tag}-{noise}-h{truth}-r{rid}"
                clips[key]=frames
                measured=read_clip(frames,rot,pair)
                by_route.append(dict(clip=key,**measured))
            records.append(dict(side=side,motion=tag,noise=noise,truth=truth,
                                picks=plans[f"{side}-{tag}"]["picks"],routes=by_route))
        save(file,**clips)
        write_json(path,dict(seed=seed,sealed=sha(out/"sealed.json"),cases=records,archive=sha(file)))
        print(split,seed,len(records),flush=True)


def report(rows):
    result={}
    for p in (*POLICIES,"uniform"):
        counts=np.zeros(3)
        for r in rows:
            ids=range(2) if p=="uniform" else [r["picks"][p]]
            for i in ids:
                out=r["routes"][i]["answer"]
                j=2 if out is None else int(out!=r["truth"])
                counts[j]+=1/len(ids)
        result[p]=counts.tolist()
    return dict(cases=len(rows),independent_seeds=len(set(r["seed"] for r in rows)),correct_wrong_abstain=result)


def summary(out):
    result={}
    for split,seeds in (("development",DEV),("holdout",TEST)):
        rows=[]
        for s in seeds:
            saved=read_json(out/f"score-{s}.json")
            if saved["sealed"]!=sha(out/"sealed.json") or sha(out/f"clips-{s}.npz")!=saved["archive"]:
                raise ValueError("Missing or altered readouts")
            rows.extend(dict(r,seed=s) for r in saved["cases"])
        groups=dict(all=report(rows))
        for noise in NOISE:
            for motion in (*B,"translation"):
                data=[r for r in rows if r["noise"]==noise and
                      (r["motion"]!="rotation_null" if motion=="translation" else r["motion"]==motion)]
                groups[noise+"_"+motion]=report(data)
        primary=[r for r in rows if r["noise"]=="joint" and r["motion"]!="rotation_null"]
        for p in POLICIES[:-1]:
            for same in (True,False):
                group=[r for r in primary if (r["picks"][p]==r["picks"]["competition"])==same]
                groups[f"joint_translation_{p}_{'agree' if same else 'disagree'}"]=report(group)
        per_seed={str(s):report([r for r in primary if r["seed"]==s]) for s in seeds}
        rng=np.random.default_rng(31988);idx=rng.integers(0,len(seeds),(10000,len(seeds)))
        gains={}
        for p in ("generic_mean_flow","weighted_flow","uniform"):
            delta=np.array([(np.array(r["correct_wrong_abstain"]["competition"])-r["correct_wrong_abstain"][p])/
                             r["cases"] for r in per_seed.values()])
            gains[p]=dict(estimate=delta.mean(0).tolist(),seed_bootstrap95=np.percentile(delta[idx].mean(1),[2.5,97.5],axis=0).tolist())
        result[split]=dict(groups=groups,primary_per_seed=per_seed,primary_gains=gains,
                           queries_per_policy=len(rows),exhaustive_queries=2*len(rows),frames_per_query=T)
    write_json(out/"summary.json",result)
    print(result["holdout"]["groups"]["joint_translation"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["freeze","score","summary"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=["development","holdout"])
    a=p.parse_args();cv2.setNumThreads(1)
    if a.stage=="freeze": freeze(a.out)
    elif a.stage=="score":
        if not a.split: p.error("score needs a split")
        evaluate(a.out,a.split)
    else: summary(a.out)


if __name__=="__main__":
    main()
