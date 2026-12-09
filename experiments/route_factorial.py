"""Factorial camera-query diagnostic with sealed plans and independently rasterized RGB observations."""
import argparse
import hashlib
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from e1.io import read_json, sha, write_json
from . import round2_route_control as prior
from .real import save


DEV = tuple(range(4101, 4107))
TEST = tuple(range(5101, 5113))
BASELINES = (.075, .13)
AXES = (0, 1)
SPLITS = {"development": DEV, "holdout": TEST}
POLICIES = ("fixed", "global_reveal", "texture", "visible_area", "target_visible", "competition")
F, FRAMES = prior.F, prior.FRAMES
N = 48
UV = prior.UV[(prior.N-N)//2:(prior.N+N)//2,(prior.N-N)//2:(prior.N+N)//2]
X,Y = UV[...,0], UV[...,1]
# Ray centres for 2x2 area sampling in the observation rasterizer.
HI = (np.arange(2*N)+.5)/2-N/2
HX, HY = np.meshgrid(HI,HI)
CENTRES = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
MARGIN = 2.   # Mean net explained segmented pixels per frame, seeded before any test readout.
THRESHOLD = 165


def settings():
    return dict(development=list(DEV),holdout=list(TEST),baselines_m=list(BASELINES),frames=FRAMES,
                axes=["x","y"],baffle=["behind both","between two disputed surfaces"],
                full_factorial="geometry axis x stripe axis x baffle order x baseline x true candidate",
                plan_samples=[5/15,10/15,1.],rgb_threshold=THRESHOLD,min_net_pixels_per_frame=MARGIN,
                no_fit=True,margin_units="pixels per frame",unit="independent nuisance seed",
                primary="holdout paired correct-decision gain vs texture; seed bootstrap CI, wrong and abstain shown",
                secondary="stronger visibility baselines and all agreement/disagreement cases; no subset selection",
                policies=list(POLICIES),code=sha(__file__),old_control=sha(prior.__file__),
                numpy=np.__version__,opencv=cv2.__version__)


def world(seed):
    rng=np.random.default_rng(seed)
    directions=np.eye(2)*rng.choice([-1,1],size=2)[:,None]
    return dict(directions=directions[rng.permutation(2)], radius=rng.uniform(14.7,16.4),
                pos=rng.uniform(9.9,11.5), mark=rng.uniform(1.65,2.2), shield_z=rng.uniform(.77,.86),
                period=rng.uniform(6.5,10.), phase=rng.uniform(0,2*np.pi), contrast=rng.uniform(18,34),
                shade=rng.uniform(195,227), baffles=(3.2,2.0), near=1.51, far=2.48, common=1.75)


def hypotheses(w,axis):
    pair=np.full((2,4),w["common"])
    indices=slice(2*axis,2*axis+2)
    pair[0,indices]=w["near"]
    pair[1,indices]=w["far"]
    return pair


def predict_markers(w, z, baffle, pose):
    cx,cy=pose
    shield=(X+F*cx/w["shield_z"])**2 + (Y+F*cy/w["shield_z"])**2 <= w["radius"]**2
    masks=[]
    for (a,b),depth in zip(w["pos"]*CENTRES,z):
        projected=(X-a+F*cx/depth)**2+(Y-b+F*cy/depth)**2<=w["mark"]**2
        masks.append(projected & ~shield & (depth<baffle))
    return np.stack(masks)


def sensor_rgb(w, z, baffle, texture, pose, rng=None, fraction=0.):
    # Independent opaque back-to-front rendering with subpixel sampling.
    # The planner's masks, selected path and texture-gradient scores are unavailable here.
    cx,cy=pose
    if rng is not None:
        cx,cy=pose + fraction*rng.normal(0,.0012,2)
    axis=HX+F*cx/baffle if texture==0 else HY+F*cy/baffle
    rgb=106+w["contrast"]*np.sin(axis*(2*np.pi/w["period"])+w["phase"])
    for idx in np.argsort(-z):
        depth=z[idx]
        if depth>=baffle:
            continue
        # Test the world-plane hit against the physically sized circular marker.
        px,py=w["pos"]*CENTRES[idx]*depth/F
        hit=(cx+HX*depth/F-px)**2+(cy+HY*depth/F-py)**2<=(w["mark"]*depth/F)**2
        rgb[hit]=w["shade"]
    depth=w["shield_z"]
    opaque=(cx+HX*depth/F)**2+(cy+HY*depth/F)**2<=(w["radius"]*depth/F)**2
    rgb[opaque]=59.
    rgb=rgb.reshape(N,2,N,2).mean((1,3))
    if rng is not None:
        rgb=rgb*rng.uniform(.96,1.04)+rng.normal(0,4,rgb.shape)
    return np.rint(np.clip(rgb,0,255)).astype("uint8")


def observed_triplet(w,pair,baffle,texture):
    diagonal=np.array([.0025,.0025])
    def triplet(z):
        return np.stack([sensor_rgb(w,z,baffle,texture,t*diagonal) for t in (0.,-1.,1.)])
    image=triplet(pair[0])
    if not np.array_equal(image,triplet(pair[1])):
        raise ValueError("Disputed depths are already distinguishable in the three input images")
    return image


def planner(w,pair,baffle,images,baseline):
    # Both feasible surface layouts are supplied symmetrically. No truth, axis label or evaluation noise.
    ref=images[0].astype(float)
    gy,gx=np.gradient(ref)
    annulus=(X**2+Y**2>(w["radius"]+3)**2)&(X**2+Y**2<22**2)
    disputed=pair[0]!=pair[1]
    scores=[]
    for direction in w["directions"]:
        reveal,vis,target,disagree=[],[],[],[]
        for t in (5/15,10/15,1.):
            pose=t*baseline*direction
            a,b=[predict_markers(w,z,baffle,pose) for z in pair]
            visible_a,visible_b=a.any(0),b.any(0)
            vis.append((visible_a.sum()+visible_b.sum())/2)
            target.append((a[disputed].any(0).sum()+b[disputed].any(0).sum())/2)
            disagree.append(np.count_nonzero(visible_a!=visible_b))
            # Fraction of the originally occluded backdrop ray area newly exposed.
            delta=F*pose*(1/w["shield_z"]-1/baffle)
            hidden=X**2+Y**2<=w["radius"]**2
            reveal.append(np.mean(((X[hidden]+delta[0])**2+(Y[hidden]+delta[1])**2)>w["radius"]**2))
        scores.append(dict(fixed=0.,texture=float(np.mean(np.abs((gx*direction[0]+gy*direction[1])[annulus]))),
                           global_reveal=float(np.mean(reveal)),visible_area=float(np.mean(vis)),
                           target_visible=float(np.mean(target)),competition=float(np.mean(disagree))))
    pick={p:int(np.argmax(np.round([s[p] for s in scores],9))) for p in POLICIES}
    return scores,pick


def key(geo,tex,order,b):
    return f"g{geo}-t{tex}-o{order}-b{b}"


def freeze(out):
    out.mkdir(parents=True,exist_ok=True)
    spec=settings()
    manifest=out/"protocol.json"
    if manifest.exists() and read_json(manifest)!=spec:
        raise ValueError("Use a new directory for a different code or protocol")
    write_json(manifest,spec)
    hashes={}
    for seed in DEV+TEST:
        w=world(seed)
        records={}
        for geo,tex,order,b in product(AXES,AXES,AXES,range(len(BASELINES))):
            pair=hypotheses(w,geo)
            images=observed_triplet(w,pair,w["baffles"][order],tex)
            scores,picks=planner(w,pair,w["baffles"][order],images,BASELINES[b])
            if abs(scores[0]["global_reveal"]-scores[1]["global_reveal"])>1e-12:
                raise ValueError("Unmatched whole-scene coverage")
            records[key(geo,tex,order,b)]=dict(scores=scores,picks=picks,
                  input_sha256=hashlib.sha256(images.tobytes()).hexdigest())
        for tex,order,b in product(AXES,AXES,AXES):
            if records[key(0,tex,order,b)]["input_sha256"]!=records[key(1,tex,order,b)]["input_sha256"]:
                raise ValueError("Moving disputed geometry changed the source RGB triplet")
            x,y=[records[key(0,t,order,b)]["scores"] for t in AXES]
            if not np.allclose([s["texture"] for s in x],[s["texture"] for s in reversed(y)],rtol=0,atol=1e-10):
                raise ValueError("Texture intervention also changed observed gradient density")
        dst=out/f"plan-{seed}.json"
        data=dict(seed=seed,protocol=sha(manifest),directions=w["directions"].tolist(),routes=records)
        if dst.exists() and read_json(dst)!=data:
            raise ValueError("Frozen selection changed")
        write_json(dst,data)
        hashes[str(seed)]=sha(dst)
    write_json(out/"sealed-plans.json",dict(protocol=sha(manifest),plans=hashes))
    print("Frozen plans",len(hashes)*16,flush=True)


def read_clip(frames,templates):
    # The reader sees measured RGB and both possible marker masks, never a true state index.
    detected=frames>=THRESHOLD
    loss=np.count_nonzero(templates!=detected[None,...],axis=(1,2,3))/len(frames)
    decision=None if abs(loss[0]-loss[1])<=MARGIN else int(loss.argmin())
    return dict(loss=loss.tolist(),decision=decision,detected_pixels=int(detected.sum()))


def score(out,split):
    lock=out/"sealed-plans.json"
    seal=read_json(lock)
    if (read_json(out/"protocol.json")!=settings() or sha(out/"protocol.json")!=seal["protocol"]
            or set(seal["plans"])!={str(s) for s in DEV+TEST}):
        raise ValueError("Incomplete or altered plan")
    for s in DEV+TEST:
        if sha(out/f"plan-{s}.json")!=seal["plans"][str(s)]:
            raise ValueError("Plan file changed after selection")
    for seed in SPLITS[split]:
        plan=read_json(out/f"plan-{seed}.json")
        dst=out/f"readout-{seed}.json"
        archive=out/f"rgb-{seed}.npz"
        if dst.exists():
            old=read_json(dst)
            if (old["sealed"]!=sha(lock) or old["seed"]!=seed or len(old["rows"])!=32
                    or sha(archive)!=old["clip_archive_sha256"]):
                raise ValueError("Readout file identity mismatch")
            continue
        start=perf_counter()
        w=world(seed)
        rows=[]
        clips={}
        for geo,order,b,rid in product(AXES,AXES,range(len(BASELINES)),range(2)):
            pair=hypotheses(w,geo)
            wall=w["baffles"][order]
            poses=np.linspace(0,1,FRAMES)[:,None]*BASELINES[b]*w["directions"][rid]
            templates=np.stack([[predict_markers(w,z,wall,p).any(0) for p in poses] for z in pair])
            for tex,truth in product(AXES,AXES):
                # Matched noise across routes, texture arms, geometry and twins.
                rng=np.random.default_rng([seed,b,702])
                clip=np.stack([sensor_rgb(w,pair[truth],wall,tex,p,rng,t/(FRAMES-1))
                               for t,p in enumerate(poses)])
                observation=read_clip(clip,templates)
                index=key(geo,tex,order,b)
                clip_key=f"{index}-h{truth}-r{rid}"
                clips[clip_key]=clip
                observation.update(clip_key=clip_key,clip_sha256=hashlib.sha256(clip.tobytes()).hexdigest())
                if rid==0:
                    rows.append(dict(index=index,geo=geo,tex=tex,order=order,baseline=b,truth=truth,
                                     picks=plan["routes"][index]["picks"],routes=[observation]))
                else:
                    row=next(r for r in rows if r["index"]==index and r["truth"]==truth)
                    row["routes"].append(observation)
        save(archive,**clips)
        write_json(dst,dict(seed=seed,sealed=sha(lock),clip_archive_sha256=sha(archive),
                            seconds=perf_counter()-start,rows=rows))
        print(split,seed,len(rows),flush=True)


def describe(rows):
    result={}
    for policy in (*POLICIES,"random"):
        counts=np.zeros(3)
        for row in rows:
            indices=range(2) if policy=="random" else [row["picks"][policy]]
            for i in indices:
                answer=row["routes"][i]["decision"]
                j=2 if answer is None else int(answer!=row["truth"])
                counts[j]+=1/len(indices)
        result[policy]=dict(zip(("correct","wrong","abstain"),counts.tolist()))
    return dict(n=len(rows),seeds=len({r["seed"] for r in rows}),policies=result)


def summarize(out):
    result={}
    for split,seeds in SPLITS.items():
        rows=[]
        digests={}
        for seed in seeds:
            path=out/f"readout-{seed}.json"
            saved=read_json(path)
            if (saved["sealed"]!=sha(out/"sealed-plans.json") or len(saved["rows"])!=32
                    or sha(out/f"rgb-{seed}.npz")!=saved["clip_archive_sha256"]):
                raise ValueError("Mixed or incomplete readout")
            digests[str(seed)]=sha(path)
            rows.extend(dict(r,seed=seed) for r in saved["rows"])
        reports=dict(all=describe(rows))
        for name in ("texture","global_reveal","visible_area","target_visible","fixed"):
            for equal in (False,True):
                subset=[r for r in rows if (r["picks"][name]==r["picks"]["competition"])==equal]
                reports[f"competition_{name}_{'agree' if equal else 'disagree'}"]=describe(subset)
        for col in ("geo","tex","order","baseline"):
            for value in AXES:
                reports[f"{col}_{value}"]=describe([r for r in rows if r[col]==value])
        per_seed={str(s):describe([r for r in rows if r["seed"]==s]) for s in seeds}
        # Paired uncertainty at independent seed level; never resample individual twins or routes.
        rng=np.random.default_rng(11831)
        idx=rng.integers(0,len(seeds),(10000,len(seeds)))
        intervals={}
        for p in ("texture","visible_area","target_visible","global_reveal","fixed","random"):
            delta=np.array([(v["policies"]["competition"]["correct"]-v["policies"][p]["correct"])/v["n"]
                            for v in per_seed.values()])
            intervals[p]=dict(accuracy_gain=float(delta.mean()),
                              bootstrap95=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist())
        result[split]=dict(reports=reports,per_seed=per_seed,paired=intervals,readout_sha256=digests,
                           nominal_queries_per_policy=len(rows),nominal_frames=len(rows)*FRAMES,
                           diagnostic_queries=2*len(rows),diagnostic_frames=2*len(rows)*FRAMES)
    write_json(out/"summary.json",result)
    print(result["holdout"]["reports"]["all"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["freeze","score","summary"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=SPLITS)
    a=p.parse_args()
    cv2.setNumThreads(1)
    if a.stage=="freeze":
        freeze(a.out)
    elif a.stage=="score":
        if not a.split:
            p.error("score requires a prespecified --split")
        score(a.out,a.split)
    else:
        summarize(a.out)


if __name__=="__main__":
    main()
