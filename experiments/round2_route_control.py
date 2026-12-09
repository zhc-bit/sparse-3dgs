"""Frozen analytic two-depth query test with a circular occluder and oriented texture."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
from time import perf_counter

import cv2
import numpy as np

from e1.io import read_json, sha, write_json


N = 96
F = 110.
UV = np.stack(np.meshgrid(np.arange(N), np.arange(N)), -1).astype(float) - (N-1)/2
B = (.035, .085, .16)
FRAMES = 16
SEEDS = tuple(range(2301,2333))
DEPTHS = (.89,1.11)
MARGIN = 3.0  # Mean absolute-intensity residual difference (8-bit values).
POLICIES = ("none", "fixed", "reveal", "displacement", "texture_direction", "candidate")
CV_THREADS = 1


def fixture(seed):
    rng = np.random.default_rng(seed)
    def unit(theta):
        return np.stack([np.cos(theta), np.sin(theta)], -1)
    n = unit(rng.uniform(0,np.pi))
    phi = rng.uniform(0,2*np.pi)
    dirs = unit(phi + np.arange(4)*np.pi/4) * rng.choice([-1,1],size=(4,1))
    dirs = dirs[rng.permutation(4)]  # frozen common tie order, independent of truth
    ell = unit(rng.uniform(0,np.pi))
    major = rng.uniform(14,17)
    contrast = (0., 8., 40., 40., 55., 55., 65., 65.)[(seed-SEEDS[0])%8]
    return dict(n=n, dirs=dirs, ellipse=ell, axes=np.array([major,major*rng.uniform(.96,1.)]),
                center=rng.uniform(-2,2,2), z=rng.uniform(1.85,2.35), occ=rng.uniform(.8,1.1),
                period=rng.uniform(6,10), phase=rng.uniform(0,2*np.pi), contrast=contrast)


def occluded(q, c, v):
    a = q + F*c/v["occ"] - v["center"]
    e = v["ellipse"]
    xy = np.stack([a @ e, a @ np.array([-e[1],e[0]])],-1)
    return np.sum((xy/v["axes"])**2,axis=-1)<=1


def image(v, z, c):
    # A fronto-parallel surface is textured in its reference-ray coordinate.
    # Quantizing the analytic phase prevents roundoff in the exactly invariant tangent views.
    phase = np.round((UV + F*c/z) @ v["n"], 9) * (2*np.pi/v["period"]) + v["phase"]
    band = .72*np.sin(phase) + .28*np.sin(phase*1.67+.3)
    background = 125+v["contrast"]*band
    foreground = 60 + 13*np.sin((UV[...,0]+F*c[0]/v["occ"])*.2)
    return np.rint(np.where(occluded(UV,c,v), foreground,background)).astype("uint8")


def sources(v, z):
    tangent = np.array([-v["n"][1],v["n"][0]])
    return np.stack([image(v,z,t*tangent) for t in (0.,-.012,.012)])


def planner(v, ref, dirs, baseline):
    zs = v["z"]*np.array(DEPTHS)
    # The three real inputs have the common occluder. Only assess support hidden in all three.
    tangent = np.array([-v["n"][1],v["n"][0]])
    hidden = np.ones((N,N),bool)
    for c in (np.zeros(2), -.012*tangent,.012*tangent):
        for z in zs:
            hidden &= occluded(UV-F*c/z,c,v)
    # The intensity gradient is from the observation, outside the foreground edge.
    visible = cv2.erode((~occluded(UV,np.zeros(2),v)).astype("uint8"),np.ones((7,7),np.uint8)).astype(bool)
    visible &= (np.abs(UV)<29).all(-1)
    grad = np.stack([cv2.Sobel(ref.astype(float),cv2.CV_64F,x,y,ksize=3,scale=1/8)
                     for x,y in ((1,0),(0,1))],-1)
    uv,g = UV[visible][::3],grad[visible][::3]
    scores=[]
    for direction in dirs:
        reveal, difference, texture = [],[],[]
        for frac in (5/15,10/15,1.):
            c=direction*baseline*frac
            shared=np.ones(len(uv),bool)
            exposed=[]
            for z in zs:
                q=uv-F*c/z
                shared &= (~occluded(q,c,v)) & (np.abs(q)<(N/2-3)).all(1)
                exposed.append(np.mean(~occluded(UV[hidden]-F*c/z,c,v)))
            reveal.append(np.mean(exposed))
            delta=F*c*(1/zs[0]-1/zs[1])
            difference.append(np.mean(np.abs(g@delta)*shared))
            texture.append(np.mean(np.abs(g@direction)))
        scores.append(dict(reveal=float(np.mean(reveal)), candidate=float(np.mean(difference)),
                           texture_direction=float(np.mean(texture)), displacement=float(F*baseline*abs(1/zs[0]-1/zs[1]))))
    picks={"none":None,"fixed":0}
    for k in ("reveal","displacement","texture_direction","candidate"):
        # Suppress numerical ties. Nuisance-parameter order was randomized before rendering.
        picks[k]=int(np.argmax(np.round([r[k] for r in scores],9)))
    return picks,scores


def sample(im, uv):
    pixels=(uv+(N-1)/2).astype("float32").reshape(-1,1,2)
    return cv2.remap(im.astype("float32"),pixels,None,cv2.INTER_LINEAR).ravel()


def observe(v, ref, route, z, seed, group, truth, rid):
    zs=v["z"]*np.array(DEPTHS)
    bg=cv2.erode((~occluded(UV,np.zeros(2),v)).astype("uint8"),np.ones((5,5),np.uint8)).astype(bool)
    bg &= (np.abs(UV)<32).all(-1)
    uv=UV[bg][::5]
    rr=ref[bg][::5].astype(float)
    candidates=[[],[]]
    rng=np.random.default_rng([seed,group,truth,193])
    for j,t in enumerate(np.linspace(0.,1.,FRAMES)):
        c=t*route
        clean=image(v,z,c)
        # Reuse the same exogenous sensor noise realization for every direction of a twin.
        im=np.clip(clean.astype(float)+rng.normal(0,2.,(N,N)),0,255)
        qi=[uv-F*c/zz for zz in zs]
        ok=np.ones(len(uv),bool)
        for q in qi:
            ok &= (~occluded(q,c,v)) & (np.abs(q)<N/2-3).all(1)
        for k,q in enumerate(qi):
            candidates[k].append(np.abs(sample(im,q[ok])-rr[ok]))
    loss=np.array([np.concatenate(a).mean() for a in candidates])
    decision=None if abs(loss[0]-loss[1])<=MARGIN else int(np.argmin(loss))
    return dict(route=rid,loss=loss.tolist(),decision=decision,
                correct=int(decision==truth),wrong=int(decision is not None and decision!=truth),
                abstain=int(decision is None),observations=int(sum(len(a) for a in candidates[0])))


def scene(seed):
    v=fixture(seed)
    source=sources(v,v["z"]*DEPTHS[0])
    if not np.array_equal(source,sources(v,v["z"]*DEPTHS[1])):
        raise ValueError("The training triplet leaked the twin geometry")
    rows=[]
    for group,baseline in enumerate(B):
        selected,scores=planner(v,source[0],v["dirs"],baseline)
        for truth,factor in enumerate(DEPTHS):
            outcomes=[observe(v,source[0],d*baseline,v["z"]*factor,seed,group,truth,j) for j,d in enumerate(v["dirs"])]
            rows.append(dict(seed=seed,truth=truth,baseline_m=baseline,contrast=v["contrast"],directions=v["dirs"].tolist(),
                         triplet_sha256=sha256(source.tobytes()).hexdigest(), scores=scores,selected=selected,outcomes=outcomes))
    return rows


def summarize(rows):
    def report(part):
        result={}
        for k in POLICIES:
            cs,ws,ab = 0,0,0
            for row in part:
                route=row["selected"][k]
                if route is None:
                    ab+=1
                else:
                    outcome=row["outcomes"][route]
                    cs+=outcome["correct"];ws+=outcome["wrong"];ab+=outcome["abstain"]
            result[k]=dict(correct=cs,wrong=ws,abstain=ab,queries=len(part) if k!="none" else 0,
                           frames_per_query=FRAMES if k!="none" else 0)
        return dict(truth_cases=len(part),world_fixtures=len({r["seed"] for r in part}),policies=result)
    disagree=[r for r in rows if r["selected"]["candidate"]!=r["selected"]["reveal"]]
    same=[r for r in rows if r["selected"]["candidate"]==r["selected"]["reveal"]]
    spread=[max(x["reveal"] for x in r["scores"])-min(x["reveal"] for x in r["scores"]) for r in rows]
    paired=[r for r in rows if r["selected"]["candidate"]!=r["selected"]["texture_direction"]]
    close=[r for r,s in zip(rows,spread) if s<=.05]
    return dict(all=report(rows),disagreement=report(disagree),agreement=report(same),
                by_baseline={str(b):report([r for r in rows if r["baseline_m"]==b]) for b in B},
                within_5_percentage_points=report(close),candidate_vs_texture_disagreement=report(paired),
                visibility_max_min_fraction=dict(median=float(np.median(spread)),max=float(np.max(spread))),
                exhaustive_queries=len(rows)*4,exhaustive_frames=len(rows)*4*FRAMES)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(CV_THREADS)
    manifest=dict(seeds=list(SEEDS),baselines_m=list(B),frames=FRAMES,directions=4,margin=MARGIN,
                  factors=list(DEPTHS),code=sha(__file__),numpy=np.__version__,opencv=cv2.__version__,
                  worlds="Known calibrated poses; one stripe-textured infinite plane plus one opaque elliptical occluder",
                  diagnostic="Two structural candidates; same three input images; matched single-query ideal renders with sensor noise",
                  update="One local depth-candidate decision; no full mesh or diffusion model")
    frozen=a.out/"manifest.json"
    if frozen.exists() and read_json(frozen)!=manifest:
        raise ValueError("Run identity changed")
    write_json(frozen,manifest)
    rows=[]
    for s in SEEDS:
        file=a.out/f"seed{s}.json"
        if file.exists():
            saved=read_json(file)
            if saved["protocol"]!=sha(frozen) or saved["seed"]!=s or len(saved["rows"])!=6:
                raise ValueError("Inconsistent completed seed")
        else:
            start=perf_counter()
            saved=dict(seed=s,protocol=sha(frozen),rows=scene(s),seconds=perf_counter()-start)
            write_json(file,saved)
        rows.extend(saved["rows"])
        print(s,len(rows),flush=True)
    summary=summarize(rows)
    write_json(a.out/"summary.json",summary)
    print(json.dumps(summary["all"]),flush=True)


if __name__=="__main__":
    main()

