"""Post-hoc Truck density controls, locked to the original final transforms.

python -Bu r182_density.py PILE_RESULT MATCHA_RESULT --sha256 PILE_SHA MATCHA_SHA
Requires the pinned r182_sensitivity.py beside this file. No registration,
hyperparameter search, replacement of mesh faces, or edits to the evaluations.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from types import ModuleType

import numpy as np

HERE=Path(__file__).absolute()
PIN="2ddd2f93314421086589d7a1eac996a8974ec8bb1c60e8602fef8b1e9ed756af"
TAU=.005
SEED=182
T0=time.monotonic()


def load():
    p=HERE.with_name("r182_sensitivity.py")
    b=p.read_bytes()
    if hashlib.sha256(b).hexdigest()!=PIN or p.resolve()!=p:
        raise ValueError("pinned r182_sensitivity.py required")
    s=ModuleType("sensitivity")
    s.__file__=str(p)
    exec(compile(b,str(p),"exec"),vars(s))
    return s


S=load()
need,sha,obj=S.need,S.sha,S.obj


def log(*a):
    print("R182_DENSITY",round(time.monotonic()-T0,2),*a,flush=True)


def publish(p,data):
    with p.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def check(r,path,pin,method):
    path=path if path.name=="result.json" else path/"result.json"
    base=r/"eval/R182/Truck"
    d=path.parent
    need(path.resolve()==path and base in path.parents and d.name.startswith("eval-"),"result path")
    result=obj(path,pin.lower())
    seal,truth,align=[obj(d/n) for n in ("seal.json","truth.json","alignment.json")]
    wd=Path(seal["attempt"])
    key=wd.parent.parent.name
    need(wd.resolve()==wd and wd.parent==r/"out"/key/"Truck" and wd.name.startswith("attempt-")
         and S.MESH[key][0]==method and (d.parent==base/method/wd.name or
         (method=="Pile" and d.parent==base/wd.name)),"model or path mismatch")
    done=obj(wd/"complete.json",seal["complete_sha256"])
    rel=S.MESH[key][1]
    mesh=wd/rel
    need(done["config"]["scene"]==result["scene"]=="Truck" and done["world"]["sources"]==10
         and sha(mesh)==seal["mesh_sha256"]==done["world"]["sha"]==done["files"][rel],"mesh seal")
    rec=obj(wd/"inputs.json",done["files"]["inputs.json"])
    manifest=Path(rec["input"])
    need(manifest==r/"tnt/Truck/input.json" and result.get("input_sha256",rec["input_sha256"])
         ==seal["input_sha256"]==rec["input_sha256"],"input digest")
    data=obj(manifest,seal["input_sha256"])
    need(len(rec["cameras"])==len(data["photos"])==10,"camera count")
    for i,(p,q) in enumerate(zip(data["photos"],rec["cameras"])):
        name=f"{1+27*i:06d}.jpg"
        need(p["name"]==q["name"]==name and p["file"]=="images/"+name and
             p["E"]==q["original_w2c"] and p["K"]==q["native_K" if method=="Pile" else "original_K"]
             and sha(manifest.parent/p["file"])==q["sha256"]==p["sha256"],"source mismatch")
    for name in ("Truck.json","Truck.ply"):
        need(sha(base/name)==truth["sha256"][name],"changed reference")
    need(result["tau_m"]==TAU and result["voxel_m"]==TAU/2 and align["aligned"] and
         align["original_to_gt"]==result["initial"] and len(result["registrations"])==3,"protocol")
    tr=np.array(result["registrations"][-1]["transform"],dtype=float)
    need(tr.shape==(4,4) and np.isfinite(tr).all() and np.allclose(tr[3],[0.,0.,0.,1.]),"final pose")
    return dict(method=method,path=str(path),pin=pin.lower(),mesh=str(mesh),seal=seal,
                reference=truth["sha256"],world=done["world"],result=result,transform=tr.tolist())


def crop(o,vol,points,step=None):
    c=o.geometry.PointCloud()
    c.points=o.utility.Vector3dVector(points)
    v=vol.crop_point_cloud(c)
    if step:
        v=v.voxel_down_sample(step)
    return np.asarray(v.points).copy()


def vertices(o,vol,case):
    t=o.io.read_triangle_mesh(case["mesh"])
    w=case["world"]
    need(len(t.vertices)==w["vertices"] and len(t.triangles)==w["faces"],"mesh count")
    t.remove_unreferenced_vertices()
    need(len(t.vertices)==case["result"]["source_vertices"],"used vertex count")
    t.transform(np.array(case["transform"]))
    x=np.asarray(t.vertices)
    need(np.isfinite(x).all(),"non-finite mesh")
    pts=crop(o,vol,x,TAU/2)
    need(len(pts)==case["result"]["evaluated_source"],"source count")
    return t,pts


def surface(o,vol,t,n):
    # Draw each original triangle with probability proportional to its area.
    # Conservative AABB culling rejects only faces wholly outside the crop.
    # Crop individual barycentric samples so partially clipped faces contribute
    # in proportion to their in-bounds area. Overlapping faces retain multiplicity.
    x,f=np.asarray(t.vertices),np.asarray(t.triangles)
    poly=np.asarray(vol.bounding_polygon)
    k="XYZ".index(vol.orthogonal_axis.upper())
    lo,hi=poly.min(0),poly.max(0)
    lo[k],hi[k]=vol.axis_min,vol.axis_max
    weights=np.zeros(len(f),dtype=np.float64)
    for b in range(0,len(f),131072):
        v=x[f[b:b+131072]]
        keep=((v.max(1)>=lo)&(v.min(1)<=hi)).all(1)
        a,c,d=v[keep].transpose(1,0,2)
        weights[b:b+len(v)][keep]=.5*np.linalg.norm(np.cross(c-a,d-a),axis=1)
    count=int((weights>0).sum())
    np.cumsum(weights,out=weights)
    total=float(weights[-1])
    need(np.isfinite(total) and total>0,"zero surface area")
    rng=np.random.default_rng(SEED)
    draws=accepted=filled=0
    out=np.empty((n,3),dtype=float)
    while filled<n:
        batch=min(200000,max(8192,n-filled))
        u=rng.random((batch,3))
        idx=np.searchsorted(weights,u[:,0]*total,side="right")
        a,b,c=x[f[np.minimum(idx,len(f)-1)]].transpose(1,0,2)
        h=np.sqrt(u[:,1:2])
        v=a*(1-h)+h*((1-u[:,2:3])*b+u[:,2:3]*c)
        inside=crop(o,vol,v)
        m=min(n-filled,len(inside))
        out[filled:filled+m]=inside[:m]
        filled+=m
        accepted+=len(inside)
        draws+=batch
        need(draws<=max(50_000_000,100*n),"low crop acceptance")
    return out,dict(eligible_faces=count,draws=draws,accepted=accepted,
                    estimated_triangle_area_in_crop_m2=total*accepted/draws,
                    estimated_samples_per_m2=n/(total*accepted/draws))


def hits(tree,x,workers):
    total=0
    for i in range(0,len(x),262144):
        dist=tree.query(x[i:i+262144],k=1,distance_upper_bound=TAU,workers=workers)[0]
        total+=int(np.count_nonzero(dist<TAU))
    return total


def score(src,gt,tree,workers):
    from scipy.spatial import cKDTree
    a=hits(tree,src,workers)
    b=hits(cKDTree(src),gt,workers)
    p,r=a/len(src),b/len(gt)
    return dict(source=len(src),target=len(gt),source_hits=a,target_hits=b,precision=p,recall=r,
                f1=2*p*r/(p+r) if p+r else 0.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pile",type=Path)
    p.add_argument("matcha",type=Path)
    p.add_argument("--sha256",nargs=2,required=True)
    p.add_argument("--count",type=int,default=1_000_000,help="cap common sample count, 0 uses smaller cloud")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    r=Path(os.environ["R"])
    need(r.resolve(strict=True)==r and (any(x in r.parents for x in S.ROOTS)
         or (os.name=="nt" and r.drive.upper()=="D:")),"workspace")
    need(1<=a.workers<=32 and a.count>=0,"budget")
    cases=[check(r,path,h,m) for path,h,m in zip((a.pile,a.matcha),a.sha256,("Pile","MAtCha"))]
    left,right=cases
    need(left["seal"]["input_sha256"]==right["seal"]["input_sha256"] and
         left["reference"]==right["reference"],"unpaired source or truth")
    out=r/"out/R182-density"/f"Truck-{time.time_ns()}"
    need(out.resolve()==out,"unsafe output")
    out.mkdir(parents=True)
    log("OUTPUT",out)
    import open3d as o
    from scipy.spatial import cKDTree
    import scipy
    need(all(case["result"]["open3d"]==o.__version__ for case in cases),"Open3D version")
    smaller=min(case["result"]["evaluated_source"] for case in cases)
    n=min(a.count or smaller,smaller)
    need(n>0,"empty source")
    spec=dict(diagnostic_only=True,seed=SEED,common_points=n,tau_mm=5.,target_voxel_mm=2.5,
              original_transform_reused=True,open3d=o.__version__,scipy=scipy.__version__,
              numpy=np.__version__,workers=a.workers,script_sha256=sha(HERE),cases=cases,
              controls=["original vertex crop + 2.5mm voxels","uniform subsample without replacement",
                        "triangle-area uniform, exact crop, equal count, no second voxel pass; overlapping faces count"])
    publish(out/"inputs.json",spec)
    base=r/"eval/R182/Truck"
    vol=o.visualization.read_selection_polygon_volume(str(base/"Truck.json"))
    laser=o.io.read_point_cloud(str(base/"Truck.ply"))
    need(all(len(laser.points)==c["result"]["laser_points"] for c in cases),"laser points")
    gt=crop(o,vol,np.asarray(laser.points),TAU/2)
    del laser
    need(all(len(gt)==c["result"]["evaluated_target"] for c in cases),"reference count")
    tree=cKDTree(gt)
    log("TARGET",len(gt),"SAMPLE",n)
    for case in cases:
        t,pts=vertices(o,vol,case)
        row=score(pts,gt,tree,a.workers)
        need(all(row[k]==case["result"][k] for k in ("precision","recall","f1")),
             ("original P/R/F1 mismatch",case["method"],row))
        log(case["method"],"REPRODUCED",row)
        publish(out/(case["method"]+"-original.json"),row)
        del t,pts
    results={}
    for case in cases:
        name=case["method"]
        t,pts=vertices(o,vol,case)
        orig=obj(out/(name+"-original.json"))
        if len(pts)==n:
            sub=orig
        else:
            pick=np.random.default_rng(SEED).choice(len(pts),size=n,replace=False)
            sub=score(pts[pick],gt,tree,a.workers)
        log(name,"EQUAL_VERTICES",sub)
        publish(out/(name+"-vertices.json"),sub)
        del pts
        surf,meta=surface(o,vol,t,n)
        del t
        area=dict(score(surf,gt,tree,a.workers),sampling=meta)
        del surf
        log(name,"EQUAL_AREA_SAMPLES",area)
        publish(out/(name+"-surface.json"),area)
        results[name]=dict(original=orig,vertices=sub,surface=area)
        need(sha(Path(case["path"]))==case["pin"] and
             sha(Path(case["mesh"]))==case["seal"]["mesh_sha256"],"changed evidence")
    gaps={}
    for mode in ("original","vertices","surface"):
        gaps[mode]={k:100*(results["Pile"][mode][k]-results["MAtCha"][mode][k])
                    for k in ("precision","recall","f1")}
    change={key:gaps[key]["f1"]-gaps["original"]["f1"] for key in ("vertices","surface")}
    record=dict(diagnostic_only=True,scene="Truck",seed=SEED,common_points=n,results=results,
                pile_minus_matcha_pp=gaps,change_in_f1_gap_pp=change,
                seconds=time.monotonic()-T0,receipts={f.name:sha(f) for f in out.glob("*.json")})
    publish(out/"summary.json",record)
    log("SUMMARY",gaps,change,out/"summary.json",sha(out/"summary.json"))


if __name__=="__main__":
    main()
