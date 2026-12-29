"""Read only R173 A800 D0/D1 exports and existing R174B fixed23 scores.

Export V J DP Q GT173 SCORE173 STAGE173 SCORE174 DIRECT174 AREA174_SHA.
Default: D0,D1 x 40,110 x raw,post,bare,mask. No rendering or scoring.
Missing scores are explicit. Use --strict for a nonzero status if any are
absent. Save --json stdout to preserve the receipts and pair differences.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from types import ModuleType,SimpleNamespace as NS

if __name__=="__main__":
    sys.dont_write_bytecode=True
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",GIT_OPTIONAL_LOCKS="0",CUDA_VISIBLE_DEVICES="",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np

HERE=Path(__file__).absolute()
DIRECT="af17bf035788d82636de9c6f3debb3e0c223a9e6bb5b018317a87f6d1111af2a"
RAW="08307985d985945f25aa098d5e50e7ccb78bab44bc1004abd66aee722940110c"
STEPS=("raw","post","bare","mask")
EXPECTED={("D0",40):(312199,0),("D0",110):(271867,217744),
          ("D1",40):(311244,0),("D1",110):(174174,0)}
NUM=("faces","area_mm2","d2s_mm","s2d_mm","CD_mm","cap20_mm","F1_pct","F5_pct")
SCORE_FILES=("request.json","commands.json","process.json","evaluate.log","results.json","distances.json","exit.json")


def need(ok,key):
    if not ok:
        raise ValueError(str(key))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def local(j,p):
    need(j in p.parents and p.is_absolute() and p.resolve()==p and not p.is_symlink(),p)
    return p


def module(j,p,h):
    b=local(j,p).read_bytes()
    need(hashlib.sha256(b).hexdigest()==h,p)
    m=ModuleType(p.stem)
    m.__file__=str(p)
    exec(compile(b,str(p),"exec"),vars(m))
    return m


def context():
    j=Path(os.environ["J"])
    need(__debug__ and sys.platform=="linux" and j.resolve(strict=True)==j and
         j.parent==Path(os.environ["V"]) and j.parent.name=="VRLab" and j.name=="r173-2915348","R173 A800")
    need(sha(local(j,HERE))==os.environ["AREA174_SHA"],"driver")
    d=module(j,Path(os.environ.get("DIRECT174",os.environ.get("DIRECT",HERE.with_name("r174_direct.py")))),DIRECT)
    a=module(j,Path(os.environ.get("SCORE174",HERE.with_name("r174_score.py"))),RAW)
    d.setup()
    need(d.j==j and a.BASE==d.BASE,"release")
    st=d.s.load(j,"STAGE173","r173_stage.py",d.STAGE)
    return NS(j=j,d=d,a=a,s=d.s,q=d.q,g=d.g,dp=d.dp,st=st)


def measure(x,f,scale,views=None):
    """Sum every triangle, including overlapping observations. Never merge vertices."""
    need(np.isfinite(scale) and scale>0 and x.ndim==f.ndim==2 and x.shape[1]==f.shape[1]==3
         and np.isfinite(x).all() and len(x) and len(f) and f.dtype.kind in "iu","surface")
    areas=[]
    offset=first=0
    for row in views or [dict(vertices=len(x),faces=len(f),camera=None)]:
        nv,nf=row["vertices"],row["faces"]
        need(type(nv) is type(nf) is int and min(nv,nf)>=0 and (nv==0)==(nf==0),"block counts")
        zero=0
        sums=[]
        for begin in range(first,first+nf,65536):
            block=f[begin:min(begin+65536,first+nf)]
            need(block.min()>=offset and block.max()<offset+nv,"invalid face or crossed camera blocks")
            a,b,t=np.asarray(x[block],dtype=np.float64).transpose(1,0,2)
            v=np.linalg.norm(np.cross(b-a,t-a),axis=1)
            zero+=int(np.count_nonzero(v==0))
            sums.append(float(np.sum(v,dtype=np.float64)))
        areas.append(dict(camera=row["camera"],faces=nf,vertices=nv,zero_faces=zero,
                          area_mm2=.5*scale*scale*math.fsum(sums)))
        offset+=nv
        first+=nf
    total=math.fsum(r["area_mm2"] for r in areas)
    need(offset==len(x) and first==len(f) and math.isfinite(total) and total>0,"area or mesh size")
    return dict(vertices=len(x),faces=len(f),zero_faces=sum(r["zero_faces"] for r in areas),
                area_mm2=total,blocks=areas if views else None)


def surface(c,mesh,scale,views):
    import open3d as o
    f=local(c.j/"out",Path(mesh["path"]))
    need(sha(f)==mesh["sha256"] and not mesh["bad"],"mesh digest")
    obj=o.io.read_triangle_mesh(str(f),enable_post_processing=False)
    row=measure(np.asarray(obj.vertices),np.asarray(obj.triangles),scale,views)
    need(all(row[k]==mesh[k] for k in ("vertices","faces")) and sha(f)==mesh["sha256"],"PLY readback")
    return row


def metrics(s,out,m):
    s.validate(out,m)
    for k in ("d2s","s2d"):
        r=m[k]
        need(0<r["below20"]<=r["total"] and 0<=r["hits1"]<=r["hits5"]<=1 and
             0<=r["keep"]<20 and r["keep"]<=r["cap20"]+1.e-9<=20.00000001 and
             r["cap20"]<=r["mean"]+1.e-9 and re.fullmatch("[0-9a-f]{64}",r["sha256"]),k)
        expected=(r["below20"]*r["keep"]+20*(r["total"]-r["below20"]))/r["total"]
        need(abs(expected-r["cap20"])<1.e-8,"capped distance")
    for k in ("keep","mean","cap20"):
        need(abs(m[k]-.5*(m["d2s"][k]+m["s2d"][k]))<1.e-10,"direction average")
    for t in ("1","5"):
        p,r=(m[k]["hits"+t] for k in ("d2s","s2d"))
        need(abs(m["F"+t]-200*p*r/max(p+r,1.e-12))<1.e-9,"F"+t)
    return dict(d2s_mm=out["mean_d2s"],s2d_mm=out["mean_s2d"],CD_mm=out["overall"],
                cap20_mm=m["cap20"],F1_pct=m["F1"],F5_pct=m["F5"])


def fixed(c,req,code):
    n=req["scan"]
    label=req.get("label",req["mode"])
    root=local(c.j/"out",c.j/f"out/scores/{label}/fixed23/scan{n}")
    cp=local(root,root/"complete.json")
    proof=dict(complete=str(cp),label=label,sha256=None)
    if not cp.exists():
        return dict.fromkeys(NUM[2:]),proof
    h=sha(cp)
    s=c.s
    rec=s.read(cp)
    wd=local(root,Path(rec["attempt"]))
    mesh=req["mesh"]
    need(wd.parent==root and re.fullmatch("attempt-[0-9]+",wd.name) and
         req["protocol"]==rec["protocol"]=="fixed23" and req["seed"]==23 and
         (req["density_mm"],req["patch_mm"],req["truncation_mm"],req["mask_cull"])==(.2,60,20,False)
         and rec["mode"]==label and rec["scan"]==n and rec["mesh"]==mesh["sha256"] and
         rec["field_bad"]==req["field"]["bad"] and rec["field_total"]==req["field"]["vertices"],"score origin")
    need({k:sha(local(wd,wd/k)) for k in SCORE_FILES}==rec["files"],"score file hashes")
    cmd=s.read(wd/"process.json")["command"]
    need(cmd[1]=="-Bu" and sha(local(c.j,Path(cmd[2])))==code and
         cmd[3:]==[label,str(n),"--protocol","fixed23","--worker",str(wd)] and
         s.read(wd/"request.json")==req and s.read(wd/"exit.json")["rc"]==0 and
         s.read(wd/"results.json")==rec["results"],"score command or request")
    ops=s.read(wd/"commands.json")
    out=local(c.j/"tmp",Path(ops["author"][2])).parent
    base=c.dp/"scripts/dtu_eval"
    gt=str(c.j/"data/dtu_mesh_eval")
    need(out.parent==c.j/"tmp" and out.name.startswith(f"score-{n}-") and
         ops["author"]==[str(base/"evaluate_single_scene.py"),"--input_mesh",str(out/"fuse_post.ply"),
         "--scan_id",str(n),"--dataset_dir",str(c.j/"data/small_overlap"),"--DTU",gt,"--data_type","small_overlap"]
         and ops["metric"]==[str(base/"eval.py"),"--data",str(out/"culled_mesh.ply"),"--scan",str(n),
         "--mode","mesh","--dataset_dir",gt,"--vis_out_dir",str(out)] and 0<len(ops["cpus"])<=2,"scorer")
    dt=s.read(wd/"distances.json")
    m=dt["metrics"]
    art=dt["artifacts"]
    need(set(art)=={"culled_mesh.ply","fuse_post.ply",f"vis_{n:03d}_d2s.ply",f"vis_{n:03d}_s2d.ply"}
         and art["fuse_post.ply"]==[Path(mesh["path"]).stat().st_size,mesh["sha256"]] and
         art["culled_mesh.ply"][1]==dt["converted"]["sha256"] and not dt["converted"]["bad"] and
         dt["converted"]["faces"]>0 and dt["downsampled"]>0 and
         all(m[k]==rec[k] for k in ("F1","F5","cap20")) and sha(cp)==h,"distance evidence")
    proof.update(sha256=h,files=rec["files"],attempt=str(wd),metrics=m,converted=dt["converted"],
                 results=rec["results"],downsampled=dt["downsampled"],
                 versions={k:ops[k] for k in ("python","numpy","torch","sklearn","open3d","trimesh","joblib")})
    return metrics(s,rec["results"],m),proof

def mesh_stage(c,mode,n,req,scale,areas):
    """Use R173's mesh report when present, cross-check its independent cluster area."""
    root=local(c.j/"out",c.j/f"out/stage/{mode}/mesh/scan{n}")
    cp=local(root,root/"complete.json")
    if not cp.exists():
        return None
    h=sha(cp)
    x=c.s.read(cp)
    d=local(root,Path(x["attempt"]))
    need(d.parent==root and re.fullmatch("attempt-[0-9]+",d.name) and req==x["request"],"mesh-stage identity")
    c.d.checked_files(d,x["files"],["request.json","result.json"])
    v=x["result"]
    need(c.s.read(d/"request.json")==req and c.s.read(d/"result.json")==v and
         v["unit_mm"]==scale and sha(cp)==h,"mesh-stage data")
    for key in ("raw","post"):
        a,b=areas[key],v[key]
        need(all(a[k]==b[k] for k in ("vertices","faces")) and
             math.isclose(a["area_mm2"],b["area_mm2"],rel_tol=1.e-8,abs_tol=1.e-6),("cluster area",key))
    return dict(path=str(cp),sha256=h,report=v)


def compare(rows):
    q={}
    for before,after in (("raw","post"),("bare","mask")):
        a,b=rows[before],rows[after]
        q[after+"_minus_"+before]=dict(
            retained_area_pct=100*b["area_mm2"]/a["area_mm2"],
            retained_faces_pct=100*b["faces"]/a["faces"],
            delta={k:(b[k]-a[k] if a[k] is not None and b[k] is not None else None) for k in NUM})
    return q


def one(c,mode,n,pin=None):
    d,s,q,g,j=c.d,c.s,c.q,c.g,c.j
    cp=local(j/"out",j/f"out/{mode}/scan{n}/complete.json")
    h=sha(cp)
    need(pin in (None,h),"training SHA")
    req=d.request(mode,n,None)
    meta=req["input"]
    field=meta["field"]
    need(meta["receipt"]==h and meta["original"]==str(cp) and
         (field["vertices"],field["bad"])==EXPECTED[mode,n] and field==q.ply_status(Path(field["path"])),
         "different A800 field")
    stage,paths,_=c.st.verify(j,c.dp,q,g,mode,n,"mesh")
    need(stage["hashes"]["field"]==field["sha256"] and stage["receipt"]==h,"native stage")
    direct,dh=d.verified(req)
    scale,origin,planes=d.planes(req)
    need(math.isfinite(scale) and scale>0 and np.isfinite(origin).all(),"camera scale")
    for key in d.ARMS:
        arm=direct["results"][key]
        need(arm["normalized_to_mm"]==arm["source_mm_per_unit"]==scale and
             arm["origin_mm"]==origin.tolist(),"physical units")
        for row,(v,z,k,e,mask,dk,de) in zip(arm["views"],planes,strict=True):
            valid=np.isfinite(z)&(z>0)
            need(row["camera"]==v and row["K"]==k.tolist() and row["E"]==e.tolist() and
                 row["grid"]==list(z.shape) and row["mask_sha256"]==hashlib.sha256(mask.tobytes()).hexdigest()
                 and row["valid"]==int((valid if key=="bare" else valid&mask).sum()) and
                 row["faces"]+row["unsupported"]+row["jump_rejected"]==row["candidates"],"input grid")
    asks=dict(raw=c.a.request(j,c.dp,g,q,s,cp,True,"fixed23"),
              post=s.inputs(j,c.dp,g,q,n,mode,"fixed23"),
              bare=d.score_request(req,"bare"),mask=d.score_request(req,"mask"))
    programs=dict(raw=RAW,post=d.BASE,bare=DIRECT,mask=DIRECT)
    out,proof,areas={},{},{}
    for k,r in asks.items():
        is_native=k in ("raw","post")
        need(r["mode"]==mode and r["scan"]==n and r["field"]==field and
             r["truth"]==asks["post"]["truth"] and r["source"]==req["input"]["source"] and
             (r["receipt"]==h if is_native else r["receipt"]==dh and r["input_receipt"]==h),"crossed scene")
        mesh=r["mesh"]
        if is_native:
            name="raw" if k=="raw" else "mesh"
            need(mesh["sha256"]==stage["hashes"][name] and Path(mesh["path"])==paths[name],"native mesh")
        a=areas[k]=surface(c,mesh,scale,None if is_native else direct["results"][k]["views"])
        val,sc=fixed(c,r,programs[k])
        proof[k]=dict(mesh=mesh,blocks=a["blocks"],score=sc)
        out[k]=dict(scan=n,mode=mode,arm=k,field_bad=field["bad"],field_total=field["vertices"],
                    mm_per_unit=scale,vertices=a["vertices"],faces=a["faces"],zero_faces=a["zero_faces"],
                    area_mm2=a["area_mm2"],**val,scored=sc["sha256"] is not None,
                    training_sha=h,field_sha=field["sha256"],mesh_sha=mesh["sha256"],score_sha=sc["sha256"])
    cached=mesh_stage(c,mode,n,stage,scale,areas)
    pairs={}
    for p in sorted(d.destination(req).glob("paired-*.json")):
        local(d.destination(req),p)
        token=sha(p)
        entries={k:{t:proof[k]["score"].get(t) for t in ("complete","sha256","metrics","converted","results")}
                 for k in d.ARMS}
        delta={k:entries["mask"]["results"][k]-v for k,v in entries["bare"]["results"].items()} if all(
              q["results"] is not None for q in entries.values()) else None
        need(delta is not None and s.read(p)==dict(direct=dh,scores=entries,scan=n,mode=mode,
             mask_minus_bare_mm=delta) and sha(p)==token,"direct pair evidence")
        pairs[str(p)]=token
    need(sha(cp)==h and d.verified(req)[1]==dh and
         c.st.verify(j,c.dp,q,g,mode,n,"mesh")[0]==stage and
         sha(Path(meta["stage_path"]))==meta["stage_receipt"],"input drift")
    return dict(mode=mode,scan=n,training=dict(path=str(cp),sha256=h),field=field,
                scale_mm_per_unit=scale,origin_mm=origin.tolist(),source=meta,stage=stage,mesh_stage=cached,
                direct=dict(path=str(d.destination(req)/"complete.json"),sha256=dh,pairs=pairs),
                truth=asks["post"]["truth"],products=proof,rows=out,pairs=compare(out))


def finish(c,jobs):
    import open3d
    missing=[]
    versions=[]
    for job in jobs:
        for k,item in job["products"].items():
            proof=item["score"]
            f=Path(proof["complete"])
            if proof["sha256"] is None:
                need(not f.exists(),"new score appeared, run again")
                missing.append(str(f))
                continue
            need(sha(f)==proof["sha256"] and all(sha(local(Path(proof["attempt"]),Path(proof["attempt"])/a))==h
                 for a,h in proof["files"].items()),"score changed")
            versions.append(proof["versions"])
    need(not versions or all(x==versions[0] for x in versions),"mixed grading software")
    need(sha(HERE)==os.environ["AREA174_SHA"] and sha(c.d.FILE)==DIRECT and sha(c.a.FILE)==RAW and
         sha(c.st.FILE)==c.d.STAGE and sha(c.s.SCRIPT)==c.d.BASE,"changed software")
    return dict(schema="r174.area.1",driver=sha(HERE),direct=DIRECT,raw=RAW,stage=c.d.STAGE,score=c.d.BASE,
                numpy=np.__version__,open3d=open3d.__version__,protocol="fixed23",complete=not missing,
                missing=missing,jobs=jobs,units="mm and mm^2. PLY before evaluator conversion. Overlaps count repeatedly.",
                directions="d2s reconstruction to reference, s2d reverse. Arithmetic means below 20 mm.",
                sign="post minus raw, mask minus bare. D0 and D1 are independent trajectories.")


def show(doc,args):
    if args.json:
        print(json.dumps(doc,sort_keys=True,allow_nan=False))
        return
    rows=[q["rows"][k] for q in doc["jobs"] for k in STEPS]
    if args.csv:
        writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return
    print("mode scan arm faces mm2 d2s s2d CD")
    for q in doc["jobs"]:
        for k in STEPS:
            x=q["rows"][k]
            cd=" ".join(f"{x[t]:.6f}" for t in NUM[2:5]) if x["scored"] else "NA NA NA"
            print(q["mode"],q["scan"],k,x["faces"],f'{x["area_mm2"]:.3f}',cd)
        print("retained % post/raw mask/bare",*(f'{r["retained_area_pct"]:.4f}' for r in q["pairs"].values()))
    for p in doc["missing"]:
        print("MISSING174",p)
    print("AREA174",len(rows)-len(doc["missing"]),"/",len(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scans",nargs="*",type=int,default=[40,110])
    p.add_argument("--mode",choices=("D0","D1","both"),default="both")
    p.add_argument("--pin",action="append",default=[],metavar="D0:40:SHA256",help="optional trusted training receipt")
    p.add_argument("--strict",action="store_true")
    output=p.add_mutually_exclusive_group()
    output.add_argument("--json",action="store_true")
    output.add_argument("--csv",action="store_true")
    a=p.parse_args()
    modes=("D0","D1") if a.mode=="both" else (a.mode,)
    ids=[(m,n) for n in a.scans for m in modes]
    need(set(ids)<=set(EXPECTED) and len(ids)==len(set(ids)),"scan 40 or 110 once")
    pins={}
    for text in a.pin:
        m,n,h=text.split(":")
        key=m,int(n)
        need(key in ids and key not in pins and re.fullmatch("[0-9a-f]{64}",h),"training pin")
        pins[key]=h
    c=context()
    doc=finish(c,[one(c,m,n,pins.get((m,n))) for m,n in ids])
    show(doc,a)
    return 2 if a.strict and doc["missing"] else 0


if __name__=="__main__":
    sys.exit(main())
