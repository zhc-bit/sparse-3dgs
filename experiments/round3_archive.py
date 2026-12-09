"""Read-only Round 3 evidence audit and verifiable small-file snapshot."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import NamedTemporaryFile
import uuid


DEV=(24,37,40,106)
SEEN=(55,63)
HELD=(23,24,26,27)
ARMS=("original","backface","gaussian","anchor_gaussian")
CLIPS=tuple(itertools.product(DEV,(101,137),("positive","negative","stationary")))
MESHEVAL="927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"
SERVER=Path("/UNICOMFS/sysu_xdliang_5/VRLab")
GROUPS=("video_protocol","video","calibration","e1_score","ceiling","C1","E2_sealed","E2_input_rays",
        "official_DTU","heldout","observability","equal_K","corridor")
CODE=("route3_video","route3_methods","route3_attribution","route3_ceiling","local_plane_census",
      "local_plane_candidates","real_anchor_surface","real_anchor_corridor","heldout_mesh_first_hit",
      "heldout_observability","summarize_observability","face_rank_attribution","r3_prepare_surface",
      "r3_surface_inputs","matcha_mesh","round3_archive")


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def ident(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def encoded(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()


def digest(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(4<<20),b""):
        h.update(chunk)
    return h.hexdigest()


def under(p,root):
    return p==root or root in p.parents


class Audit:
    def __init__(self,root):
        self.root=root.resolve()
        self.allowed=SERVER.resolve() if under(self.root,SERVER.resolve()) else self.root
        self.checked={};self.small={};self.rows={g:{} for g in GROUPS};self.errors=[];self.optional=[]
        self.hash_cache={}

    def hash(self,p,expect=None):
        p=Path(p)
        require(under(p.resolve(),self.allowed),"Evidence path escapes the permitted workspace: "+str(p))
        stat=p.stat()
        key=(stat.st_dev,stat.st_ino,stat.st_mtime_ns,stat.st_size)
        if key not in self.hash_cache:
            with p.open("rb") as f:
                self.hash_cache[key]=digest(f)
        h=self.hash_cache[key]
        if expect is not None:
            require(h==expect,"SHA256 mismatch: "+str(p))
        if under(p,self.root):
            rel=p.relative_to(self.root).as_posix()
            self.checked[rel]=dict(sha256=h,bytes=stat.st_size)
            if p.suffix in (".json",".csv",".sh",".log") and p.suffix!=".npz":
                self.small[rel]=p
        return h

    def j(self,p,expect=None):
        self.hash(p,expect)
        return json.loads(p.read_bytes())

    def one(self,group,unit,fn,required=True):
        try:
            self.rows[group][str(unit)]=fn()
        except (OSError,ValueError,KeyError,TypeError,IndexError,StopIteration,ImportError) as exc:
            self.rows[group][str(unit)]=None
            err=dict(group=group,unit=str(unit),error=type(exc).__name__+": "+str(exc))
            (self.errors if required else self.optional).append(err)

    def find(self,base,pattern,test):
        matches=[]
        for p in sorted(base.glob(pattern)):
            data=json.loads(p.read_bytes())
            if test(data):
                matches.append(p)
        require(len(matches)==1,f"Need one matching {base}/{pattern}, found {len(matches)}")
        return matches[0]


def protocol(a,e):
    r=a.j(e/"protocol.json");p=r["protocol"]
    require(ident(p)==r["sha256"] and tuple(p["scans"])==DEV and tuple(p["replication_seeds"])==(101,137),
            "Unexpected registration or cohort")
    for n in DEV:
        s=f"scan{n}"
        a.hash(e/"plans"/s/"questions.npz",p["scenes"][s]["questions"])
    return dict(sha256=r["sha256"],scenes={s:{k:v[k] for k in ("primary","source_both_matched","selected")}
                                          for s,v in p["scenes"].items()},scope=p["formal_scope"])


def video_unit(a,e,clips,n,seed,motion):
    from PIL import Image
    s=f"scan{n}";q=e/"queries"/s/str(seed)/motion
    p=a.j(e/"protocol.json");r=a.j(q/"frozen.json");i=r["identity"];sample=i["sample"]
    require(i["protocol"]==p["sha256"] and i["questions"]==p["protocol"]["scenes"][s]["questions"],
            "Readout did not use registered question bank")
    pose=a.j(q/"pose.json",i["pose_sha"])
    require(pose["identity"]["sample"]==sample,"Pose and generated clip mismatch")
    a.hash(q/"poses.npz",pose["archive"]);a.hash(q/"readout.npz",r["readout_sha"])
    c=clips/s/"official"/f"seed{seed}"/motion
    rec=a.j(c/"complete.json",sample["query_receipt"]);cfg=rec["identity"]
    require(cfg==sample["identity"] and (cfg["entry"],cfg["reference"],cfg["seed"],cfg["motion"])==
            ("official",s,seed,motion),"Wrong scene, seed or motion")
    g=a.j(c/"generated.json",rec["generated"]);metric=a.j(c/"metrics.json",rec["metrics"])
    require(rec["generated"]==sample["generation"] and Path(g["folder"]).name==g["folder"],"Wrong clip folder")
    gen=c/g["folder"];fg=a.j(gen/"generation.json",g["generation_sha256"])
    a.j(gen/"conditioning.json",g["caption_sha256"]);a.hash(gen/"conditioned.npz",g["conditioned_sha256"])
    hh=hashlib.sha256()
    for j in range(16):
        png=gen/f"frames/{j:03d}.png"
        require(under(png.resolve(),a.allowed),"Frame outside permitted root")
        with Image.open(png) as im:
            hh.update(im.convert("RGB").tobytes())
    require(fg["status"]=="complete" and hh.hexdigest()==fg["frames_sha256"]==
            sample["frame_hash"]==metric["frame_digest"],"Generated 16-frame RGB SHA mismatch")
    return dict(frozen=a.hash(q/"frozen.json"),frames=hh.hexdigest(),condition=sample["conditions_sha"],
                valid_exposures=r["valid_pose_exposures"])


def calibrated(a,e,n):
    s=f"scan{n}";d=e/"calibrated"/s
    p=a.j(e/"protocol.json");x=a.j(d/"frozen.json");i=x["identity"]
    require(i["questions"]==p["protocol"]["scenes"][s]["questions"] and i["protocol"]==p["sha256"],
            "Mismatched calibrated readout")
    a.hash(d/"readout.npz",x["readout_sha"])
    return dict(frozen=a.hash(d/"frozen.json"))


def e1score(a,e):
    p=a.j(e/"protocol.json");cohort={}
    for n in DEV:
        scene=f"scan{n}";cohort[scene+"/calibrated"]=a.hash(e/"calibrated"/scene/"frozen.json")
        for motion in ("positive","negative","stationary"):
            samples=[]
            for seed in (101,137):
                k=f"{scene}/{seed}/{motion}";ff=e/"queries"/k/"frozen.json"
                cohort[k]=a.hash(ff);samples.append(a.j(ff)["identity"]["sample"])
            require(samples[0]["conditions_sha"]==samples[1]["conditions_sha"] and
                    samples[0]["frame_hash"]!=samples[1]["frame_hash"],"Invalid independent seed replication: "+scene)
    h=ident(cohort);d=e/"scores"/h[:16]
    x=a.j(d/"attribution.json");r=a.j(d/"summary.json",x["summary_sha256"]);z=a.j(d/"prediction-sources.json")
    require(x["cohort"]==r["cohort"]==h and z["cohort"]==cohort and r["independent_new_seed_grid"] and
            r["protocol"]==x["protocol"]==z["protocol"]==p["sha256"],"Score cohort/registration mismatch")
    return dict(cohort=h,summary_sha=x["summary_sha256"],gate=x["gate"],units=len(cohort))


def extra_e1(a,e,which):
    h=a.j(e/"protocol.json")["sha256"]
    if which=="ceiling":
        d=a.root/"metrics/route3-ceiling"
        f=a.find(d,"*/geometry-ceiling.json",lambda x:x.get("protocol")==h)
        r=a.j(f);counts={}
        for n in DEV:
            s=f"scan{n}";unit=r["units"][s]
            for seed,m in itertools.product((101,137),("positive","negative","stationary")):
                a.hash(e/"queries"/s/str(seed)/m/"frozen.json",unit["sources"][f"{seed}/{m}"])
            a.hash(e/"calibrated"/s/"frozen.json",unit["sources"]["calibrated"])
            counts[s]={k:unit["scales"]["strict"][k] for k in ("n","equal","oracle_max_cells_above5mm")}
        return counts
    d=a.root/"metrics/plane-census";master=d/"frozen-census.json";r=a.j(master)
    require(r["protocol"]==h,"C1 used different registration")
    for n in DEV:
        s=f"scan{n}";p=d/"nominees"/s
        z=a.j(p/"frozen.json",r["scene_receipts"][s]);a.hash(p/"proposals.npz",z["proposals"])
    result=a.j(a.find(d,"census/*/counts.json",lambda x:x.get("prior")==a.hash(master)))
    return dict(generation_planning_supported=result["new_generation_planning_supported"],
                scenes={s:x["tiers"]["strict"] for s,x in result["scenes"].items()})


def strict(a,n):
    d=a.root/f"metrics/local-surface/scan{n}";r=a.j(d/"sealed.json")
    i=a.root/f"inputs/scan{n}/inputs.json";m=a.j(i,r["input_manifest"])
    require(r["scan"]==n and set(r["arms"])==set(ARMS) and r["mesh"]==m["mesh_sha256"]==
            r["arms"]["original"]["mesh_sha256"],"Wrong strict scene, arms, or original mesh")
    for c in (22,25,28):
        x=m["views"][str(c)];p=i.parent/x["file"]
        a.hash(p,x["sha256"])
    a.hash(d/"votes.npz",r["votes"])
    for arm,x in r["arms"].items():
        a.hash(d/arm/"mesh.ply",x["mesh_sha256"]);a.hash(d/arm/"removed_face_ids.npz",x["face_ids_sha256"])
        require(x["kept"]+x["removed"]==r["source_faces"],"Changed face population")
    return dict(stages=r["stages"],arms=r["arms"])


def surface_score(a,n,group):
    d=a.root/f"metrics/local-surface/scan{n}";seal=d/"sealed.json";r=a.j(seal);h=a.hash(seal)
    if group=="E2_input_rays":
        x=a.j(d/"rays.json");require(x["seal"]==h and set(x["arms"])==set(ARMS),"Incorrect input-ray cohort")
        return {arm:z["all"] for arm,z in x["arms"].items()}
    if group=="official_DTU":
        x=a.j(d/"official-dtu.json")
        require(x["seal"]==h and x["evaluator"]==MESHEVAL and set(x["arms"])==set(ARMS),"Wrong official evaluator or mesh seal")
        expected_names={f"ObsMask{n}_10.mat",f"Plane{n}.mat",f"stl{n:03d}_total.ply"}
        truths=None
        for arm,m in r["arms"].items():
            mh=m["mesh_sha256"];sub=a.j(d/"official-dtu"/mh/"metrics.json");i=sub["inputs"]
            require(i["mesh"]==mh and i["evaluator"]==MESHEVAL and i["scan"]==n and
                    all(sub[k]==v for k,v in x["arms"][arm].items()),"Per-mesh official score mismatch")
            require(set(i["truth"])==expected_names and (truths is None or truths==i["truth"]),
                    "Different official evaluation ground truth across arms")
            truths=i["truth"]
        return x["arms"]
    if group=="equal_K":
        p=a.root/f"metrics/face-attribution/scan{n}";x=a.j(p/"overlap.json")
        require(x["inputs"]["strict_seal"]==h and x["inputs"]["original_mesh"]==r["mesh"] and
                x["budget"]==r["arms"]["anchor_gaussian"]["removed"],"Equal-budget seal or budget differs")
        a.hash(p/"rankings.npz",x["rankings_sha256"]);a.hash(p/"selected_faces.csv",x["table_sha256"])
        return dict(budget=x["budget"],overlap=x["overlap"])
    p=a.root/f"metrics/local-corridor/scan{n}";x=a.j(p/"sealed.json")
    require(x["strict_seal"]==h and x["inputs"]==r["input_manifest"],"Corridor source differs")
    a.hash(p/"proposals.npz",x["proposals"])
    for arm,z in x["arms"].items():
        a.hash(p/arm/"mesh.ply",z["mesh"]);a.hash(p/arm/"removed_face_ids.npz",z["face_ids"])
    return dict(stages=x["stages"],removed={k:z["removed"] for k,z in x["arms"].items()})


def heldout(a,n,observed):
    raw=a.root/f"metrics/local-surface/scan{n}/sealed.json";r=a.j(raw)
    meshes={arm:r["arms"][arm]["mesh_sha256"] for arm in ARMS}
    d=a.root/f"metrics/heldout-surface/scan{n}";pooled=a.j(d/"heldout.json")
    require(pooled["scan"]==n and tuple(pooled["views"])==HELD and set(pooled["arms"])==set(ARMS),
            "Wrong independent held-out grid")
    if observed:
        base=a.root/f"metrics/observability/scan{n}"
        file=a.find(base,"summary/*/summary.json",lambda z:z.get("identity",{}).get("meshes")==meshes)
        obst=a.j(file);scores=obst["identity"]["source_scores"]
    gpu={}
    for cid in (25,)+HELD:
        q=d/f"view{cid}";lf=q/"arms.json";listing=a.j(lf)
        require(listing["arms"]==meshes and listing["strict_seal"]==a.hash(raw) and listing["shape"]==[256,256]
                and listing["budget"]==65536 and listing["view"]==cid,"Wrong view, budget or mesh seal")
        for mh in set(meshes.values()):
            z=a.j(q/"depths"/(mh+".json"));a.hash(q/"depths"/(mh+".npz"),listing["layers"][mh])
            require(z["npz_sha256"]==listing["layers"][mh] and z["inputs"]["mesh"]==mh,"Incorrect depth cache")
        metric=a.j(q/"scores.json",pooled["view_score_sha"].get(str(cid)))
        require(metric["arms_sha"]==a.hash(lf) and metric["view"]==cid and
                metric["role"]==("input_control" if cid==25 else "held_out"),"Scores linked wrong ray grid")
        gpu[str(cid)]={arm:z["gpu_check"]["accepted"] for arm,z in metric["arms"].items()}
        if observed and cid in HELD:
            ff=a.find(base/f"view{cid}","*/score.json",lambda z:z["identity"]["render_manifest"]==a.hash(lf)
                      and z["identity"]["code"]==obst["identity"]["score_code"])
            z=a.j(ff,scores[str(cid)]);a.hash(ff.parent/"masks.npz",z["mask_sha"])
            for arm,mh in meshes.items():
                require(z["identity"]["source"][arm]==dict(mesh=mh,depth_npz=listing["layers"][mh]),
                        "Observability linked wrong surface or first hit")
    if observed:
        return dict(valid=obst["valid_pfm"],missing=obst["missing_pfm"],
                    joint=obst["arms"]["anchor_gaussian"]["paired"],E3_status=obst["E3_status"])
    return dict(arms=pooled["arms"],gpu_cross_checks=gpu,primary="full Open3D; GPU checks supplementary")


def audit(root):
    a=Audit(root);e=root/"metrics/route3";clips=root/"metrics/interface"
    a.one("video_protocol","registration",lambda:protocol(a,e))
    for n,seed,m in CLIPS:
        a.one("video",f"scan{n}/{seed}/{m}",lambda:video_unit(a,e,clips,n,seed,m))
    for n in DEV:
        a.one("calibration",n,lambda:calibrated(a,e,n))
    a.one("e1_score","both_seeds",lambda:e1score(a,e))
    for name in ("ceiling","C1"):
        a.one(name,"four_development_scenes",lambda:extra_e1(a,e,name))
    for n in DEV+SEEN:
        a.one("E2_sealed",n,lambda:strict(a,n))
        for name in ("E2_input_rays","equal_K"):
            a.one(name,n,lambda:surface_score(a,n,name))
        if n in DEV:
            a.one("official_DTU",n,lambda:surface_score(a,n,"official_DTU"))
            a.one("heldout",n,lambda:heldout(a,n,False))
            a.one("observability",n,lambda:heldout(a,n,True))
            a.one("corridor",n,lambda:surface_score(a,n,"corridor"))
    return a


def attach(a,code):
    root=a.root
    for base in (root/"logs",root/"scripts"):
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix.lower() in (".sh",".log",".out",".err",".txt",".json",".csv",".py"):
                a.small[path.relative_to(root).as_posix()]=path
    for path in sorted(root.glob("*.sh")):
        a.small[path.name]=path
    # These checks are optional replications of the official evaluation, never primary score sources.
    gpu_base=root/"metrics/dtu-gpu-check"
    for name in ("checks","sample-checks"):
        d=gpu_base/name
        if d.is_dir():
            for p in d.rglob("*.json"):
                if p.is_file():
                    a.small[p.relative_to(root).as_posix()]=p
    if code is not None:
        require(under(code.resolve(),a.allowed),"Source checkout outside allowed root")
        for name in CODE:
            for rel in (f"experiments/{name}.py",f"tests/test_{name}.py"):
                p=code/rel
                if p.is_file():
                    a.small["snapshot/source/"+rel]=p
    return dict(gpu_receipts=sum(k.startswith("metrics/dtu-gpu-check/") for k in a.small),
                logs=sum(k.startswith("logs/") for k in a.small),
                scripts=sum(k.endswith((".sh",".py")) for k in a.small))


def add_bytes(tar,members,name,data):
    key=PurePosixPath(name)
    require(not key.is_absolute() and ".." not in key.parts and name not in members,"Unsafe duplicate member "+name)
    info=tarfile.TarInfo(name);info.size=len(data);info.mode=0o644
    tar.addfile(info,io.BytesIO(data))
    members[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def verify(path):
    found={};manifest=None
    with tarfile.open(path,"r|gz") as tar:
        for member in tar:
            key=PurePosixPath(member.name)
            require(member.isfile() and not key.is_absolute() and ".." not in key.parts and
                    member.name not in found,"Unsafe or duplicate archived member")
            f=tar.extractfile(member)
            if member.name=="snapshot/members.json":
                require(manifest is None,"Duplicate archive manifest")
                manifest=json.load(f)
            else:
                found[member.name]=dict(bytes=member.size,sha256=digest(f))
    require(manifest is not None and manifest["members"]==found,"Archive member hashes differ")
    return len(found)


def snapshot(a,code=None):
    supplements=attach(a,code)
    target=a.root/"archives"
    target.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]
    final="partial" if a.errors else "complete"
    name=f"round3-{final}-{stamp}"
    file=target/(name+".tar.gz");report=target/(name+".json")
    context=dict(development=list(DEV),previously_seen_failures=list(SEEN),held_out=list(HELD),
            input_positive_control=25,registered_videos=24,strict_arms=list(ARMS),
            E1="reference-visible competition; hidden generation requires separate structural evidence",
            C1="pre-generation admission, no generated result",
            E2="frozen mesh removal: geometry change, no generated fill",
            known_failures="two previously seen diagnostic scenes, separate from development",
            optional_gpu="supplementary cross-check, excluded from primary completion")
    summary=dict(schema=1,status=final,utc=stamp,scope=context,
                 expected_and_verified={g:dict(expected=len(r),verified=sum(x is not None for x in r.values()))
                                         for g,r in a.rows.items()},results=a.rows,blockers=a.errors,
                 optional_diagnostics=supplements,verified_source_artifacts=a.checked,
                 excluded_from_payload="Models, PLY, image/video frames, depth arrays, PFM and all NPZ.")
    summary_bytes=encoded(summary)
    with NamedTemporaryFile(dir=target,delete=False) as out:
        part=Path(out.name)
    try:
        with tarfile.open(part,"w:gz",compresslevel=3) as t:
            members={}
            for rel,p in sorted(a.small.items()):
                if not under(p.resolve(),a.allowed):
                    raise ValueError("Package source outside permitted workspace: "+str(p))
                # Snapshot entire text logs even if a training monitor is still appending.
                if p.stat().st_size>16<<20 and rel.startswith("logs/"):
                    with p.open("rb") as f:
                        size=os.fstat(f.fileno()).st_size
                        tinfo=tarfile.TarInfo(rel);tinfo.size=size;tinfo.mode=0o644
                        class HashedReader:
                            def __init__(self): self.h=hashlib.sha256()
                            def read(self,n):
                                x=f.read(n);self.h.update(x);return x
                        reader=HashedReader();t.addfile(tinfo,reader)
                        members[rel]=dict(bytes=size,sha256=reader.h.hexdigest())
                else:
                    data=p.read_bytes()
                    if rel in a.checked:
                        require(hashlib.sha256(data).hexdigest()==a.checked[rel]["sha256"],
                                "Evidence changed during snapshot; rerun: "+rel)
                    add_bytes(t,members,rel,data)
            add_bytes(t,members,"snapshot/summary.json",summary_bytes)
            m=encoded(dict(algorithm="sha256",members=members))
            add_bytes(t,members,"snapshot/members.json",m)
        count=verify(part)
        os.replace(part,file)
    finally:
        part.unlink(missing_ok=True)
    with NamedTemporaryFile(dir=target,delete=False) as temp:
        temp.write(summary_bytes);temp.flush();os.fsync(temp.fileno());summary_part=temp.name
    os.replace(summary_part,report)
    with file.open("rb") as f:
        bundle_sha=digest(f)
    side=file.with_suffix(file.suffix+".sha256")
    side.write_text(bundle_sha+"  "+file.name+"\n",encoding="ascii")
    return dict(status=final,archive=str(file),sha256=bundle_sha,members=count,report=str(report),
                required_blockers=a.errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run",type=Path)
    group.add_argument("--verify",type=Path)
    parser.add_argument("--code-root",type=Path)
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    if args.verify:
        n=verify(args.verify)
        with args.verify.open("rb") as f:
            h=digest(f)
        side=args.verify.with_suffix(args.verify.suffix+".sha256")
        if side.exists():
            require(side.read_text(encoding="ascii").split()[0]==h,"External archive hash mismatch")
        print("VERIFIED",n,h,flush=True);return
    root=args.run.resolve(strict=True)
    if os.name=="posix" and not (root==SERVER/"sparse-round3" or SERVER/"sparse-round3" in root.parents):
        parser.error("Run directory must be inside the authorized sparse-round3 experiment tree")
    a=audit(root)
    info=snapshot(a,args.code_root.resolve(strict=True) if args.code_root else None)
    print(json.dumps(info,ensure_ascii=False),flush=True)
    if args.require_complete and a.errors:
        raise SystemExit(2)


if __name__=="__main__":
    main()
