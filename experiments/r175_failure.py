"""CPU read-only R175 official failure diagnostics. No scoring or mesh edits.

python -Bu r175_failure.py --audit /.../official-audit/NUMBER --manifest-sha256 HEX
Add --controls for 40 and 122, --components for R173 Open3D cluster checks.
Default output is compact. --json and --svg N go exclusively to stdout.
Set V J and optionally OREAD, UNIFIED175 and STAGE173 (otherwise siblings).
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

HERE = Path(__file__).absolute()
UNIFIED = "6623f7485dfeb75219a318e6bc61a836e1945496e88bd8d743d24aa8f20e4f42"
STAGE = "1182797580145124227c622633d7ad21ca23c2bd9e9eb2e4c6197e97e4381563"
FOCUS = (106,110,114)
CONTROL = (40,122)
AXES = ("x","y","z")
CAP = 20.
CLIP = 10.


def need(value, message):
    if not value:
        raise ValueError(str(message))


def safe(root,p):
    need(root in p.parents and p.is_absolute() and p.resolve()==p and not p.is_symlink(),p)
    return p


def load(j,components):
    v = Path(os.environ["V"])
    need(__debug__ and v.name=="VRLab" and v.resolve(strict=True)==v and j.parent==v and
         safe(v,j).is_dir() and safe(j,HERE).is_file(), "canonical V/J")
    if os.name=="nt":
        need(v.drive.upper()=="D:", "D only")
    p = safe(j,Path(os.environ.get("UNIFIED175",HERE.with_name("r175_unified.py"))))
    raw = p.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==UNIFIED,"unified reader")
    u = SimpleNamespace(__file__=str(p),__name__="r175_unified")
    exec(compile(raw,str(p),"exec"),vars(u))
    u.np = np
    o = u.load(j,"OREAD","r175_official_read.py",u.OFFICIAL)
    s = u.load(j,"STAGE173","r173_stage.py",STAGE) if components else None
    return u,o,s


def audit(j,u,o,d,pin):
    base = safe(j,j/"out/R175/official-audit")
    need(safe(base,d).parent==base and d.name.isdecimal() and re.fullmatch("[0-9a-f]{64}",pin),
         "audit directory or SHA")
    def checked(name,h):
        raw = safe(d,d/name).read_bytes()
        need(o.digest(raw)==h,("audit digest",name))
        return raw
    files = json.loads(checked("manifest.json",pin))
    need(set(files)=={f"scan{n}.json" for n in o.ORDER}|{"scenes.csv","report.json","brief.txt"},
         "audit file inventory")
    data = {name:checked(name,h) for name,h in files.items()}
    report = json.loads(data["report.json"])
    src = safe(j,j/"official-mast3r/DP-GS")
    facts = report["source"]
    need(report["program"]==u.OFFICIAL and report["root"]==str(src) and not facts["errors"]
         and facts["commit_reference"]==o.COMMIT and facts["scripts"]==o.PINS,"audit binding")
    for name,h in o.PINS.items():
        need(o.checksum(safe(src,src/name))==h,("author source",name))
    rows = {n:json.loads(data[f"scan{n}.json"]) for n in o.ORDER}
    need(all(r["scan"]==n and r["paper_mm"]==o.PAPER[n] and r["complete"] and
             r["status"]==dict(train="complete",mesh="complete",eval="complete") and not r["issues"]
             for n,r in rows.items()),"require a closed 15-scene audit")
    rebuilt = o.summary(list(rows.values()),facts,report["log_index"],report["batch_rc"])
    need(rebuilt["complete"] and report["summary"]==json.loads(json.dumps(rebuilt)),"audit summary")
    return src,rows,report["log_index"],rebuilt


def bind(j,o,src,row,index):
    n = row["scan"]
    model = safe(src,src/o.model_name(n))
    folder = safe(model,model/"train/ours_10000")
    need(str(model)==row["model"] and row["progress"]["saved_10000"] and
         row["progress"]["bar"]==10000 and row["progress"]["training_end"],"not 10k")
    need(o.field_artifacts(j,src,n,model,row["progress"])==row["training"],"field or camera drift")
    need(o.mesh_artifacts(folder)==row["geometry"],"mesh drift")
    need(o.existing_result(j,folder,n,index)==row["evaluation"],"results, vis or GT drift")
    return model,folder


def ply(path):
    """The pinned DTU, Open3D and DP-GS files store binary little endian XYZ."""
    types = {"double":"<f8","float":"<f4","float32":"<f4","float64":"<f8","uchar":"u1",
             "uint8":"u1","int":"<i4","int32":"<i4","uint":"<u4","uint32":"<u4"}
    with path.open("rb") as f:
        need(f.readline(32).strip()==b"ply" and f.readline(64).strip()==b"format binary_little_endian 1.0",path)
        names,part,sizes,face = [],None,{},None
        while f.tell()<65536:
            line = f.readline(4096)
            need(line,"truncated header")
            tok = line.decode("ascii").split()
            if not tok or tok[0] in ("comment","obj_info"):
                continue
            if tok==["end_header"]:
                break
            if tok[0]=="element":
                part = tok[1]
                need(part in ("vertex","face") and part not in sizes,"PLY layout")
                sizes[part] = int(tok[2])
            elif tok[0]=="property" and part=="vertex":
                names.append((tok[2],types[tok[1]]))
            elif tok[:2]==["property","list"] and part=="face" and face is None:
                face = np.dtype([("count",types[tok[2]]),("indices",types[tok[3]],(3,))])
            else:
                raise ValueError("PLY property")
        else:
            raise ValueError("oversized PLY header")
        n,t = sizes["vertex"],sizes.get("face",0)
        dtype = np.dtype(names)
        need(n>0 and t>=0 and list(sizes)[0]=="vertex" and
             f.tell()+n*dtype.itemsize+(t*face.itemsize if t else 0)==os.fstat(f.fileno()).st_size,"PLY length")
        a = np.fromfile(f,dtype,count=n)
        need(len(a)==n,"vertex count")
        xyz = np.column_stack([a[k] for k in AXES]).astype("f8",copy=False)
        return a,xyz


def domain(ds,n):
    from scipy.io import loadmat
    a = loadmat(safe(ds,ds/f"ObsMask/ObsMask{n}_10.mat"))
    P = loadmat(safe(ds,ds/f"ObsMask/Plane{n}.mat"))["P"].reshape(4)
    bb,res,mask = a["BB"].astype(np.float32),a["Res"],a["ObsMask"]
    need(mask.ndim==3 and bb.shape==(2,3) and np.all(bb[1]>bb[0]) and
         np.isfinite(P).all() and np.all(res>0) and np.isfinite(res).all(),"DTU domain")
    return SimpleNamespace(bb=bb,res=res,mask=mask,P=P)


def membership(x,g):
    """Same inbound and grid rules as the pinned author's eval.py. No kNN."""
    need(x.ndim==2 and x.shape[1]==3 and np.isfinite(x).all(),"nonfinite spatial input")
    inbound = ((x>=g.bb[:1]-60.) & (x<g.bb[1:]+120.)).all(1)
    grid = np.around((x[inbound]-g.bb[:1])/g.res).astype(np.int32)
    valid = ((grid>=0)&(grid<np.asarray(g.mask.shape))).all(1)
    idx = np.flatnonzero(inbound)[valid]
    obs = np.zeros(len(x),bool)
    obs[idx] = g.mask[tuple(grid[valid].T)].astype(bool)
    return inbound,len(idx),obs


def above(x,g):
    # Match the author's exact four-term operation near P=0.
    out = np.empty(len(x),bool)
    for i in range(0,len(x),262144):
        y = x[i:i+262144]
        out[i:i+len(y)] = ((g.P.reshape(1,4)*np.column_stack([y,np.ones(len(y))])).sum(-1)>0)
    return out


def points(x):
    need(np.isfinite(x).all(),"coordinates")
    out = dict(n=len(x))
    if len(x):
        a = np.quantile(x,[0,.05,.5,.95,1],axis=0)
        out.update(min_mm=a[0].tolist(),q05_mm=a[1].tolist(),median_mm=a[2].tolist(),
                   q95_mm=a[3].tolist(),max_mm=a[4].tolist(),span90_mm=(a[3]-a[1]).tolist())
    return out


def spatial(x,g):
    inb,grid,obs = membership(x,g)
    return dict(points(x),expanded=int(inb.sum()),on_grid=grid,in_obs=int(obs.sum()),
                above_plane=int(above(x,g).sum()))


def colours(a,support,mean):
    """Exact support flags. Colour is rounded and clipped, not a distance file."""
    r,g,b = [a[k] for k in ("red","green","blue")]
    blue = (r==0)&(g==0)&(b==255)
    green = (r==0)&(g==255)&(b==0)
    keep = (r==255)&(g==b)
    need(np.array_equal(~support,blue) and (blue|green|keep).all() and keep.any(),"vis support mismatch")
    quant = 255-g[keep].astype(int)
    counts = np.bincount(quant,minlength=256)
    k = np.arange(256)
    lo = np.maximum(0,(k-.5)*CLIP/255)
    hi = np.minimum(CLIP,(k+.5)*CLIP/255)
    hi[-1] = CAP
    low,high = float(counts@lo/len(quant)),float(counts@hi/len(quant))
    need(low-1e-8<=mean<=high+1e-8,"result outside vis colour bounds")
    limits = {str(v):[int(counts[hi<=v].sum()),int(counts[lo<=v].sum())] for v in (1,5,10)}
    s = int(support.sum())
    return dict(total=len(a),outside=int(blue.sum()),eligible=s,ge20=int(green.sum()),lt20=len(quant),
                retained_fraction=len(quant)/s,red_saturated=int(counts[-1]),
                possible_counts_le_mm=limits,mean_colour_bounds_mm=[low,high]),keep


def read_vis(d,n,g,stl,metrics):
    a,x = ply(safe(d,d/f"vis_{n:03d}_d2s.ply"))
    inbound,grid,obs = membership(x,g)
    dx,kx = colours(a,obs,metrics["mean_d2s"])
    dx.update(expanded_box=int(inbound.sum()),grid=grid)
    del a
    b,y = ply(safe(d,d/f"vis_{n:03d}_s2d.ply"))
    need(np.array_equal(stl,y),"vis s2d coordinates differ from original STL")
    up = above(y,g)
    dy,ky = colours(b,up,metrics["mean_s2d"])
    del b
    return dict(d2s=dx,s2d=dy),dict(down=x,in_box=x[inbound],observed=x[obs],d2s_kept=x[kx],
                                      above=y[up],s2d_kept=y[ky])


def delta(x,y):
    if not len(x) or not len(y):
        return None
    a,b = np.median(x,axis=0),np.median(y,axis=0)
    return dict(vector_mm=(a-b).tolist(),norm_mm=float(np.linalg.norm(a-b)))


def bins(x,y,bb,width=10):
    # Coarse spatial co-occupancy without pairing points, transforms or interpolation.
    def cells(a):
        k = np.floor((a-bb[0])/width).astype("i8")
        need(not len(k) or np.abs(k).max()<100000,"coordinate range")
        return np.unique(k[:,0]*10**12+k[:,1]*10**6+k[:,2])
    p,t = cells(x),cells(y)
    n = len(np.intersect1d(p,t,assume_unique=True))
    return dict(width_mm=width,pred=len(p),gt=len(t),shared=n,
                frac_pred=n/len(p) if len(p) else None,frac_gt=n/len(t) if len(t) else None)


def convert(x,mat):
    return x*float(mat[0,0])+mat[:3,3]


def field(path,mat,g,meta):
    a,x = ply(path)
    valid = np.ones(len(a),bool)
    counts = {}
    for k in a.dtype.names:
        b = ~np.isfinite(a[k])
        if b.any():
            counts[k]=int(b.sum())
        valid &= ~b
    need(len(a)==meta["vertices"] and int((~valid).sum())==meta["bad"] and
         counts==meta["columns"],"SH2 field invalid counts")
    ok = np.isfinite(x).all(1)
    return dict(rows=len(a),invalid_rows=int((~valid).sum()),invalid_columns=counts,
                invalid_xyz=int((~ok).sum()),all_attributes_finite=spatial(convert(x[valid],mat),g),
                other_bad_but_xyz_finite=spatial(convert(x[~valid&ok],mat),g))


def projection(cams,file,mat,samples,images):
    from PIL import Image
    out = {}
    with np.load(file,allow_pickle=False) as bank:
        for cam in cams:
            v = int(cam["img_name"])
            R = np.asarray(cam["rotation"],float)
            pos = convert(np.asarray(cam["position"],float),mat)
            h,w = cam["height"],cam["width"]
            fx,fy = cam["fx"],cam["fy"]
            P = bank[f"world_mat_{v}"][:3,:4].astype(float)
            p0 = np.linalg.solve(P[:,:3],-P[:,3])
            need(v in (22,25,28) and str(v) not in out and R.shape==(3,3) and
                 np.allclose(R.T@R,np.eye(3),atol=1e-4) and np.linalg.det(R)>0 and
                 np.isfinite(pos).all() and np.isfinite(p0).all() and min(h,w,fx,fy)>0,"camera")
            # Author process_image + PILtoTorch resize the alpha channel alone.
            # The TSDF integrator uses the centred half-resolution intrinsics.
            W,H = w//2,h//2
            with Image.open(safe(images,images/f"{v:04d}.png")) as im:
                need(im.size==(w,h) and im.mode=="RGBA","source alpha")
                mask = np.asarray(im.getchannel("A").resize((W,H)))>=128
            axis = P[2,:3]/np.linalg.norm(P[2,:3])
            diff = float(np.degrees(np.arccos(np.clip(axis@R[:,2],-1.,1.))))
            data = {}
            for name,xyz in samples.items():
                z = np.empty(len(xyz))
                visible = np.zeros(len(xyz),bool)
                inside = np.zeros(len(xyz),bool)
                hit = np.zeros(mask.shape,bool)
                for i in range(0,len(xyz),262144):
                    p = (xyz[i:i+262144]-pos)@R
                    u = p[:,0]*fx
                    y = p[:,1]*fy
                    z[i:i+len(p)] = p[:,2]
                    sel = np.flatnonzero(p[:,2]>0)
                    col = np.floor((u[sel]/p[sel,2]/w+.5)*W+.5)
                    line = np.floor((y[sel]/p[sel,2]/h+.5)*H+.5)
                    usable = (col>=0)&(col<W)&(line>=0)&(line<H)
                    loc = line[usable].astype(int),col[usable].astype(int)
                    visible[i+sel[usable]] = True
                    inside[i+sel[usable]] = mask[loc]
                    hit[loc] = True
                data[name] = dict(n=len(xyz),in_front=int((z>0).sum()),in_frame=int(visible.sum()),
                                  in_source_alpha=int(inside.sum()),foreground_pixels_touched=int((hit&mask).sum()),
                                  z05_50_95_mm=np.quantile(z[visible],[.05,.5,.95]).tolist() if visible.any() else None)
            out[str(v)] = dict(center_mm=pos.tolist(),calibration_center_mm=p0.tolist(),size=[w,h],
                               fusion_grid=[W,H],source_foreground_pixels=int(mask.sum()),
                               center_error_mm=float(np.linalg.norm(pos-p0)),axis_error_deg=diff,
                               forward=R[:,2].tolist(),projection=data)
    need(set(out)=={"22","25","28"},"camera list")
    return out


def unified(j,o,u,row,mat):
    """Use an existing fixed-23 receipt only. Never invoke the scorer."""
    n = row["scan"]
    base = safe(j,j/f"out/R175/unified/official/scan{n}")
    done = [safe(base,p) for p in base.glob("*/complete.json")]
    if not done:
        return dict(status="no published unified receipt")
    need(len(done)==1,"multiple unified runs, no selection")
    p = done[0]
    rec = u.read_json(p)
    f,m = row["training"]["field"],row["geometry"]["post"]
    source = dict(commit=o.COMMIT,source=o.data_signature(o.PINS),
                  train=row["commands"]["train"],extract=row["commands"]["mesh"],
                  field=f["sha256"],bad=f["bad"],field_rows=f["vertices"])
    req = dict(mode="official",scan=n,views=3,source=source,mesh=m["path"],mesh_sha=m["sha256"],
               release=o.DATA[n][0],truth=o.DATA[n][1],official=u.OFFICIAL,evaluator=u.EVALUATOR,
               seed=u.SEED,workers=u.WORKERS,versions=rec["request"]["versions"],
               program=UNIFIED,scale_mat=mat.tolist())
    need(p.parent.name==o.data_signature(req),"unified request key")
    result = u.verify_folder(p.parent,rec,req)
    wd = safe(p.parent,Path(rec["attempt"]))
    digest = u.sha(p)
    need(digest==u.sha(safe(wd,wd/"complete.json")),"unified receipt changed")
    score,risk = result["score"],result["row"]
    trace = u.read_json(wd/"output/dtueval-trace.json")
    x = score["inputs"]
    gt = (f"ObsMask/ObsMask{n}_10.mat",f"ObsMask/Plane{n}.mat",f"Points/stl/stl{n:03d}_total.ply")
    need(len(x["truth"])==3 and o.data_signature({k:x["truth"][Path(k).name] for k in gt})==req["truth"]
         and (x["metres_to_mm"],x["density_mm"],x["patch_mm"],x["truncation_mm"])==(1000.,.2,60.,20.)
         and trace["mode"]=="official" and trace["worker_count"]==u.WORKERS and
         all(re.fullmatch("[0-9a-f]{64}",trace[k]["sha256"]) for k in u.ARRAYS)
         and abs(risk["keep"]-score["chamfer_mm"])<1.e-10,"unified evidence")
    for tag,total,kept,avg in (("d2s","prediction_points_in_mask","prediction_points_retained","accuracy_mm"),
                                ("s2d","scan_points_above_plane","scan_points_retained","completeness_mm")):
        need(score[total]==risk[tag+"_n"] and score[kept]==score[total]-risk[tag+"_d20"] and
             abs(score[avg]-risk[tag+"_keep"])<1.e-10,"unified counts")
    return dict(status="verified",receipt=str(p),sha256=digest,score=score,risk=risk,
                trace_sha256=rec["files"]["output/dtueval-trace.json"])


def diagram(n,obs,gt):
    """Occupancy, 5 mm per cell, identical origin and scale for both sets."""
    full = np.vstack([obs.min(0),obs.max(0),gt.min(0),gt.max(0)])
    origin = np.floor(full.min(0)/5)*5
    w = int(np.max(full.max(0)-origin)//5)+1
    need(1<=w<2000,"projection bounds")
    step = 290/w
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 425">',
           '<rect width="1000" height="425" fill="#111827"/>',
           '<g font-family="Arial,sans-serif" fill="#e5e7eb">',
           f'<text x="20" y="30" font-size="18">scan{n}   |   DTU world projections   |   5 mm cells</text>']
    x = np.floor((obs-origin)/5).astype(np.int32)
    y = np.floor((gt-origin)/5).astype(np.int32)
    for k,(i,j) in enumerate(((0,1),(0,2),(1,2))):
        a = np.zeros((w,w),np.uint8)
        a[x[:,i],x[:,j]] |= 1
        a[y[:,i],y[:,j]] |= 2
        left = 20+330*k
        label = AXES[i].upper()+" / "+AXES[j].upper()
        svg.append(f'<text x="{left}" y="58" font-size="15">{label}</text>')
        svg.append(f'<g transform="translate({left},355) scale({step:.8f},-{step:.8f})">')
        for index,color in enumerate(("#fb923c","#22d3ee","#f8fafc"),1):
            path = "".join(f"M{u} {v}h1v1h-1z" for u,v in zip(*np.where(a==index)))
            svg.append(f'<path fill="{color}" d="{path}"/>')
        svg.append("</g>")
    svg.extend(['<text x="20" y="395" font-size="15" fill="#fb923c">Prediction in observation mask</text>',
                '<text x="350" y="395" font-size="15" fill="#22d3ee">Ground truth above plane</text>',
                '<text x="680" y="395" font-size="15">Both in projected cell</text>',
                '</g></svg>'])
    return "\n".join(svg)


def one(j,u,o,s,src,row,index,svg):
    n = row["scan"]
    model,folder = bind(j,o,src,row,index)
    mat = u.camera(j,n)
    camera = safe(j,j/f"data/small_overlap/scan{n}/cameras.npz")
    ds = safe(j,j/"data/dtu_mesh_eval")
    g = domain(ds,n)
    train,mesh,ev = row["training"],row["geometry"],row["evaluation"]
    pins = dict(raw=mesh["raw"]["sha256"],post=mesh["post"]["sha256"],mm=ev["converted"]["sha256"],
                initial=train["initial"]["sha256"],field=train["field"]["sha256"],
                cameras_json=train["cameras_sha256"],cameras_npz=o.checksum(camera),
                release=train["input"],truth=ev["gt"],score=ev["result_file"]["sha256"],
                vis={k:v["sha256"] for k,v in ev["visualizations"].items()})
    out = dict(scan=n,sha256=pins,source_mm=ev["metrics"],paper_mm=row["paper_mm"],
               signed_gap_mm=ev["gap_mm"],scale_mat=mat.tolist(),box_mm=g.bb.tolist(),
               res=g.res.tolist(),plane=g.P.tolist(),mask_shape=list(g.mask.shape),
               field=field(Path(train["field"]["path"]),mat,g,train["field"]),
               raw_faces=mesh["raw"]["faces"],post_faces=mesh["post"]["faces"],
               mm_faces=ev["converted"]["faces"],retained_faces=mesh["retained_faces"],
               unified=unified(j,o,u,row,mat))
    if s is not None:
        out["components"] = s.geometry(dict(raw=folder/"fuse.ply",mesh=folder/"fuse_post.ply"),float(mat[0,0]),n)
    xyz = {}
    for name,path in (("initial",model/"input.ply"),("raw",folder/"fuse.ply"),("post",folder/"fuse_post.ply")):
        xyz[name] = convert(ply(path)[1],mat)
    xyz["author_mm"] = ply(folder/"culled_mesh.ply")[1]
    out["positions"] = {k:spatial(v,g) for k,v in xyz.items()}
    # Trimesh may merge coincident vertices or reorder them. Check the world
    # support without assuming that row i still corresponds to row i.
    def keys(a):
        z = a.astype("<f4")
        z[z==0.] = 0.
        return np.unique(np.ascontiguousarray(z).view("V12").ravel())
    pre,post = keys(xyz["post"]),keys(xyz["author_mm"])
    out["conversion"] = dict(float32_world_xyz_set_equal=bool(np.array_equal(pre,post)),
                             unique_native=len(pre),unique_exported=len(post),
                             bbox_max_difference_mm=float(np.max(np.abs(
                                 np.array([xyz["post"].min(0),xyz["post"].max(0)])-
                                 np.array([xyz["author_mm"].min(0),xyz["author_mm"].max(0)])))))
    del pre,post,xyz["author_mm"]
    stl = ply(safe(ds,ds/f"Points/stl/stl{n:03d}_total.ply"))[1]
    out["native_vis"],sets = read_vis(folder,n,g,stl,ev["metrics"])
    del stl
    out["sample_positions"] = {k:points(v) for k,v in sets.items()}
    gt = sets["above"]
    out["delta_to_gt_medians"] = {k:delta(v,gt) for k,v in {**xyz,**sets}.items() if k!="above"}
    out["cooccupancy"] = {k:bins(sets[k],gt,g.bb) for k in ("in_box","observed")}
    out["cameras"] = projection(u.read_json(safe(model,model/"cameras.json")),camera,mat,
                                dict(initial=xyz["initial"],post=xyz["post"],above=gt),
                                safe(camera.parent,camera.parent/"images"))
    if svg==n:
        out["svg"] = diagram(n,sets["observed"],gt)
    for proof in (train["field"],train["initial"],mesh["raw"],mesh["post"],
                  ev["converted"],ev["result_file"],*ev["visualizations"].values()):
        need(o.hashed(safe(model,Path(proof["path"])))=={k:proof[k] for k in ("path","bytes","mtime_ns","sha256")},
             "changed during read")
    need(o.checksum(camera)==pins["cameras_npz"] and o.checksum(model/"cameras.json")==pins["cameras_json"]
         and o.scene_inputs(j,n)[0]==pins["release"]
         and o.gt_signature(j,n)==pins["truth"],"camera or GT changed")
    return out


def compact(out):
    print("R175 official native | 10k | 15 scenes | no new scores")
    for v in out["scenes"]:
        n = v["scan"]
        f = v["field"]
        x = v["source_mm"]
        print(f"scan{n} CD {x['overall']:.6f}  d2s {x['mean_d2s']:.6f}  s2d {x['mean_s2d']:.6f} mm")
        print(" bad rows",f["invalid_rows"],"/",f["rows"],"bad xyz",f["invalid_xyz"],
              "share of signed gap",f"{100*v['gap_share']:.2f}%" if v["gap_share"] is not None else "-")
        print(" faces raw/post",v["raw_faces"],v["post_faces"],"mm match",v["conversion"]["float32_world_xyz_set_equal"])
        for k in ("initial","raw","post"):
            m = v["positions"][k]
            print(f" {k} in mask {m['in_obs']}/{m['n']} median mm",*[round(t,1) for t in m["median_mm"]])
        print(" GT above plane median mm",*[round(t,1) for t in v["sample_positions"]["above"]["median_mm"]])
        for k,h in v["native_vis"].items():
            if k=="d2s":
                print(" down / expanded / grid / mask",h["total"],h["expanded_box"],h["grid"],h["eligible"])
            print(f" {k} <20 mm {h['lt20']}/{h['eligible']} ({100*h['retained_fraction']:.4f}%)",
                  " <=5 mm count bounds",*h["possible_counts_le_mm"]["5"])
        print(" GT 10mm cells shared with s2d candidate set",round(v["cooccupancy"]["in_box"]["frac_gt"],5))
        print(" max camera displacement mm",round(max(a["center_error_mm"] for a in v["cameras"].values()),5))
        for cid,a in v["cameras"].items():
            print(" camera",cid,"alpha pixels, touched init/post/GT",a["source_foreground_pixels"],
                  *[a["projection"][k]["foreground_pixels_touched"] for k in ("initial","post","above")])
        u = v["unified"]
        if u["status"]=="verified":
            print(" fixed23 CD / F1% / F5% / cap20",*[round(u["risk"][k],5) for k in ("keep","F1","F5","cap20")])
        else:
            print(" fixed23",u["status"])


def main():
    global np
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--manifest-sha256",required=True)
    p.add_argument("--controls",action="store_true",help="add both preselected scans 40 and 122")
    p.add_argument("--components",action="store_true",help="also check native component areas with STAGE173")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--json",action="store_true")
    mode.add_argument("--svg",type=int,choices=FOCUS+CONTROL,metavar="N")
    args = p.parse_args()
    names = FOCUS+(CONTROL if args.controls else ())
    need(args.svg is None or args.svg in names,"use --controls for 40 and 122")
    j = Path(os.environ["J"])
    os.environ.update(CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1",OPEN3D_CPU_RENDERING="true")
    import numpy as np
    import scipy
    import PIL
    u,o,s = load(j,args.components)
    src,rows,index,summary = audit(j,u,o,args.audit,args.manifest_sha256)
    total = math.fsum(r["evaluation"]["gap_mm"] for r in rows.values())
    out = dict(program=o.checksum(HERE),oread=u.OFFICIAL,unified=UNIFIED,stage=STAGE if s else None,
               numpy=np.__version__,scipy=scipy.__version__,pillow=PIL.__version__,
               audit=str(args.audit),manifest=args.manifest_sha256,
               all_15=summary["all_15"],signed_gap_sum_mm=total,scenes=[],limits=[
                   "Native colours encode exact exclusions and >=20 mm flags. Red saturates at about 10 mm.",
                   "Position medians are descriptive, with different sampling densities. No rigid fit or scoring.",
                   "A shared 10 mm cell or an in-frame point does not establish visibility or a correct match.",
                   "Source alpha projections use nearest pixel centres without triangle fill, occlusion or depth tests.",
                   "Nonfinite rows at 10k do not establish when or why an export failed. No repair or retraining."])
    for n in names:
        v = one(j,u,o,s,src,rows[n],index,args.svg)
        v["gap_share"] = v["signed_gap_mm"]/total if total else None
        out["scenes"].append(v)
    need(o.checksum(args.audit/"manifest.json")==args.manifest_sha256 and o.checksum(HERE)==out["program"],
         "audit or program changed")
    if args.svg is not None:
        print(next(v["svg"] for v in out["scenes"] if v["scan"]==args.svg))
    elif args.json:
        print(json.dumps(out,allow_nan=False,sort_keys=True))
    else:
        compact(out)


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("R175 REJECT",type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(2)
