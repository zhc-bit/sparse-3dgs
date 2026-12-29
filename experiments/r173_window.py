"""Scan24 PileCenter, camera 22, four windows on the right exterior wall.

CPU only. Original median depths and the RGB of 0022.png are the only
measurements. Calibration, scripts and receipts are verification inputs.
Use --plots to save the marked diagnostic plate. Never overwrites outputs.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
import cv2
import numpy as np

HERE = Path(__file__).absolute()
VIDEO = "a0deab003c162aaba07dcd2f18e077c0071d4dee75bf46e82a0290f113d2e7de"
PORT = "2ce98158f48a8428955a05c96d7fc2c9c2e67426a5ef84be3dc4f0d880ad454c"
ADAPTER = "9a62c5c7aff8f2df74b59ef0885b34284fc1ea7a3aa30242f391ba40aafdf753"
PILE = "1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0"
RELEASE = "011dce86edf96111fd86be09e84cda13799cc0573dec3b015165865c808e2dd9"
PINS = {"images/0022.png":"cdef4dfb0c18627e6358d972ecfe06b4d11fcc63753cc7632b8c4961aa19250d",
        "cameras.npz":"a2aca767d84999ea76e3c002de0e21fe189b9d28c43b211862a3e31339b72705",
        "sparse/0/cameras.bin":"38912611710a0f75f3d2f819737aa16cfe2a1a59674b2016c72eaf22cc4c46b5",
        "sparse/0/images.bin":"e5f567925e83d7ad5cfa97b008136d281ec691c9e243e3d2463e84efb65d93cf"}
VIEWS = (22,25,28)
RAW = (1554,1162)
FULL = (1600,1200)
GRID = (672,504)
S = np.divide(GRID,RAW)
JUMP = .006*(512/504)
# Fixed before opening any depth. Raw, zero-based OpenCV pixel centres.
WINDOWS = dict(UR=[[1496,678],[1538,657],[1531,763],[1491,782]],
               UL=[[1418,709],[1461,691],[1456,796],[1414,816]],
               LR=[[1485,862],[1526,841],[1519,939],[1480,959]],
               LL=[[1410,895],[1452,875],[1446,973],[1406,994]])
BOX = (1368,606,1554,1040)


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    with p.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda:stream.read(4<<20),b""):
            h.update(block)
        return h.hexdigest()


def read(p,pin=None):
    raw = p.read_bytes()
    need(pin is None or hashlib.sha256(raw).hexdigest()==pin,("receipt SHA",p))
    return json.loads(raw)


def resize(src,dst):
    x,y = np.divide(dst,src)
    return np.array([[x,0.,(x-1)/2],[0.,y,(y-1)/2],[0.,0.,1.]])


def cameras(video,release):
    # Use the pinned functions without loading the video encoder or CUDA.
    raw = video.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==VIDEO,"r173_video.py")
    ids = {"centered_intrinsics","camera_bank"}
    functions = [a for a in ast.parse(raw).body if isinstance(a,ast.FunctionDef) and a.name in ids]
    need(len(functions)==2,"camera functions")
    ns = dict(np=np,cv2=cv2,struct=struct,Path=Path,need=need,VIEWS=VIEWS,HELD=(),W=1600,H=1200)
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(video),"exec"),ns)
    for k,h in PINS.items():
        need(sha(safe(release,release/k))==h,k)
    k = ns["centered_intrinsics"](release)
    e = ns["camera_bank"](release/"cameras.npz")
    return np.stack([k[n] for n in VIEWS]),np.stack([e[n][1] for n in VIEWS])


def load(j,d,release,video,pin):
    need(safe(j,d)==j/"out/pile24/p1/Pile" and safe(j,release)==j/"data/small_overlap/scan24","scan24 p1 only")
    K,E = cameras(safe(j,video),release)
    meta = safe(d,d/"verified.json")
    digest = sha(meta)
    need(pin is None or digest==pin,"external proof SHA")
    proof = read(meta,digest)
    req,files = proof["request"],proof["files"]
    done = read(safe(d.parent,d.parent/"complete.json"))
    need(done["proof"]==digest and done["field"]==str(d) and done["configuration"]==req["plan"]
         and done["mesh"]==files["surface.ply"]==proof["mesh"]["sha"] and
         done["vertices"]==proof["mesh"]["vertices"],"p1 completion")
    expected = dict(scan=24,program=PORT,upstream=PILE,tag="Pile",seed=601,shape=[3,504,672],
                    widths=[7,5],fraction=.70,fit=[180,48,24])
    need(all(req[k]==v for k,v in expected.items()) and proof["field"]["degree"]==3 and
         proof["field"]["count"]==1016064,"PileCenter identity")
    folder = safe(j,j/"pile/inputs")
    seal = read(safe(folder,folder/"scan24.sealed.json"),req["source"])
    check = read(safe(folder,folder/"scan24.checks.json"),seal["checks"])
    manifest = read(safe(folder,folder/"scan24.json"),seal["manifest"])
    need(seal["scan"]==24 and seal["script"]==check["script"]==ADAPTER and
         seal["release"]==check["release"]==RELEASE and check["camera"]==PINS["cameras.npz"] and
         check["manifest"]==seal["manifest"] and manifest["name"]=="scan24" and manifest["units"]=="m"
         and req["aperture"]==dict(aperture="rectified",rgb=check["images"],manifest=seal["manifest"])
         and [v["camera"] for v in check["views"]]==list(VIEWS) and
         [v["sha256"] for v in manifest["photos"]]==check["images"] and len(manifest["photos"])==3,
         "input chain")
    for i,view in enumerate(check["views"]):
        need(view["crop"]==[46,38,1554,1162] and view["same_pixels"] and view["alpha_used"] is False
             and view["ray_error"]<1.e-12,"aperture")
        np.testing.assert_allclose(K[i],manifest["photos"][i]["K"],rtol=0,atol=1.e-8)
        np.testing.assert_allclose(E[i],manifest["photos"][i]["w2c"],rtol=0,atol=1.e-6)
    need(check["views"][0]["hash"]==PINS["images/0022.png"],"source 22")
    rgb = cv2.imdecode(np.frombuffer((release/"images/0022.png").read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    need(rgb.shape==(1162,1554,3),"RGB shape")
    rgb = np.ascontiguousarray(rgb[:,:,::-1])
    large = cv2.resize(rgb,FULL,interpolation=cv2.INTER_LINEAR)
    need(hashlib.sha256(large.tobytes()).hexdigest()==check["views"][0]["rgb_sha256"],"source pixels")
    depth = safe(d,d/"median.npz")
    need(sha(depth)==files["median.npz"],"depth SHA")
    with np.load(depth,allow_pickle=False) as a:
        z,k,e = a["z"],a["K"].astype(float),a["E"].astype(float)
    need(z.shape==(3,504,672) and np.isfinite(z).all() and z.dtype.kind=="f","median")
    np.testing.assert_allclose(k,resize(FULL,GRID)@K,rtol=0,atol=.0006)
    np.testing.assert_allclose(e,E,rtol=0,atol=1.e-6)
    np.testing.assert_allclose(resize(FULL,GRID)@resize(RAW,FULL),resize(RAW,GRID),rtol=0,atol=1.e-15)
    record = dict(verified=digest,complete=sha(d.parent/"complete.json"),mesh=done["mesh"],median=files["median.npz"],
                  source=seal["manifest"],release=RELEASE,video=VIDEO,input_hashes=PINS,
                  source_order=VIEWS,grid_K=k.tolist(),world_to_camera_m=e.tolist(),
                  K_max_error=float(abs(k-resize(FULL,GRID)@K).max()),E_max_error=float(abs(e-E).max()),
                  raw_to_1600=resize(RAW,FULL).tolist(),full_to_grid=resize(FULL,GRID).tolist(),
                  raw_to_grid=resize(RAW,GRID).tolist())
    return rgb,z,k,e,record,proof["mesh"]


def triangulate(z):
    """Match r7_mesh.grid_mesh at the original precision, retaining pixel IDs."""
    h,w = z.shape
    ix = np.arange(z.size,dtype="i4").reshape(h,w)
    a,b,c,d = [x.ravel() for x in (ix[:-1,:-1],ix[:-1,1:],ix[1:,:-1],ix[1:,1:])]
    flat = z.ravel()
    def dist(u,v):
        return np.where((flat[u]>0)&(flat[v]>0),abs(flat[u]-flat[v]),np.inf)
    ad = dist(a,d)<=dist(b,c)
    tri = np.stack([np.stack([a,c,np.where(ad,d,b)],1),np.stack([np.where(ad,a,b),np.where(ad,d,c),
                    np.where(ad,b,d)],1)],1).reshape(-1,3)
    depths = flat[tri]
    valid = np.isfinite(depths).all(1)&(depths.min(1)>0)
    keep = valid&(np.ptp(depths,1)<=.006*(512/h))
    used = np.zeros(z.size,bool)
    used[tri[keep]] = True
    return dict(faces=int(keep.sum()),vertices=int(used.sum())),tri,valid,keep,used.reshape(h,w)


def summary(x):
    a = np.asarray(x)
    need(np.isfinite(a).all(),"statistics")
    out = dict(n=int(a.size))
    if a.size:
        q = np.quantile(a,[.05,.25,.5,.75,.95])
        out.update(q05=float(q[0]),median=float(q[2]),q95=float(q[4]),iqr=float(q[3]-q[1]),
                   mad=float(np.median(abs(a-q[2]))),abs_median=float(np.median(abs(a))))
    return out


def plane(rays,zmm):
    """Fit 1/Z affine in rays by iteratively reweighted least squares on red wall only."""
    if len(rays)<20 or np.linalg.matrix_rank(rays)<3:
        return None
    weight = np.ones(len(zmm))
    for _ in range(10):
        coef = np.linalg.lstsq(rays*weight[:,None],weight/zmm,rcond=None)[0]
        residual = 1/zmm-rays@coef
        scale = max(1e-12,1.4826*np.median(abs(residual-np.median(residual))))
        weight = np.sqrt(np.minimum(1.,1.5*scale/np.maximum(abs(residual),1.e-15)))
    norm = np.linalg.norm(coef)
    if norm<=0 or np.min(rays@coef)<=0:
        return None
    return coef/norm,float(1/norm)


def orient(xy,quad):
    m = cv2.getPerspectiveTransform(quad.astype("f4"),np.float32([[0,0],[1,0],[1,1],[0,1]]))
    p = xy@m[:2,:2].T+m[:2,2]
    return (p/(xy@m[2,:2]+m[2,2])[...,None]).T


def inside(xy,quad):
    u,v = orient(xy,quad)
    return (u>=0)&(v>=0)&(u<=1)&(v<=1)


def cross(uv,z,k,e,i):
    """Nearest pixel on the same compact grid. Positive delta means behind the other depth."""
    sel = np.rint(uv).astype(int)
    rz = z[0,sel[:,1],sel[:,0]]
    need((rz>0).all(),"positive source subset")
    ray = np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(k[0]).T
    world = (ray*rz[:,None]-e[0,:3,3])@e[0,:3,:3]
    xyz = world@e[i,:3,:3].T+e[i,:3,3]
    pixel = xyz@k[i].T
    proj = pixel[:,:2]/np.maximum(pixel[:,2:],1.e-10)
    pick = np.rint(proj).astype("i8")
    in_frame = (xyz[:,2]>0)&(pick>=0).all(1)&(pick<GRID).all(1)
    other = np.zeros(len(proj))
    p = pick[in_frame]
    other[in_frame] = z[i,p[:,1],p[:,0]]
    valid = in_frame&(other>0)
    delta = (xyz[:,2]-other)*1000
    label = np.zeros(len(delta),np.uint8)
    label[in_frame] = 1
    label[valid] = 2
    label[valid&(delta>5)] = 3
    label[valid&(delta< -5)] = 4
    agree = valid&(abs(delta)<=5)
    report = dict(n=len(uv),in_frame=int(in_frame.sum()),no_depth=int((in_frame&~valid).sum()),
                  valid=int(valid.sum()),unique_target_pixels=int(len(np.unique(pick[valid],axis=0))),
                  agreement_1mm=int((valid&(abs(delta)<=1)).sum()),agreement_5mm=int(agree.sum()),
                  behind_5mm=int((label==3).sum()),behind_20mm=int((valid&(delta>20)).sum()),
                  ahead_5mm=int((label==4).sum()),ahead_20mm=int((valid&(delta< -20)).sum()),
                  projected_minus_observed_mm=summary(delta[valid]))
    return report,label


def measurements(pred,mask):
    return {k:summary(v[mask]) for k,v in pred.items()}


def diagnose(rgb,z,k,e):
    tri_stats = []
    for i in range(3):
        result = triangulate(z[i])
        tri_stats.append(result[0])
        if i==0:
            _,tri,valid,keep,used = result
        del result
    Y,X = np.indices((504,672))
    coords = np.stack([X,Y],axis=-1)
    raw = (coords+.5)/S-.5
    small = cv2.resize(cv2.resize(rgb,FULL,interpolation=cv2.INTER_LINEAR),GRID,interpolation=cv2.INTER_AREA)
    x0,y0,x1,y1 = BOX
    crop = (raw[:,:,0]>=x0)&(raw[:,:,0]<x1)&(raw[:,:,1]>=y0)&(raw[:,:,1]<y1)
    uv = coords[crop]
    xy = raw[crop]
    colour = small[crop].astype(float)
    r,g,b = colour.T
    bright = colour.min(1)>=155
    dark = colour.max(1)<=140
    brick = (r>55)&(r>1.35*g)&(r>1.35*b)&(xy[:,0]>1414-.04*(xy[:,1]-650))
    luma = colour@np.array([.299,.587,.114])
    rays = np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(k[0]).T
    depth = z[0][crop].astype(float)*1000
    ok = depth>0
    retained = used[crop]
    t = np.repeat(crop[:-1,:-1].ravel(),2)
    tc = coords.reshape(-1,2)[tri[t]].mean(1)
    centroids = (tc+.5)/S-.5
    native = dict(views=tri_stats,threshold_mm=JUMP*1000,
                  faces=sum(q["faces"] for q in tri_stats),vertices=sum(q["vertices"] for q in tri_stats))
    plots = dict(rgb=rgb,work=small,residual=np.full(z.shape[1:],np.nan),support=np.zeros(z.shape[1:],"u1"),
                 view25=np.full(z.shape[1:],255,"u1"),view28=np.full(z.shape[1:],255,"u1"))
    plots["support"][:-1,:-1] = keep.reshape(503,671,2).sum(2)
    items = {}
    for name,quad in WINDOWS.items():
        q = np.array(quad,float)
        pq = (q+.5)*S-.5
        u,v = orient(xy,q)
        a,c = abs(u-.5),abs(v-.5)
        win = (a<=.5)&(c<=.5)
        ring = (a<=1.)&(c<=.70)&((a>.61)|(c>.545))&brick
        use = win&ok
        span = (a<=.565)&(c<=.53)
        rim = span&((a>=.43)|(c>=.47))
        frame = win&bright
        pane = win&dark
        groups = dict(window=win,rim=rim,bright=frame,dark=pane,brick=ring)
        p = plane(rays[ring&ok],depth[ring&ok])
        report = dict(raw_quad=quad,grid_quad=pq.tolist(),
                      grid_edge_lengths=np.linalg.norm(np.roll(pq,-1,axis=0)-pq,axis=1).tolist(),
                      groups={},plane=None,cross={})
        channels = dict(z_mm=depth)
        if p is not None:
            normal,offset = p
            denom = rays@normal
            if (denom[span|ring]>1.e-6).all():
                gap = depth*denom-offset
                delta = depth-offset/np.maximum(denom,1.e-6)
                channels.update(normal_mm=gap,axial_mm=delta)
                idx = uv[ok&(span|ring)]
                plots["residual"][idx[:,1],idx[:,0]] = gap[ok&(span|ring)]
                midray = np.linalg.inv(k[0])@np.r_[pq.mean(0),1.]
                n = normal@e[0,:3,:3]
                w = (midray*(offset/(normal@midray))*1.e-3-e[0,:3,3])@e[0,:3,:3]
                source_angle = {}
                for i,cam in enumerate(VIEWS):
                    ray = w+e[i,:3,:3].T@e[i,:3,3]
                    source_angle[str(cam)] = float(np.degrees(np.arccos(np.clip(n@ray/np.linalg.norm(ray),-1.,1.))))
                probe = np.vstack([pq.mean(0),pq.mean(0)+[1,0],pq.mean(0)+[0,1]])
                test = np.column_stack([probe,np.ones(3)])@np.linalg.inv(k[0]).T
                surf = test*(offset/(test@normal))[:,None]
                report["plane"] = dict(normal_camera=normal.tolist(),offset_mm=offset,
                    incidence_deg=source_angle,step_xy_mm=np.linalg.norm(surf[1:]-surf[0],axis=1).tolist(),
                    center_depth_mm=float(surf[0,2]))
        for key,mask in groups.items():
            report["groups"][key] = dict(n=int(mask.sum()),positive=int((mask&ok).sum()),
                no_depth=int((mask&~ok).sum()),used_vertex=int((mask&retained).sum()),
                positive_isolated=int((mask&ok&~retained).sum()),luma=summary(luma[mask]),
                **measurements(channels,mask&ok))
        if report["plane"] is not None:
            report["wall_relative_mm"] = {key:float(np.median(gap[mask&ok])-np.median(gap[ring&ok]))
                                           for key,mask in groups.items() if (mask&ok).any()}
        # A triangle belongs to a window if its projected centroid is inside.
        tmask = inside(centroids,q)
        good = keep[t][tmask]
        report["triangles"] = dict(candidates=len(good),kept=int(good.sum()),fraction=float(good.mean()),
                                   missing_depth=int((~valid[t][tmask]).sum()),
                                   axial_jump=int((valid[t][tmask]&~good).sum()))
        cells = inside((uv+1.)/S-.5,q)
        report["cells_0_1_2_faces"] = np.bincount(plots["support"][crop][cells],minlength=3).tolist()
        # Separate horizontal and vertical grid neighbours. Never fill holes.
        edges = {}
        lookup = np.full(crop.shape,-1,"i4")
        lookup[crop] = np.arange(len(uv))
        for label,step in (("x",[1,0]),("y",[0,1])):
            p1 = uv+step
            k1 = lookup[p1[:,1].clip(max=503),p1[:,0].clip(max=671)]
            left = np.flatnonzero((k1>=0)&(k1!=np.arange(len(uv)))&span&span[k1])
            right = k1[left]
            edge = abs(luma[left]-luma[right])>=50.
            select = edge&ok[left]&ok[right]
            l,h = left[select],right[select]
            edges[label] = dict(pairs=len(left),rgb_edges=int(edge.sum()),with_depth=len(l),
                abs_luma_step=summary(abs(luma[l]-luma[h])),abs_z_step_mm=summary(abs(depth[l]-depth[h])),
                abs_normal_step_mm=summary(abs(gap[l]-gap[h])) if report["plane"] is not None else None)
        report["directional_edges"] = edges
        selected = uv[use]
        labels = []
        for i,vv in enumerate((25,28),1):
            stats,label = cross(selected,z,k,e,i)
            report["cross"][str(vv)] = stats
            labels.append(label)
            plots[f"view{vv}"][selected[:,1],selected[:,0]] = label
        report["other_views_agree_0_1_2"] = np.bincount((np.array(labels)==2).sum(0),minlength=3).tolist()
        items[name] = report
    return dict(native=native,windows=items),plots


def plate(p,synthetic=False):
    x0,y0,x1,y1 = BOX
    h,w = (y1-y0)*2,(x1-x0)*2
    y,x = np.indices((h,w))
    xx = ((x+.5)/2+x0)*S[0]
    yy = ((y+.5)/2+y0)*S[1]
    idx = yy.astype(int),xx.astype(int)
    panel = p["residual"][idx]
    a = np.floor(np.nan_to_num(abs(panel)/3.).clip(0,1)*255.).astype("u1")
    ramp = np.stack([255-np.where(panel<0,a,0),255-a,255-np.where(panel>0,a,0)],-1)
    ramp[~np.isfinite(panel)] = [32,36,42]
    sup = np.array([[231,72,66],[244,195,70],[71,163,142]],"u1")
    other = np.zeros((256,3),"u1")
    other[:5] = [[93,97,115],[223,194,65],[59,187,142],[224,79,64],[70,145,230]]
    other[255] = [32,36,42]
    entries = [
        ("22 / Source RGB",cv2.resize(p["rgb"][y0:y1,x0:x1],(w,h),interpolation=cv2.INTER_NEAREST)),
        ("22 / RGB area resize",p["work"][idx]),
        ("Wall residual (mm)",ramp),
        ("Faces per cell",sup[p["support"][np.rint(yy-1).astype(int).clip(max=502),
                                             np.rint(xx-1).astype(int).clip(max=670)]]),
        ("25 / Reprojection",other[p["view25"][idx]]),
        ("28 / Reprojection",other[p["view28"][idx]])]
    bar = 16
    page = np.full((h+236,len(entries)*(w+bar)+bar,3),[18,23,32],"u1")
    def text(x,y,label,size=.7,color=(237,242,250)):
        cv2.putText(page,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    text(18,40,("SYNTHETIC TEST DEPTH   |   " if synthetic else "")+
         "Scan 24   /   Tower-side wall   /   Median depth and direct mesh support",.95)
    text(18,72,"Camera 22   |   raw RGB 1554 x 1162   >   centred RGB 1600 x 1200   >   work grid 672 x 504   |   No ground truth",.71)
    for i,(name,im) in enumerate(entries):
        x = bar+i*(w+bar)
        text(x,113,name,.78)
        page[130:130+h,x:x+w] = im
        for label,corners in WINDOWS.items():
            q = np.rint((np.array(corners)-[x0,y0]+.5)*2-.5+[x,130]).astype("i4")
            cv2.polylines(page,[q],True,(248,226,101) if i<2 else (168,172,183),1,cv2.LINE_AA)
            if i==0:
                text(int(q[0,0]),int(q[0,1]-15),label,.63,(255,247,140))
    text(18,h+163,"Blue = 3 mm closer, white = local wall, red = 3 mm deeper. Clipped at +/-3 mm. Dark = outside analysis or missing.",.66)
    text(18,h+193,"Cell faces  |  red 0, yellow 1, green 2.    Reprojection  |  green within 5 mm, red behind, blue ahead, grey outside, yellow no depth.",.66)
    text(18,h+222,"Reprojection compares predicted depths only. Bright and dark regions are RGB thresholds. Panels show samples, not a new reconstruction.",.62)
    return page


def brief(r):
    print("scan24 22, window ID, grid span, frame / dark / rim mm relative to brick, faces, holes")
    for name,d in r["windows"].items():
        m = d["groups"]
        wall = d.get("wall_relative_mm",{})
        f = d["triangles"]
        fmt = lambda x:"-" if x is None else f"{x:.3f}"
        print(name,"grid",*[round(t,1) for t in d["grid_edge_lengths"][:2]],
              "mm",*[fmt(wall.get(t)) for t in ("bright","dark","rim")],
              "tri",f["kept"],"/",f["candidates"],"missing Z",m["window"]["no_depth"])
        print("  frame / dark / brick samples",*[m[t]["positive"] for t in ("bright","dark","brick")],
              "cells 0/1/2 faces",d["cells_0_1_2_faces"])
        if d["plane"]:
            print("  wall MAD mm",fmt(m["brick"]["normal_mm"]["mad"]),"step x,y mm",
                  *map(fmt,d["plane"]["step_xy_mm"]),"angle deg",*[round(v,1) for v in d["plane"]["incidence_deg"].values()])
        for label,stats in d["directional_edges"].items():
            if stats["abs_normal_step_mm"] is not None:
                print(" ",label,"RGB edge pairs",stats["with_depth"],"median |dY|, |normal mm|",
                      fmt(stats["abs_luma_step"].get("median")),fmt(stats["abs_normal_step_mm"].get("median")))
        for v,t in d["cross"].items():
            print(" ",v,"in frame",t["in_frame"],"/",t["n"],"agree / behind / ahead / no depth",
                  t["agreement_5mm"],t["behind_5mm"],t["ahead_5mm"],t["no_depth"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--field",type=Path,required=True,help="$J/out/pile24/p1/Pile")
    p.add_argument("--release",type=Path,required=True,help="$J/data/small_overlap/scan24")
    p.add_argument("--out",type=Path,required=True,help="fresh separate directory below $J/out")
    p.add_argument("--video",type=Path,default=Path(os.environ.get("VIDEO173",HERE.with_name("r173_video.py"))))
    p.add_argument("--proof-sha",help="trusted external SHA256 of Pile/verified.json")
    p.add_argument("--plots",action="store_true")
    args = p.parse_args()
    v,j = Path(os.environ["V"]),Path(os.environ["J"])
    need(__debug__ and v.name=="VRLab" and v.resolve(strict=True)==v and j.parent==v and
         safe(v,j).is_dir() and safe(j,HERE).is_file() and (os.name!="nt" or v.drive.upper()=="D:"),"workspace")
    out = safe(safe(j,j/"out"),args.out)
    need(not out.exists() and j/"out/pile24" not in out.parents and out!=j/"out/pile24","fresh separate directory")
    cv2.setNumThreads(1)
    rgb,z,k,e,source,mesh = load(j,args.field,args.release,args.video,args.proof_sha)
    report,images = diagnose(rgb,z,k,e)
    need(all(report["native"][key]==mesh[key] for key in ("vertices","faces")),"mesh count mismatch")
    report.update(source=source,script=sha(HERE),opencv=cv2.__version__,numpy=np.__version__,
                  region_raw_xyxy_exclusive=BOX,method=[
        "OpenCV zero-based centres. Raw image is already cropped. Two pixel-centre resizes.",
        "Fixed raw quadrilaterals. Local brick ring fits robust affine inverse depth on valid samples.",
        "Normal and axial signed distances are positive behind the fitted wall. Wall contrasts subtract brick median.",
        "Bright min RGB >=155, dark max RGB <=140. Red brick R>55 and R>1.35 times G and B. No semantic labels.",
        "Horizontal and vertical adjacent samples use absolute luma step >=50 on the nominal work-grid RGB.",
        "Native triangle counts use projected centroid. Square cells use centre. Surface is a concatenation of 3 grids.",
        "Nearest target pixel. Predicted Z agreement within 5 mm. Behind is a possible occlusion only.",
        "Only the 22 image and the three stored median depths are measured. No GT, scoring, fitting a new field or repair."])
    need(sha(args.field/"median.npz")==source["median"] and sha(args.field/"verified.json")==source["verified"]
         and sha(args.release/"images/0022.png")==PINS["images/0022.png"],"input changed")
    out.mkdir(parents=True,exist_ok=False)
    if args.plots:
        img = plate(images)
        ok,buf = cv2.imencode(".png",img[:,:,::-1])
        need(ok,"plate PNG")
        with (out/"plate.png").open("xb") as stream:
            stream.write(buf.tobytes())
        report["plate_sha256"] = sha(out/"plate.png")
    with (out/"window.json").open("x",encoding="utf8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    brief(report)
    print("window.json",sha(out/"window.json"),"plate",report.get("plate_sha256"),out,flush=True)


if __name__=="__main__":
    main()
