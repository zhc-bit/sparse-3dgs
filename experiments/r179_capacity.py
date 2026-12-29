"""R179 post-fit ten-source capacity sensitivity. No refitting, GT or held data.

sample                             print the fixed ID signature, no workspace needed
plan|run --scan 24 --scale native|area
verify --attempt ABS --sha256 COMPLETE_SHA
Requires V, J, PORT, R177_ROOT, READOUT178, EXPAND178, CAPACITY179_SHA.
Run additionally needs the original Pile GPU environment.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from types import ModuleType, SimpleNamespace as NS

if __name__=="__main__":
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",OPENCV_OPENCL_RUNTIME="disabled")
import numpy as np

HERE = Path(__file__).absolute()
READOUT = "49d21f52ce31123b03b2776fda639cc021a5beebfde5d3ed377a2d1f755f0074"
EXPAND = "20f0efd3735bf0c243fa0248ecc46cdde0df48f4f93f880dd5c0385aba452560"
BASIS = "88028e979ed5b89b6126e73ee7bc2326165314804508bc4589b37f75818d5fc7"
SAMPLE = "a5923f0e3b609ccf09bea50eae684b0d82a57570f0d1ec4c8a90433218b8e033"
DEV = (24,37,40,106)
IDS = [22,25,28,4,38,0,8,44,18,40]
H,W = 504,672
TOTAL,KEEP = 10*H*W,3*H*W
PER = [101607]*4+[101606]*6
RATIOS = dict(native=1.,area=math.sqrt(10./3.))


def need(ok,reason):
    if not ok:
        raise ValueError(str(reason))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def sample():
    """RNG order: source, row-major tile, row-major local pixel. ID order: source,y,x."""
    rng = np.random.PCG64(173180)
    tile = np.arange((H//8)*(W//8))[:,None]
    bins = np.arange(64)
    pos = (tile//(W//8)*8+bins//8)*W+(tile%(W//8)*8+bins%8)
    rows = []
    for i in range(10):
        keys = rng.random_raw(pos.shape)
        order = np.argsort(keys,axis=1,kind="stable")
        counts = 19+(((i-2*tile)%10)<2)
        picked = pos[tile,order][bins<counts]
        need(len(picked)==PER[i],"quota")
        rows.append(np.sort(picked)+i*H*W)
    ids = np.concatenate(rows).astype("<u4")
    validate_ids(ids)
    return ids


def validate_ids(ids):
    need(ids.dtype==np.dtype("<u4") and ids.shape==(KEEP,) and ids[-1]<TOTAL and
         np.all(ids[1:]>ids[:-1]) and digest(ids)==SAMPLE,"unexpected retained IDs")
    source = ids//(H*W)
    t = ((ids//W)%H//8)*(W//8)+(ids%W)//8
    count = np.bincount((10*t+source).astype(np.int64),minlength=10*(H//8)*(W//8)).reshape(-1,10)
    expected = 19+(((np.arange(10)-2*np.arange(len(count))[:,None])%10)<2)
    need(np.array_equal(count,expected) and count.sum(0).tolist()==PER and
         np.all(count.sum(1)==192),"per-source tile counts")


def rule():
    return dict(seed=173180,rng="numpy.PCG64.random_raw uint64",sort="ascending stable",
                draw_order=["source","tile_y","tile_x","local_y","local_x"],
                grid=[H,W],tile=[8,8],minimum=19,extra_slots=["2*t % 10","(2*t+1) % 10"],
                source=IDS,per_source=PER,original=TOTAL,kept=KEEP,
                id="uint32 little-endian, zero-based (source*504+y)*672+x",sha256=SAMPLE)


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def load(j,p,h):
    b = safe(j,p).read_bytes()
    need(hashlib.sha256(b).hexdigest()==h,("program",p))
    m = ModuleType(p.stem)
    m.__file__ = str(p)
    exec(compile(b,str(p),"exec"),vars(m))
    return m


def context(j):
    v = Path(os.environ["V"])
    need(__debug__ and v.name=="VRLab" and v.is_absolute() and v.resolve(strict=True)==v and
         j.parent==v and safe(v,j).is_dir() and Path(os.environ["J"])==j,"workspace")
    r = load(j,Path(os.environ.get("READOUT178",HERE.with_name("r178_readout.py"))),READOUT)
    x = load(j,Path(os.environ.get("EXPAND178",HERE.with_name("r178_expand.py"))),EXPAND)
    root = Path(os.environ.get("R177_ROOT",HERE.parent))
    b = load(j,Path(os.environ.get("RUN177",root/"r177_run.py")),x.BASE)
    own = x.pin(os.environ["CAPACITY179_SHA"])
    need(r.sha(safe(j,HERE))==own and os.environ.setdefault("RUN177_SHA",x.BASE)==x.BASE==r.DRIVER
         and x.PORT==r.PORT and x.DEV==b.DEV==DEV and x.IDS==IDS,"release")
    held = load(j,r.HERE.with_name("r178_held.py"),r.HELD)
    held.cv2.setNumThreads(1)
    held.cv2.ocl.setUseOpenCL(False)
    need(tuple(held.SOURCES)==tuple(IDS) and not set(held.TEST).intersection(IDS),"source cameras")
    worker,port,tag = b.release(j)
    need(tag==dict(driver=x.BASE,modules=b.PINS,port=x.PORT,worker=b.WORKER),"parent release")
    basis = safe(j,j/f"pile/port-{x.PORT[:12]}/engine/experiments/r43_points.py")
    code = {HERE:own,b.HERE:x.BASE,x.HERE:EXPAND,r.HERE:READOUT,held.THIS:r.HELD,basis:BASIS,
            worker.THIS:b.WORKER,port.THIS:x.PORT}
    code.update({b.ROOT/(k+".py"):h for k,h in b.PINS.items()})
    c = NS(j=j,b=b,r=r,x=x,h=held,tag=tag,driver=own,worker=worker,port=port,basis=basis,code=code)
    check_code(c)
    return c


def check_code(c):
    for p,h in c.code.items():
        need(c.r.sha(safe(c.j,p))==h,("program changed",p))


def unique(root,optional=False):
    found = []
    for d in sorted(root.glob("attempt-*")):
        need(safe(root,d).is_dir() and re.fullmatch(r"attempt-\d+",d.name),"attempt name")
        p = safe(d,d/"complete.json")
        if p.exists():
            need(p.is_file() and not (d/"failure.log").exists(),"failed completion")
            found.append(d)
    need(len(found)==1 or (optional and not found),("unique completion",root,len(found)))
    return found[0] if found else None


def parent(c,n,h=None):
    need(type(n) is int and n in DEV,"development only")
    root = safe(c.j,c.j/f"out/R177/scan{n}-n10/primary")
    d = unique(root)
    pin = c.x.pin(h) if h is not None else c.r.sha(d/"complete.json")
    m = c.r.model(c.j,d,pin,c.h)
    need(m.cfg==c.b.policy(n,10,"primary") and m.q["release"]==c.tag and not m.q["parents"] and
         m.q["points"]==TOTAL and m.ids==IDS and m.q["motion"]["fraction"]==.7,"ten-source parent")
    c.x.verify_scope(d,m.q)
    c.r.sources(c.j,c.h,m)
    return m


def request(c,m,arm):
    need(arm in RATIOS,"kernel scale arm")
    return dict(schema="r179.capacity.1",scan=m.n,arm=arm,factor=RATIOS[arm],
                source=m.stamp,sampling=rule(),driver=c.driver,basis=BASIS,
                reader=READOUT,scope=EXPAND,held_loader=c.r.HELD,postfit=True,refit=False,
                readout_grid=[H,W],field_cameras=IDS,mesh_cameras=[IDS[:3],IDS])


def subset(S,packed,ids):
    """Copy variable-width RGB rows exactly, including empty and literal SH3 rows."""
    S.check(packed,10)
    mask,flags,off,dc,beta = packed
    need(ids.ndim==1 and len(ids)>0 and np.all(ids[1:]>ids[:-1]) and ids[0]>=0 and
         ids[-1]<len(mask) and ids.dtype.kind in "iu","ordered parent rows")
    pick = ids.astype(np.int64)
    masks,literal = mask[pick],flags[pick]
    offsets = S.slots(masks,literal,10)
    values = np.empty((int(offsets[-1]),3),dtype="<f4")
    for t in range(0,len(ids),65536):
        p = pick[t:t+65536]
        a = offsets[t:t+len(p)+1].astype(np.int64)
        counts = np.diff(a)
        need(np.array_equal(counts,off[p+1]-off[p]),"SH row width")
        src = np.arange(a[0],a[-1])+np.repeat(off[p].astype(np.int64)-a[:-1],counts)
        values[a[0]:a[-1]] = beta[src]
    result = masks,literal,offsets,dc[pick],values
    S.check(result,10)
    return result


def check_layout(geo,z,K,E):
    """Confirm source-major integer ray IDs against the frozen writeback z (metres)."""
    need(z.shape==(10,H,W) and np.isfinite(z).all() and z.min()>.01,"target positions")
    uv = np.indices((H,W),dtype=np.float64)
    ray = np.stack([uv[1],uv[0],np.ones_like(uv[0])],-1).reshape(-1,3)
    xyz = geo["xyz"].reshape(10,H*W,3)
    errors = []
    for x,k,e,depth in zip(xyz,K,E,z):
        cam = ray@np.linalg.inv(k.astype(np.float64)).T*depth.reshape(-1,1)
        expected = (cam-e[:3,3])@e[:3,:3]
        errors.append(float(np.max(np.abs(expected-x))))
    need(len(errors)==10 and max(errors)<2.e-5,("source order or coordinate mismatch",errors))
    return errors


def measure_scale(before,after):
    values = []
    for p in (before,after):
        x = p.astype(np.float64)
        need(np.isfinite(x).all() and x.min()>0 and x.shape[1:]==(2,),"kernel axes")
        values.append(dict(mean_mm=(1000*x.mean(0)).tolist(),min_mm=(1000*x.min(0)).tolist(),
                           max_mm=(1000*x.max(0)).tolist(),sum_product_mm2=float(np.prod(x,axis=1).sum()*1.e6)))
    return dict(full=values[0],retained=values[1],
                ratio=values[1]["sum_product_mm2"]/values[0]["sum_product_mm2"])


def derive(m,sh,S,ids,arm):
    validate_ids(ids)
    with np.load(m.f/"geometry.npz",allow_pickle=False) as ar:
        need(sorted(ar.files)==sorted(sh.GEOMETRY),"geometry arrays")
        geo = dict(ar)
    key = m.q["proof"]["digest"]
    need(sh.geo_digest(geo)==key and all(x.dtype==np.float32 and x.shape==(TOTAL,*sh.GEOMETRY[k])
         and np.isfinite(x).all() for k,x in geo.items()),"primary geometry")
    need(geo["scale"].min()>0 and geo["reference"].min()>0 and geo["axis"].min()>=0 and
         geo["axis"].max()<=np.float32(.86),"primary bounds")
    with np.load(m.f/"median.npz",allow_pickle=False) as f:
        src = dict(f)
    with np.load(m.d/"targets.npz",allow_pickle=False) as f:
        errors = check_layout(geo,f["z"],src["K"],src["E"])
    out = {k:x[ids] for k,x in geo.items()}
    if arm=="area":
        out["scale"] = (out["scale"].astype(np.float64)*RATIOS[arm]).astype(np.float32)
    else:
        need(arm=="native","scale")
    profile = []
    for i,v in enumerate(IDS):
        prev = geo["scale"][i*H*W:(i+1)*H*W]
        cut = slice(sum(PER[:i]),sum(PER[:i+1]))
        profile.append(dict(camera=v,rows=PER[i],**measure_scale(prev,out["scale"][cut])))
    signed = dict(scale=measure_scale(geo["scale"],out["scale"]),per_camera=profile,
                  xyz_max_abs_error_m=errors,geometry=sh.geo_digest(out),
                  source_sha={k:digest(x[ids]) for k,x in geo.items()},
                  retained_sha={k:digest(x) for k,x in out.items()})
    del geo
    old,eyes = S.load(m.f/"angles.bin",key)
    need(len(old[0])==TOTAL and eyes.shape==(10,3),"appearance table")
    centers = np.stack([-e[:3,3].astype(np.float64)@e[:3,:3] for e in src["E"]])
    np.testing.assert_allclose(eyes,centers,atol=1.e-6,rtol=0)
    chosen = subset(S,old,ids)
    signed.update(appearance_sha=[digest(x) for x in chosen],camera_sha=digest(eyes),
                  rgb_rows=len(chosen[-1]),literal=int(chosen[1].sum()))
    return NS(geo=out,packed=chosen,eyes=eyes,signed=signed,src=src)


def check_field(c,d,req,rep,sh,S):
    folder = safe(d,d/"field")
    state = c.x.read(folder,folder/"field.json")
    need(state==dict(format="R177-SH3-v2",count=KEEP,degree=3,camera_ids=IDS,
          geometry=rep.signed["geometry"],request=req,appearance_bytes=(folder/"angles.bin").stat().st_size,
          files={name:c.r.sha(safe(folder,folder/name)) for name in ("geometry.npz","angles.bin")}),
          "derived field receipt")
    with np.load(folder/"geometry.npz",allow_pickle=False) as z:
        need(sorted(z.files)==sorted(rep.geo) and sh.geo_digest(dict(z))==state["geometry"] and
             all(np.array_equal(z[k],v) for k,v in rep.geo.items()),"changed kernel or geometry")
    payload,eyes = S.load(folder/"angles.bin",state["geometry"])
    need(np.array_equal(eyes,rep.eyes) and all(digest(p)==digest(q) for p,q in zip(payload,rep.packed)),
         "directional coefficients changed")
    return c.r.sha(folder/"field.json")


def coverage(before,after,alpha):
    need(before.shape==after.shape==alpha.shape==(10,H,W) and
         all(x.dtype==np.float32 and np.isfinite(x).all() for x in (before,after,alpha)) and
         np.all((after==0)|((after>.01)&(alpha>=.5))),"depth or alpha")
    def stats(z,w,p):
        a,b = z>.01,w>.01
        joint = a&b
        changes = np.abs(z[joint].astype(np.float64)-w[joint])*1000.
        return dict(rays=a.size,full=int(a.sum()),retained=int(b.sum()),shared=int(joint.sum()),
                    gained=int((~a&b).sum()),lost=int((a&~b).sum()),
                    full_fraction=float(a.mean()),retained_fraction=float(b.mean()),
                    retained_alpha_mean=float(p.mean(dtype=np.float64)),
                    shared_absolute_z_mm_p50_p95=np.percentile(changes,[50,95]).tolist() if changes.size else None)
    return dict(three=stats(before[:3],after[:3],alpha[:3]),all=stats(before,after,alpha),
                cameras=[dict(camera=i,**stats(z,w,p)) for i,z,w,p in zip(IDS,before,after,alpha)])


def projection(c,m,rep,d,mesh):
    z = safe(d,d/"field/median.npz")
    with np.load(z,allow_pickle=False) as ar:
        need(sorted(ar.files)==["E","K","z"] and all(np.array_equal(ar[k],rep.src[k]) for k in ("K","E")),
             "changed cameras")
        depth = ar["z"]
    alpha = np.load(safe(d,d/"field/alpha.npy"),allow_pickle=False)
    summary = coverage(rep.src["z"],depth,alpha)
    need(len(mesh["sources"])==len(mesh["projections"])==10,"camera count")
    for i,(p,s,row) in enumerate(zip(mesh["projections"],mesh["sources"],summary["cameras"])):
        prev = m.mesh["projections"][i]
        need(s["camera"]==p["id"]==IDS[i] and min(s["faces"],s["vertices"])>0 and
             p["sha"]["z"]==digest(depth[i]) and p["sha"]["alpha"]==digest(alpha[i]) and
             p["original"]==prev["sha"] and 0<=p["color_max_abs"]<=1.e-5 and
             abs(float(prev["hit"])-row["full_fraction"])<1.e-6 and
             abs(p["hit"]-row["retained_fraction"])<1.e-6 and
             abs(p["alpha"]-row["retained_alpha_mean"])<1.e-6,"projection or surface identity")
        c.x.pin(p["sha"]["rgb"])
        row.update(full_alpha_mean=prev["alpha"],full_faces=m.mesh["sources"][i]["faces"],faces=s["faces"])
    for name,count,file in (("three",3,"surface.ply"),("all",10,"surface_all.ply")):
        path = safe(d,d/"meshes"/file)
        part = mesh[name]
        need(part["path"]==str(path) and c.r.sha(path)==part["sha"] and
             all(part[k]==sum(s[k] for s in mesh["sources"][:count])>0 for k in ("vertices","faces")),
             "mesh identity")
        summary[name].update(full_alpha_mean=float(np.mean([r["alpha"] for r in m.mesh["projections"][:count]])),
                             faces=part["faces"],full_faces=m.mesh[name]["faces"])
    return summary


def render(c,m,d,C,A,rep,pin,ids):
    """Original SH reader, rays, grid and PLY writer, no new source mask."""
    import open3d as o
    from experiments import r7_mesh
    t = C.torch
    full,old,_ = A.restore(C,m.f,m.stamp["field"])
    geo,reader,_ = A.restore(C,d/"field",pin)
    select = t.as_tensor(ids.astype(np.int64),device=geo["xyz"].device)
    need(all(t.equal(full[k][select],geo[k]) for k in full if k!="scale"),"GPU row alignment")
    rows,depth,alpha = [],[],[]
    for i,(K,E) in enumerate(zip(rep.src["K"],rep.src["E"])):
        eye = A.pose_center(E)
        predicted = old.color(eye)
        previous = A.render(C,full,predicted,K,E,H,W)
        original = {k:digest(C.k.arr(v)) for k,v in previous.items()}
        need(original==m.mesh["projections"][i]["sha"] and
             np.array_equal(rep.src["z"][i],C.k.arr(previous["z"])),("primary replay",IDS[i]))
        color = reader.color(eye)
        gap = float((color-predicted[select]).abs().max())
        need(0<=gap<=1.e-5,("appearance changed",IDS[i],gap))
        current = A.render(C,geo,color,K,E,H,W)
        need(all(t.isfinite(v).all() for v in current.values()),"nonfinite rendering")
        depth.append(C.k.arr(current["z"]))
        alpha.append(C.k.arr(current["alpha"]))
        rows.append(dict(id=IDS[i],hit=float((current["z"]>.01).float().mean()),original=original,
                         color_max_abs=gap,alpha=float(current["alpha"].mean()),
                         sha={k:digest(C.k.arr(v)) for k,v in current.items()}))
        print("SOURCE179",IDS[i],rows[-1]["hit"],rows[-1]["alpha"],gap,flush=True)
    depth = np.stack(depth)
    C.k.io.npz_atomic(d/"field/median.npz",z=depth,K=rep.src["K"],E=rep.src["E"])
    with (d/"field/alpha.npy").open("xb") as f:
        np.save(f,np.stack(alpha),allow_pickle=False)
    blocks = C.k.grid(rep.src,depth)
    need(len(blocks)==10 and all(len(f)>0 for _,f in blocks),"empty source triangulation")
    mesh = dict(field=pin,projections=rows,
                sources=[dict(camera=k,vertices=len(x),faces=len(f)) for k,(x,f) in zip(IDS,blocks)])
    for name,count,fn in (("three",3,"surface.ply"),("all",10,"surface_all.ply")):
        path = d/"meshes"/fn
        mesh[name] = C.k.write_mesh(path,blocks[:count])
        v,f = r7_mesh.merge(blocks[:count])
        obj = o.io.read_triangle_mesh(str(path))
        need(np.array_equal(np.asarray(obj.vertices),v) and np.array_equal(np.asarray(obj.triangles),f)
             and f.min()>=0 and f.max()<len(v),"PLY readback")
        del obj,v,f
    return mesh


def loaders(c):
    r,j,b = c.r,c.j,c.b
    sh = r.load_module(j,c.basis,BASIS,"experiments.r43_points")
    S = r.load_module(j,b.ROOT/"r177_sh.py",b.PINS["r177_sh"],"r177_sh")
    return sh,S


def root(c,n,arm):
    need(n in DEV and arm in RATIOS,"capacity scope")
    return safe(c.j,c.j/f"out/R179/capacity/scan{n}"/arm)


def inspect(c,m,d,h,sh,S,rep=None):
    q = c.r.pinned(d,c.x.pin(h))
    req = q["request"]
    arm = req["arm"]
    need(d==unique(root(c,m.n,arm)) and req==request(c,m,arm) and
         c.x.read(d,d/"request.json")==req and "failure.log" not in q["files"],"attempt identity")
    p = safe(d,d/"retained.u32")
    need(c.r.sha(p)==SAMPLE and p.stat().st_size==4*KEEP,"retained file")
    ids = np.fromfile(p,dtype="<u4")
    validate_ids(ids)
    need(np.array_equal(ids,sample()),"different deterministic sample")
    if rep is None:
        rep = derive(m,sh,S,ids,arm)
    pin = check_field(c,d,req,rep,sh,S)
    need(q["field_sha"]==q["mesh"]["field"]==pin and q["selection"]==rep.signed and
         q["coverage"]==projection(c,m,rep,d,q["mesh"]),"capacity evidence")
    check_code(c)
    need(c.r.sha(d/"complete.json")==h and unique(m.d.parent)==m.d and
         c.r.sha(m.d/"complete.json")==m.stamp["complete"],"changed parent or completion")
    return q


def show(tag,d,h,q):
    stats = q["coverage"]
    print(tag,d,h,q["request"]["arm"],q["field_sha"],flush=True)
    for k in ("three","all"):
        x = stats[k]
        print("COVER179",k,x["full_fraction"],x["retained_fraction"],"gained",x["gained"],
              "lost",x["lost"],"faces",x["faces"],q["mesh"][k]["sha"],flush=True)


def verify(c,d,h):
    safe(c.j/"out/R179/capacity",d)
    req = c.x.read(d,d/"complete.json",h)["request"]
    m = parent(c,req["scan"],req["source"]["complete"])
    q = inspect(c,m,d,h,*loaders(c))
    show("VERIFIED179CAP",d,h,q)
    return q


def run(c,n,arm,source_sha):
    import fcntl
    with safe(c.j,c.j/"logs/r173.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m = parent(c,n,source_sha)
        base = root(c,n,arm)
        old = unique(base,True)
        if old:
            h = c.r.sha(old/"complete.json")
            q = inspect(c,m,old,h,*loaders(c))
            show("REUSED179CAP",old,h,q)
            return
        need(shutil.disk_usage(c.j).free>12*(1<<30),"available capacity")
        d = safe(base,base/f"attempt-{time.time_ns()}")
        d.mkdir(exist_ok=False,parents=True)
        print("ATTEMPT179CAP",d,flush=True)
        req = request(c,m,arm)
        c.port.seal(d/"request.json",req)
        try:
            ids = sample()
            with (d/"retained.u32").open("xb") as f:
                f.write(ids.tobytes())
            C,engine = c.port.runtime(c.j)
            need(engine==m.q["engine"] and C.P==c.r.CORE,"runtime drift")
            C.A.init()
            C.k.precise()
            C.k.reset39()
            for k,h in c.r.PINS.items():
                c.r.load_module(c.j,c.b.ROOT/(k+".py"),h,k)
            A = sys.modules["r177_appearance"]
            sh,S = C.A.D.sh,A.S
            need(Path(sh.__file__).absolute()==c.basis and S is sys.modules["r177_sh"],"SH release")
            with C.torch.no_grad(),c.worker.peaks(C.torch) as peak:
                rep = derive(m,sh,S,ids,arm)
                pin = A.save(C,d/"field",rep.geo,rep.packed,rep.eyes,IDS,req)
                need(pin==check_field(c,d,req,rep,sh,S),"derived model changed")
                mesh = render(c,m,d,C,A,rep,pin,ids)
                result = projection(c,m,rep,d,mesh)
            check_code(c)
            need(c.r.pinned(m.d,m.stamp["complete"])==m.q and unique(base,True) is None,
                 "parent or output changed")
            q = dict(request=req,field_sha=pin,mesh=mesh,selection=rep.signed,coverage=result,
                     files=c.r.files(d),peaks=peak,device=C.torch.cuda.get_device_name())
            c.port.seal(d/"complete.json",q)
            h = c.r.sha(d/"complete.json")
            inspect(c,m,d,h,sh,S,rep)
        except BaseException:
            with (d/"failure.log").open("x") as f:
                traceback.print_exc(file=f)
            raise
        show("DONE179CAP",d,h,q)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="operation",required=True)
    sub.add_parser("sample")
    for mode in ("plan","run"):
        cmd = sub.add_parser(mode)
        cmd.add_argument("--scan",type=int,required=True,choices=DEV)
        cmd.add_argument("--scale",required=True,choices=tuple(RATIOS))
        if mode=="run":
            cmd.add_argument("--source-sha",required=True)
    cmd = sub.add_parser("verify")
    cmd.add_argument("--attempt",type=Path,required=True)
    cmd.add_argument("--sha256",required=True)
    a = p.parse_args()
    if a.operation!="run":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if a.operation=="sample":
        sample()
        print("SAMPLE179",json.dumps(rule(),sort_keys=True))
        return
    c = context(Path(os.environ["J"]))
    if a.operation=="verify":
        verify(c,a.attempt,a.sha256)
    elif a.operation=="plan":
        m = parent(c,a.scan)
        rep = derive(m,*loaders(c),sample(),a.scale)
        print("PLAN179CAP",a.scan,a.scale,m.d,m.stamp["complete"],SAMPLE,rep.signed["geometry"],
              rep.signed["scale"]["ratio"],flush=True)
    else:
        run(c,a.scan,a.scale,a.source_sha)


if __name__=="__main__":
    main()
