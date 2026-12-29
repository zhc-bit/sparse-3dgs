"""CPU-only R178 structure measurements for frozen, unmerged source grids.

python -Bu r178_mesh.py --attempt /absolute/R177-or-R178-or-R179/attempt-... [--which both]
python -Bu r178_mesh.py --cold /absolute/R176/.../scan24-r1 [--sha256 RECEIPT_SHA]
Export V and J. OREAD may point to the pinned r175_official_read.py.
No mesh mutation, welding, rasterisation, Chamfer scoring or training.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

import numpy as np

HERE = Path(__file__).absolute()
OREAD = "3051d893000e68a5889b2ec9a976979e076e883cc06e12bebc5467dfff4d30cb"
DRIVER = "470ebc45c9850cdf36f8bda30a48be920dd0a904115504a829aca1a3400cf537"
APPEARANCE = "1517237ff5bde1202273920500d8ae30a2af550a017f5eff8b721ce44c3142fc"
WORKER = "fed9013973f64d7ce5847b0e0c88fbf047a200140058c0c1611e41a856e0207a"
INPUT = "538f89ca7324c2b48e9246a5bd91efd4cf9f9c93b6bf80f0a2b7c2cd61266e0b"
ORDER = [22, 25, 28, 4, 38, 0, 8, 44, 18, 40]
PIN = re.compile(r"[0-9a-f]{64}")
H,W = 504,672
CHUNK = 65536
SEED = 173180
DENSITY = 25
CELL = 1.
TINY = 1.e-4
POP = np.unpackbits(np.arange(256,dtype="u1")[:,None], axis=1).sum(1,dtype="u1")
RULE = dict(protocol="R178-native-grid-v1", coordinates="DTU world mm", cell_mm=CELL,
            samples_per_mm2=DENSITY, seed=SEED, tiny_fraction=TINY, absolute_tiny_mm2=1.,
            area_weighting="systematic stratification by source, uniform inside each selected triangle",
            connectivity="shared indexed edge, unmerged sources, no welding",
            region="DTU ObsMask nearest node np.rint, origin BB[0], one mm",
            roi_topology="original triangles whose centroid is in ObsMask, no clipping or reindexing",
            occupancy="distinct sampled ObsMask cells / count of valid ObsMask cells",
            overlap="occupied cells hit by at least two distinct source cameras / all occupied cells")


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(root, p):
    need(p.is_absolute() and root in p.parents and not p.is_symlink() and p.resolve()==p, p)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        a = os.fstat(f.fileno())
        for b in iter(lambda:f.read(4<<20),b""):
            h.update(b)
    b = p.stat()
    need((a.st_size,a.st_mtime_ns,a.st_ino)==(b.st_size,b.st_mtime_ns,b.st_ino),"changed file")
    return h.hexdigest()


def sig(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def read(p, pin=None):
    b = p.read_bytes()
    if pin is not None:
        need(hashlib.sha256(b).hexdigest()==pin,p)
    return json.loads(b)


def write(p, x):
    with p.open("x",encoding="utf8") as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def roots():
    v,j = Path(os.environ["V"]),Path(os.environ["J"])
    need(__debug__ and v.name=="VRLab" and v.is_absolute() and v.resolve(strict=True)==v and
         j.parent==v and safe(v,j).is_dir() and safe(j,HERE).is_file(),"workspace")
    if os.name=="nt":
        need(v.drive.upper()=="D:",v)
    path = safe(j,Path(os.environ.get("OREAD",HERE.with_name("r175_official_read.py"))))
    data = path.read_bytes()
    need(hashlib.sha256(data).hexdigest()==OREAD,"OREAD")
    spec = importlib.util.spec_from_file_location(path.stem,path)
    o = importlib.util.module_from_spec(spec)
    exec(compile(data,str(path),"exec"),o.__dict__)
    return j,o


# Source geometry replay only, to establish source membership of the stored
# triangles. Exact producer functions from r7_mesh.py, sha256
# e0c8c8e82ddbf5fdefd3712c0be88dbcbac26c2398a90ead2004028c0420bb67.
# All measurements below use the submitted PLY bytes, never the replay.
def points(v,z):
    j,i=np.indices(z.shape)
    K,E=v['K'].astype(float),v['w2c'].astype(float)
    uv=np.stack((i.ravel(),j.ravel(),np.ones(i.size)),axis=1)
    return (uv@np.linalg.inv(K).T*z.reshape(-1,1)-E[:3,3])@E[:3,:3]


def grid_mesh(v,z):
    h,w=z.shape
    ix=np.arange(z.size,dtype=np.int32).reshape(h,w)
    a,b,c,d=(x.ravel() for x in (ix[:-1,:-1],ix[:-1,1:],ix[1:,:-1],ix[1:,1:]))
    Z=z.ravel()
    def dist(u,v):
        return np.where((Z[u]>0)&(Z[v]>0),abs(Z[u]-Z[v]),np.inf)
    diag=dist(a,d)<=dist(b,c)
    tris=np.concatenate([np.stack(t,1) for t in ((a[diag],c[diag],d[diag]),(a[diag],d[diag],b[diag]),
                           (a[~diag],c[~diag],b[~diag]),(b[~diag],c[~diag],d[~diag]))],axis=0)
    dep=Z[tris]
    # No triangles across a large axial jump. Scale linearly with pixel footprint.
    keep=np.isfinite(dep).all(1)&(dep.min(1)>0)&(np.ptp(dep,1)<=.006*(512/h))
    tris=tris[keep]
    used=np.zeros(z.size,bool);used[tris]=True
    renum=np.cumsum(used,dtype=np.int32)-1
    return points(v,z)[used],renum[tris]


class Surface:
    """Read one source span at a time in Open3D's binary little-endian format."""
    dtype = np.dtype([("size","u1"),("idx","<i4",3)])

    def __init__(self,p,record):
        self.p = p
        self.nv,self.nf = record["vertices"],record["faces"]
        self.vi = self.fi = 0
        need(0 < self.nv <= 10*H*W and 0 < self.nf <= 20*H*W, "grid sizes")
        with p.open("rb") as f:
            rows = []
            for _ in range(64):
                line = f.readline(1024).decode("ascii").strip()
                need(line,"empty header")
                if line=="end_header":
                    break
                if not line.startswith("comment "):
                    rows.append(line)
            else:
                raise ValueError("PLY header")
            self.start = f.tell()
        # Open3D versions declare the same four-byte index either int or uint.
        # No valid grid exceeds 3.4 M vertices. High-bit values are invalid.
        need(len(rows)==8 and rows[:3]==["ply","format binary_little_endian 1.0",f"element vertex {self.nv}"] and
             rows[3:6]==[f"property double {k}" for k in "xyz"] and rows[6]==f"element face {self.nf}" and
             rows[7] in ("property list uchar int vertex_indices","property list uchar uint vertex_indices"),
             "PLY schema")
        self.faces = self.start + 24*self.nv
        need(p.stat().st_size==self.faces+self.dtype.itemsize*self.nf, "PLY length")

    def take(self,nv,nf):
        need(0<nv<=H*W and 0<nf<=2*H*W and self.vi+nv<=self.nv and self.fi+nf<=self.nf,"span")
        with self.p.open("rb") as f:
            f.seek(self.start+24*self.vi)
            x = np.fromfile(f,dtype="<f8",count=3*nv).reshape(nv,3)
            f.seek(self.faces+self.dtype.itemsize*self.fi)
            records = np.fromfile(f,dtype=self.dtype,count=nf)
        need(len(records)==nf and np.all(records["size"]==3) and np.isfinite(x).all(),"triangle block")
        t = np.ascontiguousarray(records["idx"])
        need(t.min()>=self.vi and t.max()<self.vi+nv,"cross-source edge")
        t -= self.vi
        self.vi += nv
        self.fi += nf
        return x,t

    def finish(self):
        need(self.vi==self.nv and self.fi==self.nf,"unattributed PLY data")


def bitsum(a):
    return sum(int(POP[a[i:i+(1<<20)]].sum()) for i in range(0,len(a),1<<20))


class Domain:
    """One bit per native ObsMask voxel. No dense per-source label volume."""
    def __init__(self,mask,bb,res):
        need(np.asarray(res).size==1 and float(np.asarray(res).item())==CELL and
             mask.ndim==3 and np.asarray(bb).shape==(2,3),"physical grid")
        self.bb = np.asarray(bb,dtype="f8")
        self.origin = self.bb[0]
        self.shape = np.array(mask.shape,dtype=np.int64)
        need(np.all(self.bb[1]>self.origin) and np.all(self.shape==self.bb[1]-self.origin+2),"ObsMask extent")
        self.bits = np.packbits(mask,axis=None,bitorder="little")
        self.valid = bitsum(self.bits)
        need(self.valid>0,"empty domain")

    def locate(self,xyz):
        grid = np.rint((xyz-self.origin)/CELL).astype(np.int64)
        sel = ((grid>=0)&(grid<self.shape)).all(1)
        x,y,z = grid[sel].T
        ids = (x*self.shape[1]+y)*self.shape[2]+z
        byte = ids >> 3
        bit = (1 << (ids & 7)).astype("u1")
        valid = (self.bits[byte]&bit)!=0
        sel[sel] = valid
        return sel,byte[valid],bit[valid]

    def detail(self):
        return dict(shape=self.shape.tolist(), BB_mm=self.bb.tolist(), valid_voxels=self.valid,
                    mask_bits_sha256=hashlib.sha256(self.bits).hexdigest())


def load_domain(j,n):
    from scipy.io import loadmat
    p = safe(j,j/f"data/dtu_mesh_eval/ObsMask/ObsMask{n}_10.mat")
    obs = loadmat(p,variable_names=["BB","Res","ObsMask"])
    return Domain(obs["ObsMask"],obs["BB"],obs["Res"])


def quotient(num,den):
    return float(num/den) if den>0 else None


class Occupancy:
    def __init__(self,region,scan):
        self.region = region
        self.scan = scan
        self.union = np.zeros_like(region.bits)
        self.repeated = np.zeros_like(region.bits)
        self.ids = set()
        self.draws = self.inside = 0

    def add(self,camera,x,f,area,chunk=CHUNK):
        need(camera not in self.ids and chunk>0,"duplicate camera")
        self.ids.add(camera)
        occupied = np.zeros_like(self.union)
        cdf = np.cumsum(area,dtype=np.float64)
        total = float(cdf[-1])
        need(0<total<=1.e7 and np.isfinite(total),"invalid world area or units")
        count = int(np.ceil(total*DENSITY))
        rng = np.random.default_rng([SEED,self.scan,camera])
        offset = rng.random()
        retained = 0
        for i in range(0,count,chunk):
            size = min(chunk,count-i)
            positions = (np.arange(i,i+size,dtype="f8")+offset)*(total/count)
            tri = np.searchsorted(cdf,np.minimum(positions,np.nextafter(total,0.)),side="right")
            a,b,c = f[tri].T
            u,v = rng.random((size,2)).T
            flip = u+v>1
            u[flip] = 1.-u[flip]
            v[flip] = 1.-v[flip]
            xyz = x[a]*(1.-u-v)[:,None]+x[b]*u[:,None]+x[c]*v[:,None]
            _,byte,bit = self.region.locate(xyz)
            np.bitwise_or.at(occupied,byte,bit)
            retained += len(byte)
        self.draws += count
        self.inside += retained
        self.repeated |= occupied & self.union
        self.union |= occupied
        return dict(samples=count,inside=retained,occupied=bitsum(occupied),
                    bits_sha256=hashlib.sha256(occupied).hexdigest())

    def summary(self):
        count = bitsum(self.union)
        duplicate = bitsum(self.repeated)
        need(0<=duplicate<=count<=self.region.valid,"voxel counts")
        return dict(sources=len(self.ids),samples=self.draws,inside_samples=self.inside,occupied=count,
                    valid_voxels=self.region.valid, multi_source=duplicate,
                    occupied_fraction=quotient(count,self.region.valid),repeat_fraction=quotient(duplicate,count),
                    union_sha256=hashlib.sha256(self.union).hexdigest(),
                    repeated_sha256=hashlib.sha256(self.repeated).hexdigest())


def triangles(x,f,domain):
    area = np.empty(len(f),dtype="f8")
    chosen = np.empty(len(f),dtype=bool)
    for i in range(0,len(f),CHUNK):
        span = slice(i,i+CHUNK)
        a,b,c = (x[ix] for ix in f[span].T)
        area[span] = .5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
        chosen[span] = domain.locate((a+b+c)/3.)[0]
    need(np.isfinite(area).all() and area.sum()>0,"invalid surface area")
    return area,chosen


def incidence(x,f,area,chosen):
    """Shared-edge topology. Sorted edges are reused for both domains."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    nv,nt = len(x),len(f)
    src = f.reshape(-1)
    dst = f[:,[1,2,0]].reshape(-1)
    keys = np.minimum(src,dst).astype(np.int64)
    keys *= nv
    keys += np.maximum(src,dst)
    order = np.argsort(keys,kind="stable").astype(np.int32)

    def sub(idx,valid,raw):
        faces = int(valid.sum())
        if not faces:
            return (dict(vertices=0,faces=0,unreferenced=0,area_mm2=0.,components=0,edges=0,
                         nonmanifold=0,boundary=0,boundary_mm=0.,natural_boundary_mm=0.,
                         selection_boundary_mm=0.,degenerate=0),np.array([],dtype="f8"))
        ordered = keys[idx]
        same = ordered[1:]==ordered[:-1]
        del ordered
        first = np.flatnonzero(np.r_[True,~same]).astype("i4")
        length = np.diff(np.r_[first,len(idx)])
        bd = idx[first[length==1]]
        edge_len = np.linalg.norm(x[src[bd]]-x[dst[bd]],axis=1)
        boundary = float(edge_len.sum())
        count = len(first)
        rogue = int((length>2).sum())
        del length,first
        left = idx[:-1][same]//3
        right = idx[1:][same]//3
        del same
        graph = csr_matrix((np.ones(len(left),"u1"),(left,right)),shape=(nt,nt))
        del left,right
        nc,labels = connected_components(graph,directed=False)
        del graph
        if raw:
            mass = np.bincount(labels,weights=area,minlength=nc)
        else:
            # No original face is split. Vertices touching only at a point
            # remain in separate components, even inside the observed subset.
            present = np.bincount(labels[valid],minlength=nc)>0
            mass = np.bincount(labels[valid],weights=area[valid],minlength=nc)[present]
        used = int(np.count_nonzero(np.bincount(f[valid].ravel(),minlength=nv)))
        stats = dict(vertices=nv if raw else used,faces=faces,unreferenced=nv-used if raw else 0,
                     area_mm2=float(area[valid].sum()),components=len(mass),edges=count,
                     nonmanifold=rogue,boundary=len(bd),boundary_mm=boundary,
                     degenerate=int((area[valid]<=1.e-10).sum()))
        if raw:
            stats.update(natural_boundary_mm=boundary,selection_boundary_mm=0.)
            return stats,mass,float(edge_len[chosen[bd//3]].sum())
        return stats,mass

    full,mass,kept = sub(order,np.ones(nt,dtype=bool),True)
    if chosen.all():
        return (full,mass),(full.copy(),mass)
    roi,parts = sub(order[chosen[order//3]],chosen,False)
    cut = roi["boundary_mm"]-kept
    need(cut>=-1.e-7,"boundary accounting")
    roi.update(natural_boundary_mm=kept,selection_boundary_mm=max(0.,cut))
    return (full,mass),(roi,parts)


def summarize(blocks):
    sums = {k:sum(r[k] for r,_ in blocks) for k in blocks[0][0]}
    area = sums["area_mm2"]
    mass = np.concatenate([z for _,z in blocks])
    need(len(mass)==sums["components"] and np.isclose(mass.sum(),area,rtol=1.e-10,atol=1.e-8),"component areas")
    # Apply R171's threshold once to the entire selected mesh, never to
    # individual source totals. Absolute 1 mm^2 supplies a fixed-size check.
    tiny = mass<area*TINY
    small = mass<1.
    def pct(x):
        # bincount and pairwise summation can differ in the last bits.
        return 100.*min(1.,float(x/area)) if area>0 else None
    sums.update(largest=pct(mass.max()) if len(mass) else None,
                tiny=pct(mass[tiny].sum()), tiny_components=int(tiny.sum()),
                tiny_cut_mm2=area*TINY, under_1mm2_pct=pct(mass[small].sum()),
                under_1mm2_count=int(small.sum()), boundary_per_mm=quotient(sums["boundary_mm"],area),
                bdensity=quotient(1000.*sums["boundary_mm"],area),
                natural_bdensity=quotient(1000.*sums["natural_boundary_mm"],area))
    return sums


def check_field(d,v):
    need(set(v["files"])=={"angles.bin","geometry.npz"} and v["degree"]==3,"field declaration")
    for name,h in v["files"].items():
        need(sha(safe(d,d/name))==h,name)


def multi(j,base,stamp,receipt):
    root = safe(j/"out",base)
    q = read(receipt,stamp)
    cfg, release, proof = q["config"],q["release"],q["proof"]
    n,N,sources = cfg["scan"],cfg["N"],cfg["sources"]
    run = root.relative_to(j/"out").parts[0]
    need(run in ("R177","R178","R179") and len(root.relative_to(j/"out").parts)==4
         and re.fullmatch(r"attempt-\d+",root.name)
         and root.parent.name==cfg["variant"] and root.parent.parent.name==f"scan{n}-n{N}","attempt layout")
    expected = os.environ.get("RUN"+run[1:]+"_SHA",DRIVER)
    need(PIN.fullmatch(expected) and release["driver"]==expected and
         release["modules"]["r177_appearance"]==APPEARANCE,"driver or appearance")
    need(type(n)==int and N in (3,5,10) and sources==(3 if cfg["variant"]=="aux" else N)
         and cfg["size"]==[H,W] and
         q["points"]==sources*H*W,"source grid")
    folder = safe(root, root/"Pile")
    def asset(name):
        p = safe(root,root/name)
        need(sha(p)==q["files"][name],name)
        return p
    req = read(asset("request.json"))
    man = read(asset("manifest.json"))
    graph = read(asset("graph.json"))
    obs = read(asset("Pile/verification.json"))
    field = read(asset("Pile/field.json"))
    ids = ORDER[:sources]
    need(man["root"]==str(root) and man["release"]==release and man["config"]==cfg, "attempt metadata")
    need(proof==obs and graph["source"]==ids and graph["N"]==sources and graph["scan"]==n and
         req["graph"]==sig(graph) and
         req["config"]==cfg and req["release"]==release and req["engine"]==q["engine"] and
         req["front"]==q["front"] and req["parents"]==q["parents"],"source plan")
    mesh = obs["mesh"]
    need(field["camera_ids"]==ids and field["count"]==q["points"] and field["format"]=="R177-SH3-v2" and
         field["request"]==req and mesh["field"]==obs["field_sha"]==q["files"]["Pile/field.json"],
         "field proof")
    check_field(folder,field)
    need(all(q["files"]["Pile/"+k]==h for k,h in field["files"].items()),"field bytes")
    spans = mesh["sources"]
    need([r["camera"] for r in spans]==[r["id"] for r in mesh["projections"]]==ids,"camera order")
    need(sources>3 or mesh["three"]==mesh["all"],"three-camera readout alias")
    products = {}
    for label,count in (("three",3),("all",sources)):
        name = "surface.ply" if count==3 else "surface_all.ply"
        r = mesh[label]
        p = asset("Pile/"+name)
        need(r["path"]==str(p) and r["sha"]==q["files"]["Pile/"+name] and
             all(sum(row[k] for row in spans[:count])==r[k] for k in ("vertices","faces")),"mesh spans")
        if label=="three" or count>3:
            products[label] = r
    asset("Pile/median.npz")
    return dict(scan=n,run=run,field_sources=ids,input_count=N,method="Pile",variant=cfg["variant"],
                driver=expected,field_sha=mesh["field"],mesh=products,spans=spans,
                median_sha=q["files"]["Pile/median.npz"],config=cfg),folder


def cold(j,base,stamp,receipt):
    safe(j/"out/R176",base)
    q = read(receipt,stamp)
    n,method,r = q["scan"],q["method"],q["repeat"]
    need(q["mode"]=="cold" and method in ("Pile","K5") and type(n)==int and r in (1,2,3)
         and base.name==f"scan{n}-r{r}" and q["on_disk"]==str(base),"cold job")
    folder = safe(base,base/method)
    driver = os.environ.get("WORKER176_SHA",WORKER)
    front = read(safe(base,base/"front.json"))
    proof = read(safe(folder,folder/("verified.json" if method=="Pile" else "identity.json")))
    need(PIN.fullmatch(driver) and q["initialization"]["worker"]==front["program"]==driver and
         front["source"]==q["source_adapter"]==INPUT and front["scan"]==n and front["tag"]==method and
         front["shape"]==[3,H,W] and front["front"]==q["front"] and
         all(proof["request"][k]==v for k,v in front.items()),"cold request")
    field = read(safe(folder,folder/"field.json"))
    check_field(folder,field)
    mesh = proof["mesh"]
    need(q["field_sha"]==proof["field"]["sha"]==sha(folder/"field.json") and
         q["points"]==field["count"]==3*H*W and q["median_sha"]==sha(safe(folder,folder/"median.npz"))
         and q["mesh_sha"]==mesh["sha"]==sha(safe(folder,folder/"surface.ply")) and
         mesh["path"]==str(folder/"surface.ply"),"cold field and mesh")
    if method=="Pile":
        need(all(proof["files"][k]==h for k,h in {**field["files"],"field.json":q["field_sha"],
             "median.npz":q["median_sha"],"surface.ply":q["mesh_sha"]}.items()),"cold Pile files")
    return dict(scan=n,run="R176",field_sources=ORDER[:3],input_count=3,method=method,variant="cold",
                repeat=r,driver=driver,field_sha=q["field_sha"],mesh=dict(three=mesh),
                median_sha=q["median_sha"],spans=None),folder


def replay(path,ids):
    with np.load(path,allow_pickle=False) as data:
        K,E,z = (data[k] for k in ("K","E","z"))
    n = len(ids)
    need(K.shape==(n,3,3) and E.shape==(n,4,4) and z.shape==(n,H,W) and
         all(np.isfinite(a).all() for a in (K,E,z)),"median grids")
    for a,b,c in zip(K,E,z):
        yield grid_mesh(dict(K=a,w2c=b),c)


def measure(meta,folder,region,which):
    ids = meta["field_sources"]
    output = {}
    readers = {k:Surface(safe(folder,Path(r["path"])),r) for k,r in meta["mesh"].items()}
    use_all = "all" in readers and which!="three"
    use_three = which!="all" or len(ids)==3
    declared = meta["spans"]
    raw,roi,per_camera = [],[],[]
    voxels = Occupancy(region,meta["scan"])
    grids = replay(safe(folder,folder/"median.npz"),ids)
    for i,cam in enumerate(ids):
        if i==3 and not use_all:
            break
        ref,tref = next(grids)
        nv,nf = len(ref),len(tref)
        span = dict(camera=cam,vertices=nv,faces=nf)
        if declared is not None:
            need(span==declared[i],"grid replay counts")
        reader = readers["all"] if i>=3 else readers["three"]
        x,f = reader.take(nv,nf)
        if use_all and i<3:
            a,b = readers["all"].take(nv,nf)
            need(np.array_equal(a,x) and np.array_equal(b,f),"three-source prefix changed")
            del a,b
        drift = float(np.abs(x-ref).max())
        need(np.array_equal(f,tref) and drift<1.e-10,"grid replay geometry")
        del ref,tref
        x *= 1000.
        need(np.abs(x).max()<10000 and 150.<np.median(x[:,2])<1500.,"expected DTU world metres")
        area,sel = triangles(x,f,region)
        full,kept = incidence(x,f,area,sel)
        raw.append(full)
        roi.append(kept)
        record = voxels.add(cam,x,f,area)
        per_camera.append(dict(**span,area_mm2=full[0]["area_mm2"],observed_faces=kept[0]["faces"],
                               max_replay_error_mm=1000*drift,**record))
        del x,f,area,sel
        label = "three" if i==2 and use_three else "all" if i+1==len(ids) and use_all else None
        if label:
            output[label] = dict(mesh_sha=meta["mesh"][label]["sha"],camera_ids=ids[:i+1],
                                 raw=summarize(raw),observed=summarize(roi),voxel=voxels.summary())
    readers["three"].finish()
    if use_all:
        readers["all"].finish()
    need(output,"no selected readout")
    return dict(products=output,sources=per_camera,region=region.detail())


def verify(j,o,a):
    import scipy
    base = a.attempt or a.cold
    receipt = safe(j,base/("complete.json" if a.attempt else "receipt.json"))
    stamp = sha(receipt)
    need(a.sha256 is None or stamp==a.sha256,"receipt pin")
    meta,folder = (multi if a.attempt else cold)(j,base,stamp,receipt)
    n = meta["scan"]
    need(n in o.ORDER,"unknown DTU scan")
    gt = o.gt_signature(j,n)
    which = a.which if len(meta["field_sources"])>3 else "three"
    req = dict(sources=meta,which=which,protocol=RULE,program=sha(HERE),reader=OREAD,
               receipt=str(receipt),receipt_sha256=stamp,gt=gt,
               versions=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0]))
    return req,folder


def short(n,result):
    for label,v in result["products"].items():
        z = v["voxel"]
        print("MESH178",n,label,"sources",v["camera_ids"],"occupied",z["occupied"],"/",z["valid_voxels"],
              "repeat",z["multi_source"],"/",z["occupied"],flush=True)
        for key in ("raw","observed"):
            t = v[key]
            print(key,*(f"{k}={t[k]}" for k in ("vertices","faces","area_mm2","components","tiny","bdensity")),
                  flush=True)


def run(j,o,a):
    begin = time.monotonic()
    req,folder = verify(j,o,a)
    n = req["sources"]["scan"]
    root = safe(j,j/f"out/R178/mesh/scan{n}"/sig(req))
    complete = safe(root,root/"complete.json")
    if complete.is_file():
        q = read(complete)
        need(q["request"]==req,"different request")
        p = safe(root,Path(q["output"]))
        result = read(p,q["result_sha256"])
        need(safe(root,p.parent/"complete.json").read_bytes()==complete.read_bytes(),"published receipt")
        print("EXISTING178",complete,flush=True)
        short(n,result)
        return
    if a.verify:
        print("VERIFIED178",n,req["receipt_sha256"],"not measured",flush=True)
        return
    d = safe(root,root/f"attempt-{time.time_ns()}")
    d.mkdir(parents=True)
    write(d/"request.json",req)
    print("START178",d,flush=True)
    try:
        region = load_domain(j,n)
        result = measure(req["sources"],folder,region,req["which"])
        need(verify(j,o,a)[0]==req,"source changed")
        dest = d/"result.json"
        write(dest,result)
        record = dict(request=req,output=str(dest),result_sha256=sha(dest),seconds=time.monotonic()-begin)
        if os.name=="posix":
            import resource
            record["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write(d/"complete.json",record)
        os.link(d/"complete.json",complete)
    except BaseException:
        write(d/"failure.json",dict(error=traceback.format_exc()))
        raise
    short(n,result)
    print("DONE178",complete,sha(complete),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--attempt",type=Path)
    choice.add_argument("--cold",type=Path)
    parser.add_argument("--which",choices=("three","all","both"),default="both")
    parser.add_argument("--sha256",type=str.lower,help="expected attempt complete.json or cold receipt.json")
    parser.add_argument("--verify",action="store_true",help="check sealed inputs and any existing result only")
    a = parser.parse_args()
    j,o = roots()
    with contextlib.ExitStack() as stack:
        if os.name=="posix":
            import fcntl
            if hasattr(os,"sched_getaffinity"):
                os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-1:])
            lock = stack.enter_context(safe(j,j/"logs/dtu-score.lock").open("a"))
            fcntl.flock(lock,fcntl.LOCK_EX)
        run(j,o,a)


if __name__=="__main__":
    main()
