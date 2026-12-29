"""R177 multi-camera appearance using intact per-ray contributor lists.

On CUDA use the hash-verified R46 row builder. Each row sees the whole field,
with no separate per-chunk depth sorts. The 24 updates pool both resolutions
before advancing any coefficient. Only directional solves are chunked.
"""
import time

import numpy as np
import torch
if __package__:
    from . import r177_sh as S
else:
    import r177_sh as S

need = S.need
PROBES = (0, 1, 4, 8, 16, 24)


def now(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def group_map(d, v, block=8192):
    """Construct support-specific H. Rows with m<=1 have zero angular signal."""
    rows,n = v.shape
    need(d.shape == (rows,n,3) and 0 < n <= 32 and rows > 0 and block > 0, "observations")
    need(torch.isfinite(v).all() and (v >= 0).all(), "negative weights")
    support = v > 0
    count = support.long().sum(-1)
    groups = []
    residual = d.new_zeros((), dtype=torch.float64)
    hist = torch.bincount(count, minlength=n+1).tolist()
    for m, size in enumerate(hist):
        if not size or m < 2:
            continue
        idx = torch.nonzero(count == m, as_tuple=True)[0]
        col = torch.nonzero(support[idx], as_tuple=True)[1].reshape(size, m)
        flat = idx[:,None]*n+col
        need(flat.max() < 2**31, "observation index")
        # Each positive support is an SPD dual solve instead of a dense view
        # inverse. Centering eliminates the constant angular direction.
        blocks = torch.empty((size, m, m), device=d.device, dtype=v.dtype)
        eye = torch.eye(m, device=d.device, dtype=torch.float64)
        for i in range(0,size,block):
            sl = slice(i,i+block)
            pick = flat[sl]
            dirs = S.unit(d.reshape(-1,3)[pick])
            vals = v.flatten()[pick].double()
            q = vals / vals.sum(1,keepdim=True)
            k = S.kernel(dirs,dirs)
            z = k @ q[:,:,None]
            g = (k-z-z.transpose(1,2)+(q[:,:,None]*z).sum(1,keepdim=True)) / S.REG
            g = .5*(g+g.transpose(1,2))
            s = vals.sqrt()[:,:,None]
            p = eye+s*g*s.transpose(1,2)
            b = s*g
            a = torch.cholesky_solve(b, torch.linalg.cholesky(p))
            err = (p@a-b).abs().amax() / b.abs().amax().clamp_min(1.)
            residual = torch.maximum(residual,err)
            h = g-b.transpose(1,2)@a
            blocks[sl] = .5*(h+h.transpose(1,2))
        groups.append((flat.int(),blocks))
    need(float(residual) < 1.e-7, "linear residual")
    sizes = sum(idx.numel()*idx.element_size()+H.numel()*H.element_size() for idx,H in groups)
    return groups, dict(m=hist,relative_residual=float(residual),mapping_bytes=sizes)


def advance(groups, b):
    pred = torch.zeros_like(b, memory_format=torch.contiguous_format)
    x, z = b.reshape(-1,3), pred.view(-1,3)
    for idx,h in groups:
        z[idx] = torch.bmm(h,x[idx])
    return pred


def summarise(obs, op, c0, c, f, b, v, t):
    angular = c.new_zeros((),dtype=torch.float64)
    if t:
        for i in range(0,len(f),32768):
            sl = slice(i,i+32768)
            y = f[sl].double()
            angular += ((b[sl].double()-v[sl,:,None].double()*y)*y).sum()
    total = S.REG*(c-c0).square().sum().double()+angular
    error = c.new_zeros((),dtype=torch.float64)
    mse = []
    for u in obs:
        x = c+f[:,u["slot"]]
        raw = (op(u,x,False)-u["y"]).square()
        total += u["weight"]*raw.sum()
        y = (op(u,x.clamp(0,1),False)-u["y"]).square()
        error += u["weight"]*y.sum()
        mse.append(float(y.mean()))
    denom = sum(o["y"].numel()*o["weight"] for o in obs)
    need(torch.isfinite(total+error) and float(angular) >= -1.e-5, "non-finite objective")
    return dict(t=t,loss=float(total/denom),deployed=float(error/denom),
                angular=float(angular/denom),mse=mse)


@torch.no_grad()
def solve(obs, c0, d, op, block=8192):
    """Return angular RHS and projected iterates. All gradients refer to y_t."""
    rows,n,_ = d.shape
    need(c0.shape==(rows,3) and len(obs) == 2*n, "two scales per source")
    need([u["slot"] for u in obs] == list(range(n))*2, "camera order")
    need(len({u["camera"] for u in obs}) == n and
         all(u["camera"] == obs[j%n]["camera"] for j,u in enumerate(obs)), "camera identity")
    start = now(d.device)
    v = torch.stack([obs[j]["v"] + obs[n+j]["v"] for j in range(n)],1)
    h = torch.zeros_like(v[:,0])
    for u in obs:
        h.add_(u["v"])
    need(((h-v.sum(1)).abs()/(.1+h)).max() < 5e-6,"mass")
    H, diag = group_map(d,v,block)
    diag["prepare"] = now(d.device)-start
    denom = (h+S.REG)[:,None]
    c, y = c0.clone(), c0.clone()
    f = c0.new_zeros((rows,n,3))
    extrap = f
    b = None
    check, train, history = 0., 0., []
    tick = now(d.device)
    for t in range(25):
        if t:
            g = S.REG*(y-c0)
            grad = torch.zeros_like(extrap)
            for u in obs:
                j = u["slot"]
                dx = u["weight"]*op(u,y+extrap[:,j],True)
                g += dx
                grad[:,j] += dx
            new = (y-g/denom).clamp(0.,1.)
            mu = (t-1.)/(t+2.)
            y,c = new+mu*(new-c),new
            b = v[:,:,None]*extrap-grad
            new_f = advance(H,b)
            extrap,f = new_f+mu*(new_f-f),new_f
        if t in PROBES:
            at = now(d.device)
            train += at-tick
            history.append(summarise(obs,op,c0,c,f,b,v,t))
            tick = now(d.device)
            check += tick-at
    need(torch.isfinite(c).all() and torch.isfinite(f).all() and (b[v==0]==0).all(), "fit")
    diag.update(steps=24,training=train,checks=check,history=history,
                cameras=[o["camera"] for o in obs[:n]],support=int((v>0).sum()))
    return c,v,b,f,diag


def directions(x, centers):
    return S.unit(centers.double()[None] - x.double()[:,None])


def assemble(C, w, trip, M, camera_ids, max_bytes):
    """Camera-by-camera R46 validity checks and optional host spill.

    Spill uses the exact same sparse rows. Never re-rasterize a subset of
    contributors to a ray. An explicit cache budget can be set per run.
    """
    D, k = C.A.D, C.k
    X = M["base"][0]
    K,E,pictures,_ = trip
    n = len(K)
    need(len(X)>0 and len(camera_ids)==n and len(E)==len(pictures)==len(w["K"])==n, "views")
    frames = k.T(np.stack(pictures))/255.
    obs = []
    lib = D.Rows.load()
    rows_bytes, spilled, adjoint = 0, 0, 0.
    for scale in ("full","std"):
        bank = (K,E,frames) if scale == "full" else (w["K"],w["E"],k.T(w["rgb"])/255.)
        for i,(cam,e,y) in enumerate(zip(*bank)):
            z = k.calibration(k.arr(k.T(cam)) if scale == 'full' else cam,e,*y.shape[:2])
            part, size = D.cache({"full":[(z,y)],"std":[]},M,lib)
            items,_,_,ad = part
            need(len(items)==1 and ad < 1.e-6, "row builder")
            u = items[0]
            adjoint = max(ad,adjoint)
            u.update(camera=int(camera_ids[i]),slot=i,scale=scale,host=False)
            del u["op"]
            r = u["cache"]
            if rows_bytes + size > max_bytes:
                r.ptr = r.ptr.cpu()
                r.pairs = r.pairs.cpu()
                u["host"] = True
                spilled += size
            else:
                rows_bytes += size
            obs.append(u)
    eye = torch.stack([m["cam"].raster_settings.campos for m in obs[:n]]).contiguous()
    for i,m in enumerate(obs):
        need(torch.equal(m["cam"].raster_settings.campos,eye[i%n]),"centers")
        need(torch.equal(m["d"],obs[i%n]["d"]),"angular mismatch")
    for m in obs:
        del m["cam"],m["d"]
    def op(m,color,grad):
        if not m["host"]:
            return D.op(m,color,grad)
        r = m["cache"]
        ptr, data = r.ptr,r.pairs
        try:
            r.ptr,r.pairs = ptr.to(X.device),data.to(X.device)
            return D.op(m,color,grad)
        finally:
            r.ptr,r.pairs = ptr,data
    return obs,op,eye,dict(on_device=rows_bytes,on_host=spilled,adjoint=adjoint,
                           pairs=[a["cache"].nnz for a in obs])


class Reader:
    """Device-resident wide indices, arbitrary batches of complete rows.

    Stored RGB triplets are addressed using integer offsets. No high bits
    carry support or control information and no numeric mask is reserved.
    """
    def __init__(self, dataset, eyes, xyz, block=65536):
        S.check(dataset,len(eyes))
        rows = len(xyz)
        mask, flags, off, dc, coeff = dataset
        need(rows == len(mask) and xyz.shape==(rows,3) and block>0, "shading shape")
        self.xyz = xyz
        self.eye = torch.as_tensor(eyes, device=xyz.device).double()
        self.dc = torch.as_tensor(dc,device=xyz.device)
        self.coef = torch.as_tensor(coeff,device=xyz.device)
        self.chunks = []
        offsets = torch.as_tensor(off.astype(np.int64),device=xyz.device)
        mask64 = torch.as_tensor(mask.astype(np.int64),device=xyz.device)
        support = ((mask64[:,None] >> torch.arange(len(eyes),device=xyz.device)) & 1).bool()
        count = support.long().sum(1)
        count[torch.as_tensor(flags != 0,device=xyz.device)] = -1
        self.hist = {}
        for m in torch.unique(count).tolist():
            r = torch.where(count == m)[0]
            self.hist[m] = len(r)
            if m in (0,1):
                continue
            width = 15 if m < 0 else m-1
            for idx in r.split(block):
                slots = None if m == -1 else torch.where(support[idx])[1].reshape(-1,m).int()
                self.chunks.append((idx,slots,offsets[idx],torch.arange(width,device=xyz.device)))
        self.workspace = sum(x.numel()*x.element_size() for row in self.chunks for x in row if x is not None)

    @torch.no_grad()
    def color(self, camera):
        c = torch.as_tensor(camera,device=self.xyz.device,dtype=torch.float64)
        need(c.shape == (3,), "camera center")
        out = self.dc.clone()
        for idx,slots,offset,ran in self.chunks:
            x = self.xyz[idx,None].double()
            v = torch.nn.functional.normalize(c-x,dim=-1)
            beta = self.coef[offset[:,None]+ran[None]].double()
            if slots is None:
                phi = S.design(v,3)
            else:
                d = torch.nn.functional.normalize(self.eye[slots]-x,dim=-1)
                z = S.kernel(v,d)
                phi = z[:,:,:-1]-z[:,:,-1:]
            out[idx] = (self.dc[idx].double() + (phi @ beta).squeeze(1)).float()
        return out


def render(C, geo, color, k, e, h, w):
    z = color.new_empty((len(color),0))
    item = dict(geo, color=color, origin=z, coeff=z.unsqueeze(-1).expand(-1,0,3))
    return C.A.D.sh.rays(item,k,e,h,w)


def pose_center(e):
    e = np.asarray(e, dtype=np.float64)
    need(e.shape == (4,4) and np.allclose(e[3],[0,0,0,1]),"extrinsics")
    return (-e[:3,3]@e[:3,:3]).astype(np.float32)


def geometry(C,M):
    x,q,sc = M["base"][:3]
    geo = dict(xyz=x,quat=q,scale=sc,reference=M["reference"],axis=M["a"].T.contiguous())
    need(set(geo)==set(C.A.D.sh.GEOMETRY), "geometry")
    for k,tail in C.A.D.sh.GEOMETRY.items():
        need(geo[k].shape==(len(x),*tail) and geo[k].dtype==torch.float32 and
             torch.isfinite(geo[k]).all(), k)
    need((sc>0).all() and (geo["axis"]>=0).all() and (geo["axis"]<=.86).all(), "bounds")
    return geo


def save(C,d,geo,packed,eyes,ids,request):
    sh, R = C.A.D.sh, C.R
    d.mkdir(exist_ok=False)
    key = sh.geo_digest(geo)
    with R.produce(d/"geometry.npz") as f:
        np.savez(f,**{k:sh.numpy(x) for k,x in geo.items()})
    length = S.save(d/"angles.bin",packed,sh.numpy(eyes),key)
    files = {name:R.sha(d/name) for name in ("geometry.npz","angles.bin")}
    state = dict(format="R177-SH3-v2",geometry=key,count=len(geo["xyz"]),camera_ids=list(ids),
                 files=files,appearance_bytes=length,degree=3,request=request)
    R.put(d/"field.json",state)
    return R.sha(d/"field.json")


def restore(C,d,pin,device="cuda"):
    R, sh = C.R, C.A.D.sh
    meta = R.read(d/"field.json",pin)
    need(meta["format"] == "R177-SH3-v2" and meta["degree"] == 3 and
         set(meta["files"]) == {"angles.bin","geometry.npz"}, "field metadata")
    for f,h in meta["files"].items():
        R.match(d/f,h)
    with np.load(d/"geometry.npz",allow_pickle=False) as a:
        geo = dict(a)
    need(set(geo) == set(sh.GEOMETRY) and sh.geo_digest(geo) == meta["geometry"], "geometry digest")
    for k,tail in sh.GEOMETRY.items():
        need(geo[k].shape == (meta["count"],*tail) and geo[k].dtype == np.float32 and
             np.isfinite(geo[k]).all(), "geometry data")
    packed, eyes = S.load(d/"angles.bin", meta["geometry"])
    need(len(eyes) == len(meta["camera_ids"]) == len(set(meta["camera_ids"])), "camera table")
    geo = sh.tensors(geo,device)
    return geo,Reader(packed,eyes,geo["xyz"]),meta


def direct_mesh(C,d,field_pin,geo,reader,w,ids):
    """Same exact field, two views of coverage. Store every unmerged source."""
    need(C.R.sha(d/"field.json")==field_pin, "field drift")
    depth, stats = [], []
    for i,(K,E) in enumerate(zip(w["K"],w["E"])):
        col = reader.color(pose_center(E))
        out = render(C,geo,col,K,E,504,672)
        need(all(torch.isfinite(t).all() for t in out.values()), "renderer")
        depth.append(out["z"].cpu().numpy())
        stats.append(dict(id=ids[i],hit=float((out["z"]>.01).float().mean()),
                          alpha=float(out["alpha"].mean()),
                          sha={s:C.A.D.A.hash_tensor(t) for s,t in out.items()}))
    z = np.stack(depth)
    need(z.shape == (len(ids),504,672), "source depth")
    C.k.io.npz_atomic(d/"median.npz",z=z,K=w["K"],E=w["E"])
    blocks = C.k.grid(w,z)
    need(len(blocks) == len(ids), "grid coverage")
    source = [dict(camera=int(c),vertices=len(x),faces=len(t)) for c,(x,t) in zip(ids,blocks)]
    a = C.k.write_mesh(d/"surface.ply",blocks[:3])
    all_views = C.k.write_mesh(d/"surface_all.ply",blocks) if len(ids)>3 else a
    need(C.R.sha(d/"field.json")==field_pin and all(s["faces"] for s in source), "source geometry")
    return dict(field=field_pin,sources=source,projections=stats,three=a,all=all_views)


@torch.no_grad()
def build(C, w, trip, M, ids, d, request, max_cache_gib=16, check_sh=None):
    ids = list(map(int,ids))
    need(ids[:3]==[22,25,28] and len(set(ids))==len(ids) and len(ids) in (3,5,10), "nested set")
    need(0 <= max_cache_gib <= 48, "budget")
    geo = geometry(C,M)
    xyz = geo["xyz"]
    need(len(xyz) == len(ids)*504*672, "native density")
    c0 = C.k.T(w["rgb"]).reshape(-1,3)/255.
    need(torch.equal(c0,M["base"][3]), "base color")
    start = now(xyz.device)
    obs,op,centers,rows = assemble(C,w,trip,M,ids,int(max_cache_gib*(1<<30)))
    dirs = directions(xyz,centers)
    begin = now(xyz.device)
    c,v,b,f,diag = solve(obs,c0,dirs,op)
    del obs, op
    fit = now(xyz.device)
    payload, proof = S.pack(dirs,v,b,c)
    del dirs
    stamp = save(C,d,geo,payload,centers,ids,request)
    restored, reader, meta = restore(C,d,stamp,xyz.device)
    need(all(torch.equal(restored[k],x) for k,x in geo.items()), "field value drift")
    t = now(xyz.device)
    errors = []
    for slot,eye in enumerate(centers):
        value = reader.color(eye)
        supported = v[:,slot]>0
        gap = (value-c-f[:,slot]).abs().masked_fill(~supported[:,None],0).amax()
        errors.append(float(gap))
    need(max(errors)<.0005, "training/deployment mismatch")
    audit = None if check_sh is None else check_sh(C,w,restored,reader,centers,v,b,c)
    del c,v,b,f,payload
    measured = now(xyz.device)
    results = direct_mesh(C,d,stamp,restored,reader,w,ids)
    finish = now(xyz.device)
    info = dict(field_sha=stamp,digest=meta["geometry"],model_bytes=sum((d/p).stat().st_size
                for p in ("angles.bin","field.json","geometry.npz")),angular=proof,
                angular_cache=reader.workspace,rows=rows,fit=diag,source_recovery_error=errors,
                explicit_regression=audit,
                times=dict(operators=begin-start,fit=fit-begin,save_restore=t-fit,check=measured-t,
                           mesh=finish-measured),mesh=results)
    C.R.put(d/"verification.json",info)
    return info
