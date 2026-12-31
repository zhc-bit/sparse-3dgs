"""Tanks and Temples: twenty full source charts, Pile and native all-camera mesh.

Use the same A100 environment as joint39.py. No target access or scoring.
python -Bu "$R/r189_build.py" "$R/tnt20/Truck/input.json"
Input JSON: scene, convention ("colmap" or "opencv"), photos in locked order.
Each photo has name, file, sha256, K (native pinhole), E (world to camera).
The Pile archive is normalized. Use Pile/surface_world.ply for evaluation
in the ORIGINAL input reconstruction frame, before any benchmark alignment.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback
from unittest.mock import patch
import numpy as np

ROOT = Path('/UNICOMFS/sysu_xdliang_5/VRLab')
HERE = Path(__file__).absolute()
N = 20
IDS = tuple(range(N))
SCENES = ('Barn','Caterpillar','Ignatius','Truck')
W,H = 1600,1200


def need(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def safe(base, p):
    need(p.is_absolute() and base in p.parents and p.resolve()==p and not p.is_symlink(),p)
    return p


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def normalize(E):
    """R44 mipfront: solve the optical-axis focus using source poses only."""
    rot,t = E[:,:3,:3],E[:,:3,3]
    centers = -np.einsum('nji,nj->ni',rot,t)
    axes = rot[:,2,:]
    J = np.eye(3)[None]-axes[:,:,None]*axes[:,None,:]
    cond = float(np.linalg.cond(J.sum(0)))
    need(cond<1.e9,('ill-conditioned source axes',cond))
    origin = np.linalg.solve(J.sum(0),np.einsum('nij,nj->i',J,centers))
    scale = float(np.median(np.linalg.norm(centers-origin,axis=-1)))
    need(1.e-6<scale<1.e6 and np.isfinite(origin).all(),'gauge')
    out = E.copy()
    out[:,:3,3] = (rot@origin+t)/scale
    nc = (centers-origin)/scale
    np.testing.assert_allclose(out[:,:3,3],-np.einsum('nij,nj->ni',rot,nc),rtol=1.e-8,atol=1.e-8)
    np.testing.assert_allclose(out[:,:3,3]*scale-rot@origin,t,rtol=1.e-9,atol=1.e-9)
    gauge = dict(origin=origin.tolist(),scale=scale,condition=cond,
                 camera_centers_world=centers.tolist(),camera_centers_solver=nc.tolist(),
                 signed_focus_z=out[:,2,3].tolist(),solver_from_world='(X-origin)/scale',
                 world_from_solver='scale*X+origin',original_units='input COLMAP units, not necessarily meters',
                 solver_mm_in_input_units=scale*.001,depth_scan_half_range_in_input_units=scale*.012)
    return out,gauge


def cycle(dist):
    """Exact Held-Karp recurrence, compact arrays and deterministic lexicographic ties."""
    dist = np.asarray(dist,dtype=np.float64)
    need(dist.shape==(N,N) and 2 <= N <= 20,'cycle matrix')
    m = N-1
    bits = 1 << np.arange(m,dtype=np.int32)
    codes = np.arange(1<<m,dtype=np.int32)
    sizes = np.zeros(len(codes),dtype=np.uint8)
    for bit in bits:
        sizes += (codes & bit) != 0
    # D[i,S] is the remaining cost at camera i+1. States containing i+1
    # are left at infinity. The table is 76 MiB for twenty cameras.
    D = np.full((m,len(codes)),np.inf)
    D[:,0] = dist[1:,0]
    for size in range(1,m):
        masks = codes[sizes==size]
        for i,bit in enumerate(bits):
            keys = masks[(masks & bit)==0]
            val = np.full(len(keys),np.inf)
            for j,b in enumerate(bits):
                cost = dist[i+1,j+1]
                if j != i and np.isfinite(cost):
                    np.minimum(val,D[j,keys ^ b]+cost,out=val)
            D[i,keys] = val
    seq = [0]
    mask = (1<<m)-1
    while mask:
        cost,nxt = min((dist[seq[-1],j+1]+D[j,mask^(1<<j)],j+1)
                       for j in range(m) if mask & (1<<j))
        need(np.isfinite(cost),'no mutually supported ring, see camera_geometry.json')
        seq.append(nxt)
        mask ^= 1<<(nxt-1)
    return tuple(seq)


def neighbors(gauge,strategy):
    centers = np.asarray(gauge['camera_centers_solver'])
    d = np.linalg.norm(centers[:,None]-centers[None],axis=2)
    need(d.shape==(N,N) and d[np.triu_indices(N,1)].min()>1.e-6,'identical camera centers')
    # bind_ring below computes the exact constrained tour after the frustum test.
    tour = IDS
    rows = {}
    for i in IDS:
        k = tour.index(i)
        choices = (tour[k-1],tour[(k+1)%N]) if strategy=='nearest-cycle' else [j for j in IDS if j!=i]
        rows[i] = sorted(choices,key=lambda j:(d[i,j],j))[:2]
    return rows,dict(strategy=strategy,center_distances=d.tolist(),tour=list(tour) if strategy=='nearest-cycle' else None,
                     chosen={str(i):r for i,r in rows.items()})


def read_input(root,manifest,strategy):
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    data = safe(root,manifest).read_bytes()
    info = json.loads(data)
    scene = info['scene']
    need(scene in SCENES and len(info['photos'])==N,'expected 20 source photographs')
    convention = info['convention'].lower()
    need(convention in ('opencv','colmap'),'pixel convention')
    K,E,images,digests,cams = [],[],[],[],[]
    for i,p in enumerate(info['photos']):
        path = safe(root,manifest.parent/Path(p['file']))
        b = path.read_bytes()
        pin = hashlib.sha256(b).hexdigest()
        need(pin==p['sha256'],('changed RGB',path))
        img = cv2.imdecode(np.frombuffer(b,dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        need(img is not None and img.dtype==np.uint8 and img.shape[2]==3,'source RGB')
        h,w = img.shape[:2]
        need(w==p.get('width',w) and h==p.get('height',h),'native dimensions')
        kin = np.array(p['K'],dtype='f8')
        pose = np.array(p.get('E',p.get('w2c')),dtype='f8')
        if pose.shape==(3,4):
            pose = np.vstack([pose,[0,0,0,1]])
        need(kin.shape==(3,3) and pose.shape==(4,4) and np.isfinite(kin).all() and
             np.isfinite(pose).all() and min(kin[0,0],kin[1,1])>0 and
             np.allclose(kin[2],[0,0,1]) and np.allclose(pose[3],[0,0,0,1]),'pinhole calibration')
        R = pose[:3,:3]
        need(np.max(abs(R.T@R-np.eye(3)))<1.e-6 and abs(np.linalg.det(R)-1.)<1.e-6,'invalid rotation')
        k = kin.copy()
        if convention=='colmap':
            k[:2,2] -= .5
        sx,sy = W/w,H/h
        resized = np.array([[sx,0,(sx-1)*.5],[0,sy,(sy-1)*.5],[0,0,1.]])@k
        rgb = cv2.cvtColor(cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        K.append(resized)
        E.append(pose)
        images.append(rgb)
        digests.append(pin)
        cams.append(dict(slot=i,name=p['name'],file=str(path),sha256=pin,width=w,height=h,
                         native_K=kin.tolist(),original_w2c=pose.tolist(),K=resized.tolist(),
                         scale_xy=[sx,sy],pixel_sha256=hashlib.sha256(rgb).hexdigest()))
    need(len({x['name'] for x in cams})==len(set(digests))==N,'duplicate camera/file')
    extr,gauge = normalize(np.stack(E))
    chosen,selection = neighbors(gauge,strategy)
    for i,c in enumerate(cams):
        c.update(solver_w2c=extr[i].tolist(),neighbors=chosen[i],
                 neighbor_names=[cams[j]['name'] for j in chosen[i]])
    receipt = dict(scene=scene,dataset='Tanks and Temples',input=str(manifest),
                   input_sha256=hashlib.sha256(data).hexdigest(),convention=convention,cameras=cams,
                   resampling='full frame INTER_AREA to 1600x1200, independent x/y factors, no crop or padding',
                   selection=selection,gauge=gauge)
    return (np.stack(K),extr,images,digests),receipt,chosen


def graph(F,trip,receipt,chosen):
    V = F.V
    plan = V.close(list(IDS),chosen,2)
    need(len(plan['components'])==1 and not plan['missing'] and plan['counts']['directed']==2*N,
         ('disconnected graph',plan['components']))
    ids = list(IDS)
    g = F._compact(plan,ids,2)
    g.update(source=ids,N=N,scan=SCENES.index(receipt['scene'])+1,scene=receipt['scene'],
             dataset=receipt['dataset'],strategy=receipt['selection']['strategy'],third=None,
             input=F._identity(trip),source_receipt=V.signature(receipt),
             names=[x['name'] for x in receipt['cameras']],in_degree=plan['in_degree'])
    return g


def estimate(C,F,d,trip,g,model,api,net,event):
    """Use the original N-source R177 calls with this scene's source-only graph."""
    A = C.A.N
    def log(key,value):
        event('front_'+key,value)
    with C.torch.no_grad(),C.k.kernel39('strict'):
        w,rows,grids,delta = F._contexts(A,trip,api,model,g,log)
    C.R.table(d/'sensors.csv',rows)
    C.R.put(d/'intrinsics.json',grids)
    with C.torch.no_grad():
        pairs,flow = F._neutral(A,w,net,g,log)
        C.R.table(d/'matches.csv',flow)
        evidence,summary,sources = F._evidence(A,w,pairs,g)
        del pairs
        w.update(evidence,ids=np.arange(N,dtype=np.int64))
        F.validate_outputs(w,trip,g,A.cal)
    need(summary['points']==w['z'].size and summary['anchors']==int(w['keep'].sum()),'anchor count')
    for i,row in enumerate(sources):
        z = w['z'][i]
        row.update(median_z=float(np.median(z)),fraction_near=float((z<=.2).mean()),
                   fraction_beyond_recover=float((z>=3.).mean()))
    C.R.put(d/'front189.json',dict(summary=summary,per_camera=sources,depth_comparisons=delta,
                                    schedule=F.V.signature(g),da3_calls=len(rows)))
    return w,summary


def pack20(S, d, v, b, c, block=4096):
    """Pack scene rows in original order. b must vanish outside support.

    FP64 primal coefficients certify both the RGB interpretation and FP32
    storage. The angular support is per point, not per pixel or per scale.
    """
    torch, unit, explicit, fit = S.torch, S.unit, S.explicit, S.fit
    design, bound, EPS, slots = S.design, S.bound, S.EPS, S.slots
    rows, n = v.shape
    need(rows > 0 and 0 < n <= 32 and block > 0 and c.shape == (rows, 3)
         and d.shape == b.shape == (rows, n, 3), "field shape")
    need(torch.isfinite(v).all() and (v >= 0).all() and torch.isfinite(b).all()
         and torch.isfinite(c).all() and (b[v == 0] == 0).all(), "invalid input")
    mask = ((v > 0).long() << torch.arange(n, device=v.device)).sum(1)
    dc = c.float().clone()
    literal = torch.zeros(rows, dtype=torch.uint8, device=v.device)
    pieces = []
    drift = v.new_zeros((), dtype=torch.float64)
    cert = (dc.double() - c.double()).abs().amax()
    # Use one bucket per cardinality rather than up to 2**20 support masks.
    # Column IDs remain in ascending per-row source order, as in R177.
    sizes = (v > 0).sum(1)
    for m in range(2,n+1):
        idx = torch.where(sizes == m)[0]
        if idx.numel() == 0:
            continue
        for r in idx.split(block):
            cols = torch.where(v[r] > 0)[1].reshape(len(r),m)
            pos = (r[:,None],cols)
            D = unit(d[pos])
            V, B, C = v[pos], b[pos], c[r].double()
            dc0, slope, y0 = explicit(D, V, B, C)
            y, w, z = fit(D, V, B)
            drift = torch.maximum(drift, (y - y0).abs().amax())
            if m < 16:
                beta = w[:, :-1].float()
                recon = torch.cat([beta.double(), -beta.double().sum(1, keepdim=True)], 1)
                constant = (C - (recon * z).sum(1)).float()
                sh = design(D, 3) / D.new_tensor([1.] * 3 + [3.] * 5 + [6.] * 7)
                encoded = sh.transpose(1, 2) @ recon
                err = bound(constant.double() - dc0, encoded - slope)
                good = (err <= .98 * EPS) & torch.isfinite(err)
                dc[r[good]] = constant[good]
                cert = torch.maximum(cert, err.masked_fill(~good, 0.).amax())
                pieces.append((r[good], beta[good]))
                bad = ~good
            else:
                bad = torch.ones(len(r), dtype=torch.bool, device=v.device)
            rr = r[bad]
            if len(rr):
                literal[rr] = 1
                dc[rr] = dc0[bad].float()
                fp = slope[bad].float()
                pieces.append((rr, fp))
                err = bound(dc[rr].double() - dc0[bad], fp.double() - slope[bad])
                cert = torch.maximum(cert, err.amax())
    need(float(drift) < 1.e-7 and float(cert) <= EPS, "SH3 accuracy")
    codes = mask.cpu().numpy().astype("<u4")
    flags = literal.cpu().numpy()
    offsets = slots(codes, flags, n)
    values = np.empty((int(offsets[-1]), 3), dtype="<f4")
    for r, chunk in pieces:
        start = offsets[r.cpu().numpy()].astype(np.int64)
        values[start[:, None] + np.arange(chunk.shape[1])[None]] = chunk.cpu().numpy()
    pack = codes, flags, offsets, dc.cpu().numpy(), values
    return pack, dict(primal_dual=float(drift), bound=float(cert), literals=int(flags.sum()),
                      payload=sum(x.nbytes for x in pack))


def allow20(fn):
    """Only change the view-count gate in the verified upstream functions."""
    import inspect
    code = inspect.getsource(fn)
    gate = "N in (3, 5, 10)"
    need(code.count(gate)==1 and fn.__name__ in ('check_front','_inputs'),'view gate changed')
    scope = {}
    exec(compile(code.replace(gate,"N in (3, 5, 10, 20)"),fn.__code__.co_filename,'exec'),fn.__globals__,scope)
    return scope[fn.__name__]


def advance20(groups, b):
    import torch
    pred = torch.zeros_like(b,memory_format=torch.contiguous_format)
    x,z = b.reshape(-1,3),pred.view(-1,3)
    for idx,h in groups:
        for i in range(0,len(idx),65536):
            sl = slice(i,i+65536)
            z[idx[sl]] = torch.bmm(h[sl],x[idx[sl]])
    return pred


def appearance(C,A,w,trip,M,d,request,budget):
    """R177 appearance.build, using local 0..19 slots instead of the DTU [22,25,28] prefix."""
    ids = list(IDS)
    need(len(w['K'])==len(ids) and request['config']['scene'] in SCENES,'TNT cameras')
    geo = A.geometry(C,M)
    xyz = geo['xyz']
    need(len(xyz)==N*504*672,'native density')
    c0 = C.k.T(w['rgb']).reshape(-1,3)/255.
    need(C.torch.equal(c0,M['base'][3]),'base color')
    start = A.now(xyz.device)
    obs,op,centers,rows = A.assemble(C,w,trip,M,ids,int(budget*(1<<30)))
    dirs = A.directions(xyz,centers)
    begin = A.now(xyz.device)
    need(len(obs)==2*N and len(centers)==N and len(rows['pairs'])==2*N,'color rows')
    with patch.object(A,'advance',advance20):
        c,v,b,f,diag = A.solve(obs,c0,dirs,op,block=4096)
    del obs,op
    fit = A.now(xyz.device)
    C.torch.cuda.empty_cache()
    payload,proof = pack20(A.S,dirs,v,b,c)
    proof['support_bits'] = 32
    proof['support_histogram'] = diag['m']
    need(len(diag['m'])==N+1 and sum(diag['m'])==len(xyz),'support histogram')
    del dirs
    stamp = A.save(C,d,geo,payload,centers,ids,request)
    restored,reader,meta = A.restore(C,d,stamp,xyz.device)
    need(all(C.torch.equal(restored[k],x) for k,x in geo.items()) and meta['camera_ids']==ids,'field integrity')
    t = A.now(xyz.device)
    errors = []
    for slot,eye in enumerate(centers):
        value = reader.color(eye)
        gap = (value-c-f[:,slot]).abs().masked_fill(~(v[:,slot]>0)[:,None],0).amax()
        errors.append(float(gap))
    need(max(errors)<.0005,'training/deployment mismatch')
    del c,v,b,f,payload
    measured = A.now(xyz.device)
    results = A.direct_mesh(C,d,stamp,restored,reader,w,ids)
    finish = A.now(xyz.device)
    info = dict(field_sha=stamp,digest=meta['geometry'],model_bytes=sum((d/p).stat().st_size
                for p in ('angles.bin','field.json','geometry.npz')),angular=proof,
                angular_cache=reader.workspace,rows=rows,fit=diag,source_recovery_error=errors,
                times=dict(operators=begin-start,fit=fit-begin,save_restore=t-fit,check=measured-t,
                           mesh=finish-measured),mesh=results)
    C.R.put(d/'verification.json',info)
    return info


def world_mesh(C,d,proof,gauge):
    import open3d as o
    src = proof['mesh']['all']
    C.R.match(d/'surface_all.ply',src['sha'])
    obj = o.io.read_triangle_mesh(str(d/'surface_all.ply'))
    x,f = np.asarray(obj.vertices),np.asarray(obj.triangles)
    need(len(x)==src['vertices'] and len(f)==src['faces'] and np.isfinite(x).all(),'native mesh')
    scale,origin = gauge['scale'],np.asarray(gauge['origin'])
    world = x*scale+origin
    dst = d/'surface_world.ply'
    output = C.k.write_mesh(dst,[(world,f)])
    check = o.io.read_triangle_mesh(str(dst))
    need(np.array_equal(np.asarray(check.triangles),f) and np.array_equal(np.asarray(check.vertices),world),
         'world mesh readback')
    error = float(abs((np.asarray(check.vertices)-origin)/scale-x).max())
    need(error<1.e-8,'coordinate round trip')
    return dict(output,solver_mesh=src['sha'],roundtrip_max=error,coordinates='original input COLMAP',sources=N)

def geometry_report(K,E,gauge):
    """Source cameras only. In-frame support is a geometric proxy, not verified visibility."""
    c = np.array(gauge['camera_centers_solver'])
    r = E[:,:3,:3]
    axes = r[:,2,:]
    unit_c = c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1.e-12)
    angle = lambda a:np.rad2deg(np.arccos(np.clip(a@a.T,-1.,1.)))
    around = angle(unit_c)
    look = angle(axes)
    _,s,v = np.linalg.svd(c-c.mean(0),full_matrices=False)
    uv = c@v[:2].T
    az = np.rad2deg(np.arctan2(uv[:,1],uv[:,0]))%360
    order = np.argsort(az)
    gaps = np.diff(np.r_[az[order],az[order[0]]+360])
    fractions = np.zeros((N,N))
    y,x = np.mgrid[:18,:24]
    grid = np.stack(((x+.5)*W/24-.5,(y+.5)*H/18-.5,np.ones_like(x)),axis=-1).reshape(-1,3)
    for i in IDS:
        rays = grid@np.linalg.inv(K[i]).T@r[i]
        xyz = c[i]+float(E[i,2,3])*rays
        for j in IDS:
            p = (xyz-c[j])@(K[j]@r[j]).T
            u,w,z = p.T
            ok = (z>.0)&(u>=-.5*z)&(u<(W-.5)*z)&(w>=-.5*z)&(w<(H-.5)*z)
            fractions[i,j] = float(ok.mean())
    allowed = (look<90.)&(around<90.)&(np.minimum(fractions,fractions.T)>0.)
    np.fill_diagonal(allowed,False)
    status = dict(projected_azimuth_deg=az.tolist(),azimuth_order=order.tolist(),cyclic_gaps_deg=gaps.tolist(),
                  max_gap_deg=float(gaps.max()),pca_singular_values=s.tolist(),focus_z=E[:,2,3].tolist(),
                  center_angle_deg=around.tolist(),look_angle_deg=look.tolist(),directed_frustum=fractions.tolist(),
                  test='24x18 rays at source focus depth projected into peer; no geometry or occlusion tests',
                  edge_rule='both angular separations below 90 degrees, positive mutual in-frame fraction',
                  allowed=allowed.tolist(),hemisphere_ok=bool(gaps.max()<180. and (E[:,2,3]>0.).all()))
    return status


def bind_ring(trip,receipt,strategy,report):
    K,E,_,_ = trip
    meta = geometry_report(K,E,receipt['gauge'])
    report('camera_geometry',meta)
    need(meta['hemisphere_ok'],'source set does not surround optical focus, see camera_geometry.json')
    allowed = np.asarray(meta['allowed'])
    d = np.asarray(receipt['selection']['center_distances'])
    if strategy=='nearest-cycle':
        tour = cycle(np.where(allowed,d,np.inf))
        need(all(allowed[i,j] for i,j in zip(tour,tour[1:]+tour[:1])),
             'no mutually supported ring, see camera_geometry.json')
        chosen = {i:sorted([tour[k-1],tour[(k+1)%N]],key=lambda j:(d[i,j],j)) for k,i in enumerate(tour)}
        sequence = list(zip(tour,tour[1:]+tour[:1]))
        receipt['selection']['tour'] = list(tour)
    else:
        chosen = {i:sorted((j for j in IDS if allowed[i,j]),key=lambda j:(d[i,j],j))[:2] for i in IDS}
        need(all(len(v)==2 for v in chosen.values()),'insufficient mutually supported neighbours')
        sequence = [(i,j) for i,keys in chosen.items() for j in keys]
    cams = receipt['cameras']
    for i in IDS:
        cams[i].update(neighbors=chosen[i],neighbor_names=[cams[j]['name'] for j in chosen[i]])
    rows = [dict(i=i,j=j,first=cams[i]['name'],second=cams[j]['name'],
                 distance_solver=float(d[i,j]),distance_world=float(d[i,j]*receipt['gauge']['scale']),
                 center_deg=meta['center_angle_deg'][i][j],axes_deg=meta['look_angle_deg'][i][j],
                 forward=meta['directed_frustum'][i][j],reverse=meta['directed_frustum'][j][i],
                 closing=bool(strategy=='nearest-cycle' and k==N-1)) for k,(i,j) in enumerate(sequence)]
    receipt['selection'].update(chosen={str(i):chosen[i] for i in IDS},edges=rows)
    return chosen


def run(C,J,d,a,trip,receipt,chosen,event):
    import r177_front as F
    import r177_motion as M
    import r177_optics as O
    import r177_appearance as A
    R = C.R
    for name,pin in J.PINS.items():
        R.match(safe(C.J,Path(sys.modules[name].__file__)),pin)
    g = graph(F,trip,receipt,chosen)
    n = g['scan']
    cfg = dict(dataset=receipt['dataset'],scene=g['scene'],scan=n,N=N,sources=N,strategy=a.strategy,
               variant=a.strategy,steps=60*N,branch='sparse',third=False,optics='Pile',fresh=True,
               seed=601,size=[504,672],windows=[7,5],fraction=.70,fit=[48,24],slot_names=g['names'])
    version = dict(release181=C.release181,driver=sha(HERE),versions=J.PINS,source_grid='TNT twenty ordered slots')
    R.put(d/'manifest.json',dict(config=cfg,release=version,args=vars(a),input=g['source_receipt']))
    R.put(d/'graph.json',g)
    event('graph',g['counts'])
    need(N<=31 and N*504*672*N<2**31 and 15*N*504*672<2**32,'view or payload index')
    allow20(M.check_front)
    allow20(O._inputs)
    snap = ('sensors.csv','intrinsics.json','matches.csv','front189.json',
            'motion.json','observations.json','targets.npz','solver_inputs.npz','request.json')
    old = None
    if a.resume:
        old = safe(C.J,Path(a.resume))
        need(old.parent == d.parent and old != d and old.name.startswith('attempt-'),'resume scene')
        ck = R.read(safe(old,old/'checkpoint189.json'))
        need(ck['graph']==F.V.signature(g) and ck['input']==g['source_receipt']
             and set(ck['files'])==set(snap),'resume graph or inputs')
        request = R.read(safe(old,old/'request.json'),ck['files']['request.json'])
        need(request['config']==cfg and request['release']==json.loads(json.dumps(version)) and
             request['engine']==C.A.PIN and request['upstream']==C.P and request['graph']==ck['graph']
             and request['input']==ck['input'],'resume provenance')
        for name in snap:
            R.match(safe(old,old/name),ck['files'][name])
            os.link(old/name,d/name)
        motion = R.read(d/'motion.json',request['motion'])
        obs = R.read(d/'observations.json',request['observations'])
        data = C.load(d/'targets.npz')
        raw = C.load(d/'solver_inputs.npz')
        w = {key:raw[key] for key in ('K','E','rgb','ids','z','center')}
        front = request['front']
        need(all(C.k.rawsha(v)==front[k] for k,v in w.items()) and
             all(C.k.rawsha(raw[k])==obs[k] for k in ('mass','mean')),'resume components')
        C.k.reset39()
        C.k.precise()
        cache = dict(zmm=C.T(data['z'])*1000.,n=n,mass=C.T(raw['mass']),mean=C.T(raw['mean']),
                     ori=C.torch.where(C.T(data['mask'],C.torch.bool),C.T(data['target']),0.))
        event('resumed_geometry',dict(parent=str(old),sha=R.sha(old/'checkpoint189.json')))
    else:
        model,api,_ = C.k.setup()
        net = C.k.getnet()
        C.k.reset39()
        C.k.precise()
        event('weights')
        w,summary = estimate(C,F,d,trip,g,model,api,net,event)
        event('front',dict(anchors=int(summary['anchors'])))
        del model,net
        gc.collect()
        C.torch.cuda.empty_cache()
    with patch.object(M,'ORDER',IDS),patch.object(O,'ORDER',IDS), \
         patch.object(M,'check_front',allow20(M.check_front)),patch.object(O,'_inputs',allow20(O._inputs)):
        if old is None:
            u,motion = M.motion(C,n,w,steps=cfg['steps'])
            need(motion['source']==list(IDS) and motion['parameters']==N*3*16*21
                 and motion['steps']==cfg['steps'] and motion['per_source']==60
                 and [row['view'] for row in motion['trace'][:N]]==list(IDS),'motion coverage')
            R.put(d/'motion.json',motion)
            event('motion',dict(steps=motion['steps'],control=motion['parameters']))
            data,cache,obs = M.prep(C,n,w,trip,u,g,branch='sparse')
            need(obs['source']==list(IDS) and obs['measured']>0,'measurements')
            R.put(d/'observations.json',obs)
            event('measure_and_solve',dict(measured=obs['measured'],direct=obs['direct']))
            C.save(d/'targets.npz',**data)
            # Keep solver input and both propagated sufficient statistics for exact restart audits.
            C.save(d/'solver_inputs.npz',K=w['K'],E=w['E'],rgb=w['rgb'],ids=w['ids'],z=w['z'],
                   center=w['center'],moved=u['z'],mass=C.k.arr(cache['mass']),mean=C.k.arr(cache['mean']))
            front = {k:C.k.rawsha(v) for k,v in w.items()}
            request = dict(config=cfg,parents={},front=front,graph=F.V.signature(g),input=g['source_receipt'],
                           gauge=receipt['gauge'],observations=R.sha(d/'observations.json'),motion=R.sha(d/'motion.json'),
                           release=version,engine=C.A.PIN,upstream=C.P,weights=C.k.base.FILES,raft=C.k.SHA)
            R.put(d/'request.json',request)
        R.put(d/'checkpoint189.json',dict(graph=F.V.signature(g),input=g['source_receipt'],
                     files={f:R.sha(d/f) for f in snap}))
        event('checkpoint',R.sha(d/'checkpoint189.json'))
        C.torch.cuda.empty_cache()
        if old is not None and (old/'optical189.json').is_file():
            record = R.read(safe(old,old/'optical189.json'))
            need(record['checkpoint']==R.sha(d/'checkpoint189.json'),'optical checkpoint')
            st = safe(old,old/'extinction189.npz')
            R.match(st,record['state'])
            info = R.read(safe(old,old/'optics.json'),record['info'])
            saved = C.load(st)
            H = C.F.build(w,C.T(data['z']))
            field = C.F.make(H,C.T(saved['reference']),C.T(saved['a']),H[3])
            need(C.F.digest(H[:3])==info['rate']['geom'] and O._raw(C,field['a'])==info['hash']
                 and O._raw(C,field['reference'])==info['frequency']['fingerprint'],'optical identity')
            os.link(st,d/'extinction189.npz')
            event('resumed_optics',record)
        else:
            field,info = O.solve(C,w,data,cache,d/'calibration',ids=list(IDS),event=event,
                                 cuda_cache_gib=a.device_gib,host_cache_gib=a.host_gib)
            C.save(d/'extinction189.npz',a=C.k.arr(field['a']),reference=C.k.arr(field['reference']))
    R.put(d/'optics.json',info)
    R.put(d/'optical189.json',dict(checkpoint=R.sha(d/'checkpoint189.json'),
                                  state=R.sha(d/'extinction189.npz'),info=R.sha(d/'optics.json')))
    event('optics',R.sha(d/'optical189.json'))
    C.cache.clear()
    del cache,data
    C.torch.cuda.empty_cache()
    fd = d/'Pile'
    with C.torch.no_grad():
        proof = appearance(C,A,w,trip,field,fd,request,a.device_gib)
    event('appearance_mesh')
    count = N*504*672
    need(info['points']==count and info['source']==list(IDS) and proof['fit']['steps']==24
         and proof['fit']['cameras']==list(IDS),'solver scope')
    meta = R.read(fd/'field.json',proof['field_sha'])
    need(meta['count']==count and meta['camera_ids']==list(IDS) and meta['degree']==3,'source table')
    blocks = proof['mesh']['sources']
    need([s['camera'] for s in blocks]==list(IDS) and
         all(proof['mesh']['all'][k]==sum(s[k] for s in blocks)>0 for k in ('vertices','faces')),'all-source mesh')
    depth = C.load(fd/'median.npz')
    need(depth['z'].shape==(N,504,672) and np.isfinite(depth['z']).all() and
         all(np.array_equal(depth[k],w[k]) for k in ('K','E')),'median grid')
    need(proof['angular']['bound']<=1.e-5 and proof['field_sha']==proof['mesh']['field'],'field identity')
    world = world_mesh(C,fd,proof,receipt['gauge'])
    R.put(fd/'world.json',world)
    for row in receipt['cameras']:
        R.match(Path(row['file']),row['sha256'])
    R.match(Path(receipt['input']),receipt['input_sha256'])
    event('verified',dict(count=count,field=proof['field_sha'],world=world))
    return dict(config=cfg,release=version,engine=C.A.PIN,front=front,motion=motion,proof=proof,
                parents=({'resume':str(old)} if old is not None else {}),points=count,world=world,input=g['source_receipt'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('--strategy',choices=('nearest-cycle','nearest'),default='nearest-cycle')
    p.add_argument('--device-gib',type=float,default=16.)
    p.add_argument('--host-gib',type=float,default=60.)
    p.add_argument('--resume',help='prior attempt with a complete checkpoint189.json; always creates a new attempt')
    p.add_argument('--audit',action='store_true',help='only read source files and record camera geometry')
    a = p.parse_args()
    need(not (a.audit and a.resume),'choose audit or resume')
    need(0<=a.device_gib<=32 and 0<=a.host_gib<=128,'cache budgets')
    root = safe(ROOT,Path(os.environ['R']))
    need(__debug__ and Path(os.environ['V'])==ROOT and root==ROOT/'final-31184330' and safe(root,HERE)==HERE,
         'workspace')
    manifest = safe(root,Path(a.input))
    if manifest.is_dir():
        manifest = safe(root,manifest/'input.json')
    scene = json.loads(manifest.read_bytes())['scene']
    need(scene in SCENES,'scene')
    start = time.monotonic()
    d = safe(root,root/'out'/('R189-audit' if a.audit else 'R189')/scene/f'attempt-{time.time_ns()}')
    d.mkdir(parents=True,exist_ok=False)
    print('ATTEMPT189',d,flush=True)
    with (d/'events.jsonl').open('x') as log:
        cuda = None
        def event(name,detail=None):
            entry = dict(stage=name,elapsed=time.monotonic()-start,utc_ns=time.time_ns(),
                         rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,detail=detail)
            if cuda is not None:
                cuda.synchronize()
                entry.update(allocated=cuda.memory_allocated(),reserved=cuda.memory_reserved())
            print(json.dumps(entry,allow_nan=False),file=log,flush=True)
            print('STAGE189',name,round(entry['elapsed'],3),detail,flush=True)
        def report(name,value):
            with (d/(name+'.json')).open('x') as f:
                json.dump(value,f,sort_keys=True,allow_nan=False,indent=2)
                f.flush()
                os.fsync(f.fileno())
        try:
            event('start',scene)
            trip,receipt,_ = read_input(root,manifest,a.strategy)
            need(scene==receipt['scene'] and sha(manifest)==receipt['input_sha256'],'identity change')
            chosen = bind_ring(trip,receipt,a.strategy,report)
            report('inputs',receipt)
            event('input',dict(ordered=receipt['selection']['tour'],gauge=receipt['gauge']['scale']))
            if a.audit:
                print('AUDITED189',scene,sha(d/'inputs.json'),flush=True)
                return
            import joint39 as J
            safe(root,Path(J.__file__))
            C = J.engine()
            need(C.J==root,'engine root')
            cuda = C.torch.cuda
            cuda.reset_peak_memory_stats()
            event('setup')
            result = run(C,J,d,a,trip,receipt,chosen,event)
            event('finish')
        except BaseException:
            with (d/'failure.log').open('x') as f:
                traceback.print_exc(file=f)
            raise
    files = {x.relative_to(d).as_posix():C.R.sha(x) for x in sorted(d.rglob('*')) if x.is_file()}
    peaks = dict(allocated=cuda.max_memory_allocated(),reserved=cuda.max_memory_reserved(),
                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    result.update(peaks=peaks,files=files,seconds=time.monotonic()-start,device=cuda.get_device_name())
    C.R.put(d/'complete.json',result)
    print('DONE189',scene,d,C.R.sha(d/'complete.json'),result['seconds'],peaks,flush=True)


if __name__=='__main__':
    main()
