"""Tanks and Temples: five full source charts, Pile and native all-camera mesh.

Use the same A100 environment as joint39.py. No target access or scoring.
python -Bu "$R/r185_pile.py" "$R/tnt5/Truck/input.json"
The five source slots are 0..4. Camera names retain their original one-based
frame numbers. Each slot chooses its two nearest other camera centers, even
for a weak baseline. FOV and angular warnings are recorded, never used for
selection. This differs from the cycle / overlap policy used for R182.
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
COUNTS = {"Truck": 251, "Caterpillar": 383, "Barn": 410, "Ignatius": 263}
N = 5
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


def neighbors(gauge,strategy):
    """Nearest centers, deterministic tie break by source index. No cross-view filtering."""
    need(strategy=='nearest','R185 uses nearest only')
    centers = np.asarray(gauge['camera_centers_solver'])
    d = np.linalg.norm(centers[:,None]-centers[None],axis=2)
    need(d.shape==(N,N) and d[np.triu_indices(N,1)].min()>1.e-6,'identical camera centers')
    rows = {i:sorted((j for j in IDS if j!=i),key=lambda j:(d[i,j],j))[:2] for i in IDS}
    return rows,dict(strategy=strategy,center_distances=d.tolist(),tour=None,
                     chosen={str(i):r for i,r in rows.items()})


def frame_order(info):
    scene = info['scene']
    need(scene in SCENES and info['n_all']==COUNTS[scene] and len(info['photos'])==N,
         'expected five source photographs and full sequence count')
    step = COUNTS[scene]//(N-1)
    frames = [i*step for i in IDS]
    for i,p in zip(frames,info['photos']):
        name = f'{i+1:06d}.jpg'
        need(p['name']==name and p['file']=='images/'+name,('wrong source frame',name))
    return frames


def read_input(root,manifest,strategy):
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    data = safe(root,manifest).read_bytes()
    info = json.loads(data)
    scene = info['scene']
    frames = frame_order(info)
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
        cams.append(dict(slot=i,frame_index=frames[i],frame_number=frames[i]+1,name=p['name'],file=str(path),sha256=pin,width=w,height=h,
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
                   selection=selection,gauge=gauge,n_all=info['n_all'],frame_indices=frames)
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
    C.R.put(d/'front185.json',dict(summary=summary,per_camera=sources,depth_comparisons=delta,
                                    schedule=F.V.signature(g),da3_calls=len(rows)))
    return w,summary


def appearance(C,A,w,trip,M,d,request,budget):
    """R177 appearance.build, using local 0..4 slots instead of the DTU [22,25,28] prefix."""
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
    c,v,b,f,diag = A.solve(obs,c0,dirs,op)
    del obs,op
    fit = A.now(xyz.device)
    payload,proof = A.S.pack(dirs,v,b,c)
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


def graph_audit(trip,receipt,chosen,report):
    """Describe cross-camera support without looking at any reference surfaces."""
    K,E,_,_ = trip
    meta = geometry_report(K,E,receipt['gauge'])
    report('camera_geometry',meta)
    cams = receipt['cameras']
    d = np.asarray(receipt['selection']['center_distances'])
    edges = []
    for i in IDS:
        need(len(chosen[i])==len(set(chosen[i]))==2 and i not in chosen[i], 'directed degree')
        for j in chosen[i]:
            f = meta['directed_frustum'][i][j]
            b = meta['directed_frustum'][j][i]
            warnings = []
            if not meta['allowed'][i][j]:
                warnings.append('fails_R182_angle_or_frustum_rule')
            if min(f,b)<.1:
                warnings.append('little_focus_plane_overlap')
            edges.append(dict(i=i,j=j,first=cams[i]['name'],second=cams[j]['name'],
                         distance_solver=float(d[i,j]),distance_world=float(d[i,j]*receipt['gauge']['scale']),
                         center_deg=meta['center_angle_deg'][i][j],axes_deg=meta['look_angle_deg'][i][j],
                         forward=f,reverse=b,overlap=min(f,b),warnings=warnings))
    directed = {(q['i'],q['j']) for q in edges}
    closure = directed | {(j,i) for i,j in directed}
    todo = set(IDS)
    components = []
    while todo:
        seen = {min(todo)}
        while True:
            linked = seen | {j for i,j in closure if i in seen}
            if linked==seen:
                break
            seen = linked
        components.append(sorted(seen))
        todo -= seen
    quality = dict(strategy='nearest',policy='Two nearest source centers with index tie-break. '
                   'R182 cycle and ORB overlap fallback disabled. No fixed reverse-edge budget.',
                   components=components,directed=len(directed),closed=len(closure),
                   incoming=[sum(j==k for _,j in directed) for k in IDS],
                   warning_edges=sum(bool(q['warnings']) for q in edges),
                   both_weak=[i for i in IDS if all(q['warnings'] for q in edges if q['i']==i)],
                   edges=edges)
    receipt['selection'].update(quality)
    report('graph_quality',quality)
    print('GRAPH185',receipt['scene'],quality['directed'],quality['closed'],
          'weak',quality['both_weak'],'components',components,flush=True)
    need(len(components)==1 and len(directed)==2*N,('disconnected or incomplete graph',components))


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
    version = dict(release181=C.release181,driver=sha(HERE),versions=J.PINS,source_grid='TNT five ordered slots')
    R.put(d/'manifest.json',dict(config=cfg,release=version,args=vars(a),input=g['source_receipt']))
    R.put(d/'graph.json',g)
    event('graph',g['counts'])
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
    with patch.object(M,'ORDER',IDS),patch.object(O,'ORDER',IDS):
        u,motion = M.motion(C,n,w,steps=cfg['steps'])
        need(motion['source']==list(IDS) and motion['parameters']==N*3*16*21 and motion['steps']==60*N,'motion coverage')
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
        event('checkpoint')
        C.torch.cuda.empty_cache()
        field,info = O.solve(C,w,data,cache,d/'calibration',ids=list(IDS),event=event,
                             cuda_cache_gib=a.device_gib,host_cache_gib=a.host_gib)
    R.put(d/'optics.json',info)
    event('optics')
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
                parents={},points=count,world=world,input=g['source_receipt'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('--strategy',choices=('nearest',),default='nearest')
    p.add_argument('--device-gib',type=float,default=16.)
    p.add_argument('--host-gib',type=float,default=40.)
    p.add_argument('--audit',action='store_true',help='only read source files and record camera geometry')
    a = p.parse_args()
    need(0<=a.device_gib<=32 and 0<=a.host_gib<=60,'cache budgets')
    root = safe(ROOT,Path(os.environ['R']))
    need(__debug__ and Path(os.environ['V'])==ROOT and root==ROOT/'final-31184330' and safe(root,HERE)==HERE,
         'workspace')
    manifest = safe(root,Path(a.input))
    if manifest.is_dir():
        manifest = safe(root,manifest/'input.json')
    scene = json.loads(manifest.read_bytes())['scene']
    need(scene in SCENES and manifest==root/'tnt5'/scene/'input.json','scene or input path')
    start = time.monotonic()
    d = safe(root,root/'out'/('R185-Pile-audit' if a.audit else 'R185-Pile')/scene/f'attempt-{time.time_ns()}')
    d.mkdir(parents=True,exist_ok=False)
    print('ATTEMPT185',d,flush=True)
    with (d/'events.jsonl').open('x') as log:
        cuda = None
        def event(name,detail=None):
            entry = dict(stage=name,elapsed=time.monotonic()-start,utc_ns=time.time_ns(),
                         rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,detail=detail)
            if cuda is not None:
                cuda.synchronize()
                entry.update(allocated=cuda.memory_allocated(),reserved=cuda.memory_reserved())
            print(json.dumps(entry,allow_nan=False),file=log,flush=True)
            print('STAGE185',name,round(entry['elapsed'],3),detail,flush=True)
        def report(name,value):
            with (d/(name+'.json')).open('x') as f:
                json.dump(value,f,sort_keys=True,allow_nan=False,indent=2)
                f.flush()
                os.fsync(f.fileno())
        try:
            event('start',scene)
            trip,receipt,chosen = read_input(root,manifest,a.strategy)
            need(scene==receipt['scene'] and sha(manifest)==receipt['input_sha256'],'identity change')
            graph_audit(trip,receipt,chosen,report)
            report('inputs',receipt)
            event('input',dict(frames=receipt['frame_indices'],gauge=receipt['gauge']['scale']))
            if a.audit:
                print('AUDITED185',scene,sha(d/'inputs.json'),flush=True)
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
    print('DONE185',scene,d,C.R.sha(d/'complete.json'),result['seconds'],peaks,flush=True)


if __name__=='__main__':
    main()
