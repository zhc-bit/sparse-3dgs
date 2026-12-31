"""Fixed native ICP + fixed voxel grid diagnostic only, never replace official scores.
cd "$X" && unset PYTHONHOME PYTHONPATH
"$X/env/bin/python" -Bu "$R/r190_score.py" prepare Barn
"$X/env/bin/python" -Bu "$R/r190_score.py" score Barn
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

R = Path('/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330')
X = R/'protocol183'
HERE = Path(__file__).absolute()
TAUS = {'Truck':.005, 'Caterpillar':.005, 'Barn':.010, 'Ignatius':.003}


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def publish(p, data):
    check(p == p.resolve() and R in p.parents and not p.exists(), p)
    q = p.with_name('.%s.%s.tmp'%(p.name, time.time_ns()))
    with q.open('xb') as stream:
        stream.write(data if isinstance(data, bytes) else json.dumps(data, indent=2, allow_nan=False).encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(q), str(p))


def native(s):
    receipts = list((X/'out/R189-Pile'/s).glob('eval-*/receipt.json'))
    check(len(receipts)==1, receipts)
    p = receipts[0]
    upstream = S.code_hashes(X)
    truth = S.truth(base,s)
    row, _, env, _ = S.collect(R,X,s,20,upstream,truth,receipts)
    check(env == dict(python=sys.version, numpy=np.__version__, open3d=getattr(o,'__version__','binary')), env)
    rec = S.load(p)
    mesh = Path(rec['mesh'])
    check(mesh.resolve()==mesh and R in mesh.parents and rec['tau_m']==tau, 'native receipt')
    pin = S.sha(mesh, rec['seal']['mesh_sha256'])
    ref = dict(scene=s,tau_m=tau,mesh=pin,receipt=S.sha(p),upstream=upstream,truth=truth,
               environment=env,official=[row[k] for k in S.PRF])
    return mesh,np.array(rec['original_to_official_colmap']),ref


def cloud(x):
    p = o.geometry.PointCloud()
    p.points = o.utility.Vector3dVector(x)
    return p


def volume(s):
    return o.visualization.read_selection_polygon_volume(str(base/(s+'.json')))


def registration(s,mesh,T,ref):
    if s=='Caterpillar':
        old = list((R/'r186').glob('zones-*/zones.json'))
        check(len(old)==1, old)
        z = S.load(old[0])
        check(z['R189-Pile']['sha']==ref['receipt'] and z['scene']==s and z['threshold_m']==tau
              and z['upstream']==ref['upstream'], 'old registration identity')
        return np.asarray(z['icp']), dict(source=str(old[0]),sha=S.sha(old[0]))
    sys.path.insert(0,str(X/'tnt_eval'))
    import run as A
    check(A.scenes_tau_dict[s]==tau, 'threshold')
    m = o.io.read_triangle_mesh(str(mesh))
    m.remove_unreferenced_vertices()
    p = cloud(np.asarray(m.vertices)@T[:3,:3].T+T[:3,3])
    del m
    gt = o.io.read_point_cloud(str(base/(s+'.ply')))
    vol = volume(s)
    traj = str(base/(s+'_COLMAP_SfM.log'))
    tr = A.trajectory_alignment(str(base/(s+'_mapping_reference.txt')), A.read_trajectory(traj),
                                A.read_trajectory(traj), np.loadtxt(str(base/(s+'_trans.txt'))), s)
    print('NATIVE_ICP',s,len(p.points),len(gt.points),flush=True)
    a = A.registration_vol_ds(p,gt,tr,vol,tau,80*tau,20)
    b = A.registration_vol_ds(p,gt,a.transformation,vol,tau/2,20*tau,20)
    c = A.registration_unif(p,gt,b.transformation,vol,2*tau,20)
    return np.asarray(c.transformation).copy(), dict(source='native ICP',fitness=float(c.fitness))


def prepare(s,mesh,T,ref):
    p = dest/'alignment190.json'
    if not p.exists():
        tic = time.monotonic()
        C,info = registration(s,mesh,T,ref)
        check(C.shape==(4,4) and np.isfinite(C).all() and np.linalg.det(C[:3,:3])>0,'ICP')
        publish(p,dict(ref=ref,icp=C.tolist(),details=info,driver=S.sha(HERE),seconds=time.monotonic()-tic))
    obj = S.load(p)
    check(obj['ref']==ref, 'registration or reference changed')
    print('READY190',s,S.sha(p),obj['details'],flush=True)
    return np.array(obj['icp']),S.sha(p)


def fixed_centroids(pts,origin,step):
    ids = np.floor((pts-origin)/step).astype('i8')
    check(len(ids)>0 and ids.min()>=0 and ids.max()<(1<<20),'grid overflow or empty crop')
    key = (ids[:,0]<<40)+(ids[:,1]<<20)+ids[:,2]
    _,inv,num = np.unique(key,return_inverse=True,return_counts=True)
    return np.stack([np.bincount(inv,weights=v)/num for v in pts.T],1)


def readbits(p,pin,n):
    S.sha(p,pin)
    arr = np.unpackbits(np.fromfile(p,'u1'))
    check(len(arr)==8*((n+7)//8) and not arr[n:].any(), 'mask length/padding')
    return arr[:n].astype(bool)


def evaluate(y,f,k,vol,gt,C,origin,old):
    used = np.zeros(len(y),bool)
    used[f[k]] = True
    p = cloud(y[used])
    p.transform(C)
    pts = np.asarray(vol.crop_point_cloud(p).points).copy()
    if origin is None:
        origin = pts.min(0)-tau/4
    p.points = o.utility.Vector3dVector(fixed_centroids(pts,origin,tau/2))
    del pts
    hit = np.asarray(p.compute_point_cloud_distance(gt)) < tau
    cov = np.asarray(gt.compute_point_cloud_distance(p)) < tau
    P,H = float(hit.mean()),float(cov.mean())
    check(P+H>0 and np.isfinite(P+H),'invalid P/R')
    row = dict(faces=int(k.sum()),vertices=int(used.sum()),samples=len(hit),correct=int(hit.sum()),
               reference=len(cov),covered=int(cov.sum()),P=P,R=H,F1=2*P*H/(P+H))
    for name,other in [('A',old.get('A',cov)),('previous',list(old.values())[-1] if old else cov)]:
        row['lost_'+name] = int((other&~cov).sum())
        row['gained_'+name] = int((~other&cov).sum())
    return row,origin,cov


def report(s,row):
    print('READ190',s,row['name'],'faces',row['faces'],'N',row['samples'],'PRF %',
          *['%.7f'%(100*row[k]) for k in ('P','R','F1')],'delta pp',
          *['%.7f'%v for v in row['delta_A_pp']],'lost/gained',row['lost_A'],row['gained_A'],flush=True)


def score(s,mesh,T,C,align,ref):
    frozen = dest/'frozen.json'
    info = S.load(frozen)
    check(info['mesh']==ref['mesh'] and set(info['items'])==set('BCD'),'frozen masks')
    m = o.io.read_triangle_mesh(str(mesh))
    f = np.asarray(m.triangles).copy()
    y = np.asarray(m.vertices)@T[:3,:3].T+T[:3,3]
    del m
    check(len(f)==info['n'] and len(f)>0 and f.min()>=0 and f.max()<len(y),'native mesh order')
    masks = dict(A=np.ones(len(f),bool))
    for name in 'BCD':
        pin,num = info['items'][name]
        masks[name] = readbits(dest/(name+'.bits'),pin,len(f))
        check(0<num==int(masks[name].sum()),name)
    vol = volume(s)
    gt = o.io.read_point_cloud(str(base/(s+'.ply')))
    gt = vol.crop_point_cloud(gt).voxel_down_sample(tau/2)
    # A deterministic GT order allows compact, resumable per-point transitions.
    q = np.asarray(gt.points)
    order = np.lexsort((q[:,2],q[:,1],q[:,0]))
    gt = cloud(q[order])
    del q,order
    seal = dict(driver=S.sha(HERE),alignment=align,frozen=S.sha(frozen),
                gt=hashlib.sha256(np.asarray(gt.points).tobytes()).hexdigest(),scene=s,tau_m=tau)
    origin,rows,old = None,[],{}
    for name,k in masks.items():
        p = dest/('score190-'+name+'.json')
        cache = dest/('gt190-'+name+'.bits')
        if p.exists():
            data = S.load(p)
            check(data['seal']==seal,'checkpoint drift')
            row,orig = data['row'],np.array(data['origin'])
            check(row['name']==name and (origin is None or np.array_equal(origin,orig)),p)
            origin = orig
            cov = readbits(cache,data['coverage'],len(gt.points))
        else:
            row,origin,cov = evaluate(y,f,k,vol,gt,C,origin,old)
            row['name'] = name
            val = [row[t] for t in ('P','R','F1')]
            a = [rows[0][t] for t in ('P','R','F1')] if rows else val
            row['delta_A_pp'] = [100*(u-v) for u,v in zip(val,a)]
            row['delta_official_A_pp'] = [100*(u-v) for u,v in zip(val,ref['official'])]
            bits = np.packbits(cov).tobytes()
            if not cache.exists():
                publish(cache,bits)
            h = S.sha(cache,hashlib.sha256(bits).hexdigest())
            publish(p,dict(seal=seal,row=row,origin=origin.tolist(),coverage=h))
        check(row['covered']==int(cov.sum()),'coverage')
        rows.append(row)
        old[name] = cov
        report(s,row)
        gc.collect()
    drift = rows[0]['delta_official_A_pp']
    close = max(map(abs,drift))<=.02
    summary = dict(note='Paired diagnostic only, native ICP held fixed, P/R/F1 fractions; changes in pp.',
                   seal=seal,origin=origin.tolist(),step_m=tau/2,official_A=ref['official'],
                   A_drift_pp=drift,A_within_0p02pp=close,rows=rows)
    dst = dest/'summary190.json'
    if not dst.exists():
        publish(dst,summary)
    check(S.load(dst)==summary,'summary drift')
    print('DONE190',s,'A minus R189 in pp',drift,'within 0.02 pp',close,S.sha(dst),flush=True)


def main():
    global S,o,dest,base,tau
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','score'])
    parser.add_argument('scene',choices=list(TAUS))
    args = parser.parse_args()
    s = args.scene
    dest,base,tau = R/'r190'/s, R/'eval/R182'/s, TAUS[s]
    check(HERE.parent==R==Path(os.environ['R'])==R.resolve() and HERE==HERE.resolve()
          and dest.resolve()==dest and base.resolve()==base and X==X.resolve()==Path.cwd(),'workspace')
    dest.mkdir(parents=True,exist_ok=True)
    for k in ('HOME','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR'):
        os.environ[k] = str(dest)
    import fcntl
    sys.path.insert(0,str(R))
    import r189_score as S
    o = S.D.o
    with (dest/'score190.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        mesh,T,ref = native(s)
        C,align = prepare(s,mesh,T,ref)
        if args.mode=='score':
            score(s,mesh,T,C,align,ref)


if __name__=='__main__':
    main()
