"""V100 replay of frozen all-source PLY meshes on the R178 held cameras.

Same environment as r181_v100.py. Optionally set MESH171 to r171_observe.py.
python -Bu "$R/r181_vmesh.py" GPU SCAN [--arms 3 5 10n 10]
No fitting, geometry modification, media, or Chamfer evaluation.
"""
import argparse
import fcntl
import gc
import os
from pathlib import Path
import sys
import time
import traceback

import r181_v100 as V
from r181_v100 import need, safe, sha

HERE = Path(__file__).absolute()


def read_ply(np, path, part, sources):
    """Read the native Open3D binary layout directly, preserving source order."""
    nv, nf = part['vertices'], part['faces']
    need(0 < nv <= len(sources)*504*672 and 0 < nf <= len(sources)*504*672*2, 'mesh count')
    with path.open('rb') as f:
        head = []
        for _ in range(64):
            line = f.readline(1024).strip().decode('ascii')
            if line == 'end_header':
                break
            if not line.startswith('comment '):
                head.append(line)
        else:
            raise ValueError('invalid PLY')
        need(head[:-1] == ['ply','format binary_little_endian 1.0',f'element vertex {nv}',
                           'property double x','property double y','property double z',f'element face {nf}']
             and head[-1] in ('property list uchar int vertex_indices','property list uchar uint vertex_indices'),
             ('mesh schema',head))
        need(path.stat().st_size == f.tell()+24*nv+13*nf, 'mesh length')
        x = np.fromfile(f,dtype='<f8',count=3*nv).reshape(nv,3)
        faces = np.fromfile(f,dtype=[('n','u1'),('idx','<i4',(3,))],count=nf)
        need(np.isfinite(x).all() and len(faces)==nf and (faces['n']==3).all() and not f.read(1),'mesh payload')
    tri = np.ascontiguousarray(faces['idx'])
    i = j = 0
    for s in sources:
        ni,nj = i+s['vertices'],j+s['faces']
        need(ni>i and nj>j and tri[j:nj].min()>=i and tri[j:nj].max()<ni,'cross-chart triangle')
        i,j = ni,nj
    need((i,j)==(nv,nf),'missing source')
    return x.astype('f4'),tri


def cpu_check(np, X, F, K, E, depth):
    """Independent CPU double-precision Moller-Trumbore on the R171 grid.
    Projected face bounds only accelerate candidate selection. Test in 3D.
    """
    y,x = np.mgrid[12:1200:23,17:1600:23]
    gh,gw = y.shape
    K,E = K.astype('f8'),E.astype('f8')
    rays = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))) @ np.linalg.inv(K).T
    cast = np.full(x.size,np.inf)
    P = X.astype('f8') @ E[:3,:3].T + E[:3,3]
    uv = P @ K.T
    uv = ((uv[:,:2]/np.maximum(uv[:,2:],.001)) - [17.,12.])/23.
    dot = lambda a,b:np.einsum('ij,ij->i',a,b)
    for start in range(0,len(F),131072):
        f = F[start:start+131072]
        f = f[(P[f,2]>.01).all(1)]
        q = uv[f]
        lo = np.maximum(0,np.ceil(q.min(1)-.001).astype('i8'))
        hi = np.minimum([gw-1,gh-1],np.floor(q.max(1)+.001).astype('i8'))
        wh = np.maximum(hi-lo+1,0)
        n = wh[:,0]*wh[:,1]
        sel = np.repeat(np.arange(len(f)),n)
        if not len(sel):
            continue
        offs = np.arange(len(sel))-(np.cumsum(n)-n)[sel]
        cells = (lo[sel,1]+offs//wh[sel,0])*gw + lo[sel,0]+offs%wh[sel,0]
        d = rays[cells]
        a,b,c = P[f[sel]].transpose(1,0,2)
        u,v = b-a,c-a
        p = np.cross(d,v)
        h = np.cross(-a,u)
        det = dot(u,p)
        with np.errstate(divide='ignore',invalid='ignore'):
            s,t,z = dot(-a,p)/det,dot(d,h)/det,dot(v,h)/det
        keep = (det!=0)&(s>=0)&(t>=0)&(s+t<=1)&(z>.01)
        np.minimum.at(cast,cells[keep],z[keep])
    gpu = depth[y,x].ravel()
    both = np.isfinite(cast)&np.isfinite(gpu)
    diff = np.abs(cast[both]-gpu[both])*1000.
    misses = int((np.isfinite(cast)!=np.isfinite(gpu)).sum())
    need(len(diff)>0,'empty CPU test')
    return dict(N=len(cast),hit=len(diff),vis_diff=misses,off_005=misses+int((diff>.05).sum()),
                median=float(np.median(diff)),p99=float(np.percentile(diff,99)),max=float(diff.max()))


def prepare(b):
    root = b.j/'pile'/('port-'+b.D.PORT[:12])/'engine'
    sys.path.insert(0,str(root/'experiments'))
    from experiments import r33_order as O
    art = Path(os.environ['READOUT178'])
    options = [Path(os.environ['MESH171'])] if os.environ.get('MESH171') else []
    options += [art.parent/'r171_observe.py',b.r/'r171_observe.py',root/'experiments/r171_observe.py']
    src = next((x for x in options if (b.j in x.parents or b.r in x.parents) and x.is_file()
                and sha(safe(b.j if b.j in x.parents else b.r,x))==b.D.MESH),None)
    need(src is not None,'set MESH171 to pinned r171_observe.py under J or R')
    b.U = b.D.mesh_api(src,b.t,O)
    b.eng = b.U.engine(safe(b.r,Path.cwd()/'mesh181'))
    try:
        import open3d
        b.checker = 'Open3D '+open3d.__version__
    except (ImportError,OSError):
        b.checker = 'CPU double Moller-Trumbore'
    b.version.update(runtime='V100 frozen all-source native mesh',mesh_script=sha(safe(b.r,HERE)),
                     mesh_kernel=sha(src),ptx=b.eng.sha,device_code=sha(safe(root,Path(O.__file__))),
                     nvrtc_code=sha(safe(root,Path(O.nv.__file__))),checker=b.checker,checks=list(b.D.CHECKS))
    print('CHECKER181',b.checker,flush=True)


def evaluate(b,n,arm,q,ref,bank,held):
    D,t,np,U = b.D,b.t,b.np,b.U
    D.pair(q,ref)
    part = q.mesh['all']
    path = safe(q.f,Path(part['path']))
    need(path.name==('surface_all.ply' if q.s>3 else 'surface.ply') and
         part['sha']==q.stamp['meshes']['all']==sha(path),'all-source mesh required')
    ident = dict(version=b.version,field=q.stamp,mesh=part,held=held,
                 reference=None if ref is None else ref.stamp['complete'],
                 scope='mesh_all, original two-sided faces, axial Z in meters, 1600x1200, no CD')
    token = D.signature(ident)
    out = safe(b.r,b.r/'mesh181'/f'scan{n}-{arm}'/token[:16])
    out.mkdir(parents=True,exist_ok=True)
    lock = safe(out,out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    D.publish(out/'manifest.json',ident)
    print('MESH181',n,arm,out,part['sha'],part['vertices'],part['faces'],flush=True)
    t.cuda.reset_peak_memory_stats()
    x,f = read_ply(np,path,part,q.mesh['sources'])
    X,F = U.T(x),U.T(f,t.int32)
    cpu = None
    checks,records,flat = {},{},[]
    for i,v in enumerate(b.H.TEST):
        dest = safe(out,out/f'cam-{v:02d}.json')
        K,E = bank.camera(n,v)
        camera = dict(scan=n,view=v,K=D.raw(K),E=D.raw(E),token=token)
        if not dest.exists():
            start = D.clock(t)
            pix = D.project(X,U.T(K),U.T(E))
            depth,owner,dup = U.raster(b.eng,pix,F,*D.HW)
            elapsed = D.clock(t)-start
            z = U.arr(depth)
            test = None
            if v in D.CHECKS:
                if b.checker.startswith('Open3D'):
                    if cpu is None:
                        cpu = U.check_image(x,f)
                    test = U.reference(cpu,K,E,depth)
                else:
                    test = cpu_check(np,x,f,K,E,z)
                print('CHECK181',n,arm,v,test,flush=True)
                need(test['median']<.005 and test['off_005']<.005*test['N'],('mesh check',v,test))
            view = bank.read(n,v)
            need(np.array_equal(view.K,K) and np.array_equal(view.E,E),'held camera drift')
            score = b.M.mesh_score(view,z=z)
            data = dict(camera=camera,score=score,seconds=elapsed,check=test,z=D.raw(z),
                        target={k:D.raw(getattr(view,k)) for k in ('valid','depth_mm','fg')},
                        second_layer_02_2mm=int(dup.sum()),peak_allocated=t.cuda.max_memory_allocated())
            D.publish(dest,dict(data=data,sha=D.signature(data)))
            del view,z,depth,pix,owner,dup
        raw = D.read(dest)
        row = raw['data']
        need(raw['sha']==D.signature(row) and row['camera']==camera,'camera checkpoint')
        if v in D.CHECKS:
            test = row['check']
            need(test['median']<.005 and test['off_005']<.005*test['N'],'absent or invalid independent check')
        records[v] = row['score']
        checks[str(v)] = sha(dest)
        for region,m in records[v].items():
            flat.append(dict(scan=n,arm=arm,camera=v,sources=q.s,output='mesh_all',region=region,
                             seconds=row['seconds'],**{k:m[k] for k in b.M.COUNTS+b.M.BASE_METRICS}))
        if i%5==4:
            print('MESH_CAM181',n,arm,i+1,flush=True)
    summary = b.M.summarize(records)
    need(len(checks)==summary['camera_count']==25 and len(flat)==50,'camera coverage')
    D.publish(out/'metrics.csv',D.table(flat))
    D.publish(out/'summary.json',summary)
    need(sha(path)==part['sha'] and sha(q.d/'complete.json')==q.stamp['complete']
         and sha(bank.d/'verified.json')==held['receipt'],'input changed')
    done = dict(token=token,scan=n,arm=arm,sources=q.s,views=25,cameras=checks,mesh=part['sha'],
                files={p:sha(out/p) for p in ('summary.json','manifest.json','metrics.csv')})
    D.publish(out/'complete.json',done)
    print('DONE_MESH181',n,arm,{k:{a:m[a] for a in ('hit1','hit5','miss_rate','L20')}
          for k,m in summary['camera'].items()},'receipt',sha(out/'complete.json'),flush=True)
    lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('gpu',type=int,choices=range(4))
    p.add_argument('scan',type=int,choices=(24,37,40,106))
    p.add_argument('--arms',nargs='+',choices=tuple(V.ARMS),default=list(V.ARMS))
    a = p.parse_args()
    b = V.setup(a)
    with b.t.no_grad():
        prepare(b)
        base,cam = V.load(b,a.scan,'3')
        bank,held = b.D.held(b.j,b.H,a.scan,cam)
        for arm in a.arms:
            q,c = V.load(b,a.scan,arm) if arm!='3' else (base,cam)
            need(c==cam,'camera archive')
            evaluate(b,a.scan,arm,q,base if arm!='3' else None,bank,held)
            gc.collect()
            b.t.cuda.empty_cache()


if __name__=='__main__':
    try:
        main()
    except BaseException:
        if Path.cwd().parent==HERE.parent and Path.cwd().name.startswith('worker'):
            with (Path.cwd()/f'mesh181-failed-{time.time_ns()}.log').open('x') as log:
                traceback.print_exc(file=log)
        raise
