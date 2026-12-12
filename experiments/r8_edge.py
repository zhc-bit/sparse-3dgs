"""Input ray replay, including order-only and double precision tests. No recommit."""
import numpy as np
from pathlib import Path
from . import real_anchor_surface as io
from .r7_mesh import folder,scoped,IDS
from .r8_chart import chart
from .r8_recheck import tri,cast
def rscene(X,T):
    import open3d as o
    m=o.geometry.TriangleMesh(o.utility.Vector3dVector(np.ascontiguousarray(X,dtype='f8')),o.utility.Vector3iVector(np.ascontiguousarray(T,dtype='i4')))
    s=o.t.geometry.RaycastingScene(nthreads=2)
    s.add_triangles(o.t.geometry.TriangleMesh.from_legacy(m))
    return s
def solve(v,ray):
    # o+t*d=a+u*(b-a)+v*(c-a)
    a,b,c=v
    R=ray.astype('f8')
    A=np.stack([np.tile(b-a,(len(R),1)),np.tile(c-a,(len(R),1)),-R[:,3:]],axis=-1)
    u,w,t=np.linalg.solve(A,(R[:,:3]-a)[:,:,None]).squeeze(-1).T
    return np.c_[1-u-w,u,w].min(1),1000*t
def run(n,k):
    root=folder('R8');key=f'scan{n}';b=root/'8D1'/key;S=io.read(b/'sealed.json')
    bank=S['bank'];assert bank==io.read(root/'6F8D1/frozen.json')[key]
    with np.load(b/(k+'-replay.npz')) as r:
        ii,=np.flatnonzero(~np.isfinite(r['target']))
        idx=int(r['idx'][ii]);face=int(r['source_f'][ii])
    c,p=divmod(idx,512**2);y,x=divmod(p,512)
    v=chart(n,IDS[c],512)
    eps=np.array([1.e-4,1.e-3,1.e-2,.1,.25])
    delta=np.asarray([[0.,0.]]+[[i*e,j*e] for e in eps for i in [-1,0,1] for j in [-1,0,1] if i or j])
    uv=delta+[x,y]
    ray=io.raw_rays(v,uv)
    m,o=tri(bank['overlay'])
    X,F=np.asarray(m.vertices),np.asarray(m.triangles)
    f=X[F[face]]
    orig,ids=cast(o,ray);del o
    vertices=f.copy()
    margin,z=solve(f,ray)
    margin32,z32=solve(f.astype('f4').astype('f8'),ray)
    local=np.array([[0,1,2]],'i4')
    dist={'original':orig,'isolated':cast(rscene(f,local),ray)[0]}
    for mode,order in [('reversed',F[::-1]),('even_odd',np.r_[F[::2],F[1::2]])]:
        ss=rscene(X,order);dist[mode]=cast(ss,ray)[0];del ss
    post,ps=tri(bank[k]);dist['actual']=cast(ps,ray)[0];del post,ps
    ok={k:(np.abs(a-z)<.1) for k,a in dist.items()}
    report=dict(scan=n,tag=k,face=face,idx=idx,camera=IDS[c],xy=[x,y],
       min_bary64=float(margin[0]),min_bary32=float(margin32[0]),predicted=float(z[0]),
       max_vertex_change_m=float(np.abs(vertices-vertices.astype('f4')).max()),
       first={k:float(a[0]) if np.isfinite(a[0]) else None for k,a in dist.items()},
       support={k:[int(g[0])]+g[1:].reshape(-1,8).sum(1).tolist() for k,g in ok.items()},
       scales=eps.tolist(),source=io.sha(b/(k+'-replay.npz')),code=io.sha(Path(__file__)))
    d=root/'8D1'/'edges'
    if (d/(k+'.json')).exists():raise FileExistsError(k)
    io.npz_atomic(d/(k+'.npz'),ray=ray,delta=delta,vertices=f,margin=margin,margin32=margin32,z=z,**dist)
    io.put(d/(k+'.json'),report)
    print(n,IDS[c],x,y,'margins',margin[0],margin32[0],report['first'],report['support'],flush=True)
if __name__=='__main__':
    run(24,'ov_union')
    run(40,'ov_closure')

