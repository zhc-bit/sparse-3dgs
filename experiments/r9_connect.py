"""9B1: direct depth connectivity and component counterfactuals. No withheld inputs."""
import argparse,time
from pathlib import Path
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,folder,write_mesh,scoped,grid_mesh,points
from .r9_direct import readmap,parent9

def fine_grid(v,z,tol):
    # Match r7_mesh.grid_mesh, except the permitted jump value.
    I=np.arange(z.size,dtype=np.int32).reshape(z.shape)
    a,b,c,d=(u.ravel() for u in [I[:-1,:-1],I[:-1,1:],I[1:,:-1],I[1:,1:]])
    Z=z.ravel()
    def dist(u,v):
        return np.where((Z[u]>0)&(Z[v]>0),np.abs(Z[u]-Z[v]),np.inf)
    diag=dist(a,d)<=dist(b,c)
    f=np.concatenate([np.stack(vv,1) for vv in [(a[diag],c[diag],d[diag]),(a[diag],d[diag],b[diag]),
                        (a[~diag],c[~diag],b[~diag]),(b[~diag],c[~diag],d[~diag])]],axis=0)
    depth=Z[f]
    keep=np.isfinite(depth).all(1)&(depth.min(1)>0)&(np.ptp(depth,axis=1)<=tol)
    return compact(points(v,z),f[keep])
def compact(x,f):
    keep=np.zeros(len(x),bool);keep[f]=True
    return x[keep],(np.cumsum(keep,dtype='i4')-1)[f]
def prior9(n,names,stage='9A'):
    b=io.read(folder('R9')/f'6F{stage}/frozen.json')[f'scan{n}']
    ret={}
    for key in names:
        rec=b[key]
        io.verified(scoped(rec['path']),rec['sha'])
        ret[key]=rec
    return ret
def measure_area(blocks):
    n=0;large=0;s=l=0.;v_max=0.
    for x,f in blocks:
        for start in range(0,len(f),200000):
            tri=x[f[start:start+200000]]
            u=tri[:,1]-tri[:,0];v=tri[:,2]-tri[:,0]
            A=np.linalg.norm(np.cross(u,v),axis=1)*5.e5
            edges=np.maximum.reduce([np.linalg.norm(g,axis=1) for g in (u,v,u-v)])*1000.
            n+=len(A);large+=int((edges>20).sum());s+=float(A.sum());l+=float(A[edges>20].sum())
            v_max=max(v_max,float(edges.max(initial=0)))
    return dict(faces=n,large=large,area_mm2=s,large_area_mm2=l,fraction=l/max(s,1.e-12),max_edge=v_max)
def run(n):
    t=time.monotonic();root=folder('R9');k=f'scan{n}';d=root/'9B1'/k
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=parent9(n)
    b.update(prior9(n,['direct','native504','nearest']))
    views=[readmap(n,c) for c in IDS]
    for v in views:
        g=v['g'];a=v['direct']
        v['average']=np.where((a>0)&(g>0),(a+g)*.5,np.where(g>0,g,a))
        v['photo']=np.where(v['strong']&(v['pure']>0),v['pure'],a)
        v['close']=np.where((v['fuse']>0)&(np.abs(v['fuse']-a)<.005),.5*(a+v['fuse']),a)
        x,f=fine_grid(v,a,.006)
        xx,ff=grid_mesh(v,a)
        np.testing.assert_array_equal(f,ff)
        np.testing.assert_array_equal(x,xx)
    stats={}
    for name,fields,tol in [('direct',['direct'],.006),('bridge20',['direct'],.020),('bridge_all',['direct'],np.inf),
            ('average',['average'],.006),('photo',['photo'],.006),('close',['close'],.006),
            ('overlayG',['direct','g'],.006),('overlayP',['direct','pure'],.006)]:
        blocks=[fine_grid(v,v[chan],tol) for chan in fields for v in views]
        stat=measure_area(blocks)
        if name!='direct':b[name]=write_mesh(d/(name+'.ply'),blocks)
        stat['sha']=b[name]['sha'];stats[name]=stat
        print(n,name,stat['faces'],round(stat['area_mm2']),stat['large'],round(stat['fraction'],5),round(stat['max_edge'],3),flush=True)
        del blocks
    io.put(d/'sealed.json',dict(scan=n,bank=b,area=stats,code=io.sha(Path(__file__)),parent=io.sha(root/'6F9A/frozen.json'),
             inputs=io.sha(root/'9A'/k/'sealed.json'),seconds=time.monotonic()-t))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);p.add_argument('--scan',choices=NS,type=int,required=True)
    run(p.parse_args().scan)

