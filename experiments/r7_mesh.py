"""R7C. Input-only meshing and installation of the immutable evaluation bank.
No change to native Gaussians. Every hypothesis writes its own mesh.
"""
from pathlib import Path
import time, argparse, os, json, csv
import numpy as np
from .r7_sweep import NS,IDS,scoped
from . import real_anchor_surface as io

def folder(k):
    return scoped(os.environ[k])
def view(n,size,cid):
    d=folder('R7')/f'7B/{size}/scan{n}'
    reg=io.read(d/'sealed.json')
    assert reg['scan']==n and reg['scale']==size
    file=io.verified(d/f'view{cid}.npz',reg['files'][str(cid)])
    with np.load(file,allow_pickle=False) as p:
        return {k:p[k] for k in p.files}
def points(v,z):
    j,i=np.indices(z.shape)
    K,E=v['K'].astype(float),v['w2c'].astype(float)
    uv=np.stack((i.ravel(),j.ravel(),np.ones(i.size)),axis=1)
    return (uv@np.linalg.inv(K).T*z.reshape(-1,1)-E[:3,3])@E[:3,:3]
def reproject(v,x):
    xc=x@v['w2c'][:3,:3].T+v['w2c'][:3,3]
    p=xc@v['K'].T
    uv=np.rint(p[:,:2]/np.maximum(p[:,2:],1.e-8)).astype('int64')
    valid=(uv>=0).all(1)&(uv<np.array(v['g'].shape)[::-1]).all(1)&(xc[:,2]>.01)
    return np.clip(uv,0,len(v['g'])-1),xc[:,2],valid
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
def merge(blocks):
    prev=0;X=[];T=[]
    for x,f in blocks:
        if not len(f): continue
        X.append(x);T.append(f+prev);prev+=len(x)
    if not X: raise ValueError('No supported surface')
    return np.concatenate(X),np.concatenate(T)
def write_mesh(d,blocks):
    import open3d as o
    x,f=merge(blocks)
    assert f.min()>=0 and f.max()<len(x) and np.isfinite(x).all()
    mesh=o.geometry.TriangleMesh(o.utility.Vector3dVector(x.astype('f8')),o.utility.Vector3iVector(f.astype('i4')))
    d.parent.mkdir(parents=True,exist_ok=True)
    tmp=d.with_suffix('.partial.ply')
    if not o.io.write_triangle_mesh(str(tmp),mesh,write_ascii=False):raise IOError(tmp)
    tmp.replace(d)
    return dict(path=str(d),sha=io.sha(d),vertices=len(x),faces=len(f))
def parent(n):
    k=f'scan{n}'; r=folder('R6')
    src=r/'controls'/k
    p=folder('R4')/'continuation-control'/k/'parent7000/tetra_mesh_binary_search_7.ply'
    a=io.read(src/'registered.json')
    data=dict(A0=dict(path=str(io.verified(p,a['A0'])),sha=a['A0']))
    clean=src/'gaussian/mesh.ply';h=io.read(src/'sealed.json')['arms']['gaussian']['mesh_sha256']
    data['clean']=dict(path=str(io.verified(clean,h)),sha=h)
    return data
def support(cams,i):
    v=cams[i];z=v['pure']
    q=(z>0).ravel()
    xyz=points(v,z)[q]
    seen=np.zeros(len(xyz),int);near=seen.copy();in_front=seen.copy();behind=seen.copy()
    for j,w in cams.items():
        uv,t,ok=reproject(w,xyz)
        vj=uv[:,1];uj=uv[:,0]
        g=w['g'][vj,uj]
        ok &= g>0
        seen+=ok
        near+=(ok&(abs(g-t)<=.005))
        in_front+=(ok&(g-t>.020))
        behind+=(ok&(t-g>.020))
    def full(mask):
        a=np.zeros(z.size,bool);a[q]=mask;return a.reshape(z.shape)
    # Two-camera agreement or strong image-only evidence with no observed free-space contradiction.
    supported=full((near>=2)&(in_front==0))
    novel=full((near==0)&(in_front==0)) & v['strong']
    patch=(supported|novel)
    return patch,dict(pure=int(q.sum()),supported=int(supported.sum()),novel=int(novel.sum()),
                      veto=int((in_front>0).sum()),behind=int((behind>0).sum()))
def produce(n,target):
    import open3d as o
    t=time.monotonic()
    k=f'scan{n}';root=folder('R7');dst=root/target/k
    assert not (dst/'sealed.json').exists()
    bank=parent(n)
    log={};files={};source={}
    for size in [512,256,1024]:
        source[size]=io.sha(root/f'7B/{size}/{k}/sealed.json')
        cams={cid:view(n,size,cid) for cid in IDS}
        if size==512:
            parts={};log['support']={}
            for cid,c in cams.items():
                mask,r=support(cams,cid)
                log['support'][cid]=r
                parts[cid]=grid_mesh(c,c['pure']*mask)
            m=o.io.read_triangle_mesh(bank['clean']['path'])
            orig=(np.asarray(m.vertices),np.asarray(m.triangles))
            bank['addition']=write_mesh(dst/'addition.ply',[orig]+list(parts.values()))
            del m,parts,orig
        names=('g','pure','guarded','unguarded') if size==512 else ('pure','guarded')
        for arm in names:
            name=arm+str(size)
            bank[name]=write_mesh(dst/(name+'.ply'),[grid_mesh(c,c[arm]) for c in cams.values()])
            print(n,name,bank[name]['vertices'],bank[name]['faces'],flush=True)
        del cams
    io.put(dst/'sealed.json',dict(bank=bank,freeze_seconds=time.monotonic()-t,source=source,
           code=io.sha(Path(__file__)),scan=n,log=log))
def seal(target):
    r=folder('R7');d=r/target;a={}
    for n in NS:
        k=f'scan{n}';rec=io.read(d/k/'sealed.json')
        assert rec['scan']==n
        for arm,v in rec['bank'].items():io.verified(scoped(v['path']),v['sha'])
        a[k]=rec['bank']
        io.put(r/'controls'/k/'registered.json',io.read(folder('R6')/'controls'/k/'registered.json'))
    dst=r/('6F'+target)/'frozen.json'
    assert not dst.exists()
    io.put(dst,a)
    print('FROZEN',target,io.sha(dst),list(a[k]))
def selftest():
    K=np.array([[300.,0,1],[0,300,1],[0,0,1]])
    z=np.ones((4,5))*.7
    v={'K':K,'w2c':np.eye(4)}
    x,f=grid_mesh(v,z)
    assert len(f)==24 and np.allclose(x[:,2],.7)
    z[1,1]=0;x,f=grid_mesh(v,z)
    assert len(f)==20 and np.allclose(x[:,2],.7)
    z=np.ones((512,5))*.7;z[:,3:]=.72
    x,f=grid_mesh(v,z)
    assert np.ptp(x[f,2],axis=1).max()<.006 and len(f)==511*6
    print('PASS planar projection, hole handling, jump exclusion')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','build','seal'])
    p.add_argument('--scan',type=int,choices=NS);p.add_argument('--target',default='7C',choices=['7C'])
    a=p.parse_args()
    if a.mode=='check': selftest()
    if a.mode=='build':produce(a.scan,a.target)
    if a.mode=='seal':seal(a.target)

