"""9A. Each external depth proposal stays on its calibrated camera ray.
Do not import label code or re-use previously evaluated per-scene decisions.
"""
from pathlib import Path
import time,argparse
import numpy as np
from .r9_front import legacy,MODES
from .r8_chart import parent8,chart
from .r7_mesh import write_mesh,grid_mesh,scoped,folder,NS,IDS
from . import real_anchor_surface as io

def parent9(n):
    k=f'scan{n}';root=folder('R8')
    a=parent8(n)
    for stage,names in [('8A',['fullfuse512']),('8B',['ov_union']),('8D1',['ov_union_safe'])]:
        records=io.read(root/f'6F{stage}/frozen.json')[k]
        for name in names:
            meta=records[name]
            io.verified(scoped(meta['path']),meta['sha']);a[name]=meta
    return a
def seal(stage):
    assert stage.isalnum()
    r=folder('R9');dest=r/('6F'+stage)/'frozen.json'
    if dest.exists():raise FileExistsError(dest)
    pool={}
    for n in NS:
        k=f'scan{n}';d=r/stage/k;z=io.read(d/'sealed.json')
        assert n==z['scan']
        for name,w in parent9(n).items():assert w['sha']==z['bank'][name]['sha']
        for q in z['bank'].values():io.verified(scoped(q['path']),q['sha'])
        if pool:assert set(next(iter(pool.values())))==set(z['bank'])
        pool[k]=z['bank']
        ctl=r/'controls'/k/'registered.json';prior=folder('R6')/'controls'/k/'registered.json'
        if not ctl.exists():io.put(ctl,io.read(prior))
        assert io.read(ctl)==io.read(prior)
    io.put(dest,pool)
    print('SEALED',stage,io.sha(dest),sorted(pool[k]),flush=True)
def maps(n):
    scene,path,prior=legacy(n)
    d=folder('R9')/'front'/f'scan{n}'
    rec=io.read(d/'sealed.json')
    assert rec['scan']==n and rec['legacy']==prior['npz_sha256']
    def fields(p):
        with np.load(p) as q:
            np.testing.assert_array_equal(q['views'],IDS)
            np.testing.assert_allclose(q['w2c_input'],scene['extrinsics'],atol=1.e-6)
            return {k:q[k] for k in ['depth_z','confidence','K_processed','K_work_256','w2c_input']}
    data={'direct':fields(path)}
    for name,res,ref in MODES:
        if name=='replay':continue
        src=rec['frames'][name]
        ctx=io.read(io.verified(d/(name+'.json'),src['identity']))
        assert ctx['params']==[res,ref] and ctx['data']==src['file']
        data[name]=fields(io.verified(d/(name+'.npz'),src['file']))
    return data
def warp(data,j,v):
    import cv2
    h,w=v['g'].shape
    yy,xx=np.indices((h,w))
    W=data['K_processed'][j]@np.linalg.inv(v['K'])
    p=np.stack((xx,yy,np.ones_like(xx)),-1)@W.T
    uv=(p[:,:,:2]/p[:,:,2:]).astype('f4')
    g=data['depth_z'][j].astype('f4')
    good=(g>0)&np.isfinite(g)
    def remap(a,m):return cv2.remap(a,uv,None,m,borderMode=cv2.BORDER_REPLICATE)
    vox=(uv[:,:,0]>=-.5)&(uv[:,:,0]<g.shape[1]-.5)&(uv[:,:,1]>=-.5)&(uv[:,:,1]<g.shape[0]-.5)
    inside=vox&(remap(good.astype('f4'),cv2.INTER_LINEAR)>.9999)
    z=np.where(inside,remap(g,cv2.INTER_LINEAR),0.)
    nn=np.where(vox,remap(np.where(good,g,0.),cv2.INTER_NEAREST),0.)
    c=remap(data['confidence'][j].astype('f4'),cv2.INTER_LINEAR)
    return z,nn,c,W
def readmap(n,cid):
    d=folder('R9')/f'9A/scan{n}'
    rec=io.read(d/'sealed.json')
    with np.load(io.verified(d/f'view{cid}.npz',rec['files'][str(cid)])) as q:return {k:q[k] for k in q}
def run(n):
    import cv2
    cv2.setNumThreads(1)
    root=folder('R9');key=f'scan{n}'
    d=root/'9A'/key;d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    t=time.monotonic()
    v=parent9(n);q=maps(n);base=q['direct'];refs={};cache={};raw=[]
    for j,cid in enumerate(IDS):
        g=chart(n,cid,512)
        np.testing.assert_allclose(base['w2c_input'][j],g['w2c'],atol=1.e-6)
        orig=base['depth_z'][j];old=dict(K=base['K_processed'][j],w2c=g['w2c'])
        raw.append(grid_mesh(old,np.where((orig>0)&np.isfinite(orig),orig,0.)))
        maps0=dict(K=g['K'],w2c=g['w2c'],g=g['g'],pure=g['pure'],strong=g['strong'],alpha=g['alpha'],fuse=g['fuse'])
        for name,z in q.items():
            a,b,c,W=warp(z,j,g)
            maps0[name]=a
            if name=='direct':maps0.update(nearest=b,confidence=c,W=W)
        assert all((z>=0).all() for z in (maps0[k] for k in q))
        X=np.stack([maps0[k] for k in q])
        ok=(X>0).all(0)
        maps0['scale3']=np.where((X[:3]>0).all(0),np.median(X[:3],0),0.)
        maps0['median5']=np.where(ok,np.median(X,0),0.)
        maps0['spread']=np.where(ok,np.ptp(X,0),np.inf)
        maps0['refdiff']=np.where(ok,np.ptp(X[[0,3,4]],0),np.inf)
        maps0['scalediff']=np.where(ok,np.ptp(X[:3],0),np.inf)
        f=d/f'view{cid}.npz'
        io.npz_atomic(f,**maps0);refs[str(cid)]=io.sha(f);cache[cid]=maps0
        print('maps',n,cid,int(ok.sum()),int((maps0['spread']>.020).sum()),np.round(maps0['W'].ravel(),4),flush=True)
    v['native504']=write_mesh(d/'native504.ply',raw)
    for name in [*q,'nearest','scale3','median5']:
        v[name]=write_mesh(d/(name+'.ply'),[grid_mesh(m,m[name]) for m in cache.values()])
        print('MESH',name,v[name]['faces'],flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=v,code=io.sha(Path(__file__)),files=refs,
          source=io.sha(root/'front'/key/'sealed.json'),seconds=time.monotonic()-t))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build','seal'])
    a.add_argument('--scan',type=int,choices=NS);a.add_argument('--stage',default='9A')
    p=a.parse_args()
    if p.mode=='build':run(p.scan)
    else:seal(p.stage)

