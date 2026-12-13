"""17B1. Prospective first intersections: a camera fan constructed from inputs only."""
from pathlib import Path
from scipy.spatial.transform import Slerp,Rotation
import torch,time,argparse
import numpy as np
from .r7_mesh import NS,IDS,folder,scoped
from .r8_recheck import tri
from .r9_direct import readmap
from . import real_anchor_surface as io
from .r6_weak_fast import table
H,W=512,684
def parent(n):
    lock=folder('R11')/'6F11C2'/'frozen.json'
    b=io.read(lock)[f'scan{n}']
    io.verified(scoped(b['x_pair_mix']['path']),b['x_pair_mix']['sha'])
    return b['x_pair_mix'],io.sha(lock)
def cameras(V):
    ks=[a['K'].astype(float).copy() for a in V]
    for K in ks:K[0,2]+=(W-H)/2
    es=[a['w2c'].astype(float) for a in V]
    for i,c in enumerate(IDS):
        yield dict(K=ks[i],w2c=es[i],name=f'input{c}',group='input')
    for i in range(2):
        a,b=es[i:i+2]
        p=-a[:3,:3].T@a[:3,3];q=-b[:3,:3].T@b[:3,3]
        basis=Rotation.from_matrix(np.stack((a[:3,:3],b[:3,:3])))
        slerp=Slerp([0.,1.],basis)
        dist=np.linalg.norm(q-p)
        for step in range(1,6):
            t=step/6.;R=slerp(t).as_matrix()
            for side in [0,-1,1]:
                shift=side*.12*dist*R[1]
                center=(1-t)*p+t*q+shift
                E=np.eye(4);E[:3,:3]=R;E[:3,3]=-R@center
                K=(1-t)*ks[i]+t*ks[i+1]
                assert abs(np.linalg.det(R)-1)<1e-6
                yield dict(K=K,w2c=E,name=f'arc{i}_{step}_{side}',group=['path','plus','minus'][side])
def to(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda')
def sample(scene,cam,xy):
    K=to(cam['K']);E=to(cam['w2c'])
    rays=xy@torch.linalg.inv(K).T@E[:3,:3]
    origin=-E[:3,:3].T@E[:3,3]
    R=torch.cat([origin.expand_as(rays),rays],1).cpu().numpy()
    orig=io.raw_rays(cam,xy[::8191,:2].cpu().numpy())
    assert np.max(abs(R[::8191]-orig))<1e-5
    Z=io.cast(scene,np.ascontiguousarray(R,dtype=np.float32),2)[0].reshape(H,W)
    return Z.astype('f4')
@torch.no_grad()
def run(n):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    t=time.monotonic();d=folder('R17')/'17B1'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b,ref=parent(n);m,scene=tri(b)
    V=[readmap(n,k) for k in IDS];cams=list(cameras(V))
    coords=np.indices((H,W))[::-1].reshape(2,-1).T
    xy=to(np.column_stack([coords,np.ones(len(coords))]))
    assert len(cams)==33
    rows=[];depths=[];names=[];family=[]
    for j,cam in enumerate(cams):
        z=sample(scene,cam,xy)
        a=to(z);ok=torch.isfinite(a)&(a>0)
        assert not torch.any(torch.isfinite(a)&(a<=0))
        border=torch.nn.functional.max_pool2d(ok[None].float(),5,1,2)[0].bool()
        core=ok[:,86:-86]
        line=dict(scan=n,index=j,name=cam['name'],group=cam['group'],inside=int(ok.sum()),miss=int((~ok).sum()),
                   crop_miss=int((~core).sum()),boundary_miss=int((border&~ok).sum()))
        rows.append(line);depths.append(z);names.append(cam['name']);family.append(cam['group'])
        if j%5==2:
            table(d/'camera.csv',rows);print('CACHE',n,j+1,line['name'],line['crop_miss'],round(time.monotonic()-t,2),flush=True)
    out=d/'poses.npz'
    io.npz_atomic(out,E=np.stack([a['w2c'] for a in cams]),K=np.stack([a['K'] for a in cams]),
                  depth=np.stack(depths),names=np.array(names),family=np.array(family))
    table(d/'camera.csv',rows)
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),source=ref,parent=b,frames=len(cams),
           files={k:io.sha(d/k) for k in ['camera.csv','poses.npz']},seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(cams),*[sum(x['crop_miss'] for x in rows if x['group']==g) for g in ['input','path','minus','plus']],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',choices=NS,required=True,type=int)
    for n in a.parse_args().scan:run(n)
