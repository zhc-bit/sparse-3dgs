"""Post-freeze R15B surface support diagnostics. Never outputs labelled 3D point locations."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from scipy.io import loadmat
from scipy.spatial import cKDTree
import open3d as o
from .r15_ceiling import folder,io,v,NS,table,T,tri,scoped
from .r10_strata import reference,_calibration,HASHES,IDS,classify
from .r6_dtu_nvrtc import Engine
from .r6_weak_fast import domain

def loadref(n):
    b=folder('R3')/'data/dtu_mesh_eval'
    files=[scoped(b/k) for k in (f'ObsMask/ObsMask{n}_10.mat',f'ObsMask/Plane{n}.mat',f'Points/stl/stl{n:03d}_total.ply')]
    sig={p.name:io.sha(p) for p in files}
    obs=loadmat(files[0]);plane=loadmat(files[1])['P'].reshape(4)
    pc=o.io.read_point_cloud(str(files[2]));cloud=np.asarray(pc.points).copy()
    refs={}
    with np.load(io.verified(folder('R1')/f'data/scan{n}/cameras.npz',HASHES[n][0])) as cam:
        for c in IDS:
            z,h=reference(n,c);sig[str(c)]=h
            K,E,_,_=_calibration(dict(camera_id=int(c),size=[1600,1200]),cam)
            refs[c]=(T(z.copy()),T(K.astype(float)),T(E.astype(float)))
    return obs,plane,cloud,refs,sig
def strata(x,refs):
    H=torch.zeros(len(x),device='cuda',dtype=torch.int32)
    G=H.clone();V=H.clone();F=H.clone();N=H.clone()
    for z,K,E in refs.values():
        p=x@E[:3,:3].T+E[:3,3];uv=p@K.T
        uv=uv[:,:2]/uv[:,2:3];i,j=uv.round().long().T
        inside=(p[:,2]>0)&(i>=0)&(j>=0)&(i<1600)&(j<1200)
        t=z[j.clamp(0,1199),i.clamp(0,1599)]
        ok=inside&torch.isfinite(t)&(t>0)
        H+=ok&(p[:,2]>t+5);V+=ok&((p[:,2]-t).abs()<=5);F+=ok&(p[:,2]<t-5);N+=inside
        i,j=uv.floor().long().T
        good=(p[:,2]>0)&(i>=0)&(j>=0)&(i<1599)&(j<1199)
        i,j=i.clamp(0,1598),j.clamp(0,1198)
        for a in (0,1):
            for b in (0,1):
                t=z[j+a,i+b];good&=(t>0)&torch.isfinite(t)&(p[:,2]>t+5)
        G+=good
    return dict(hidden=(H==N)&(N>0),all3=H==3,robust=G==3,front=F>0,seen=V>0)
@torch.no_grad()
def run(n):
    d=folder('R15')/'15B'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    t=time.monotonic();torch.set_num_threads(2)
    src=folder('R15')/'15A'/f'scan{n}';tag=io.read(src/'sealed.json')
    reg=io.read(io.verified(src/'frozen.json',tag['files']['frozen.json']))
    actions=reg['actions'];m,S=tri(reg['parent'])
    obs,plane,cloud,refs,sig=loadref(n)
    print('SOURCE',n,len(actions),len(cloud),flush=True)
    pieces=[];ids=[];area=[]
    for i,a in enumerate(actions):
        obj=o.io.read_triangle_mesh(str(io.verified(scoped(a['path']),a['sha'])))
        X=np.asarray(obj.vertices)[np.asarray(obj.triangles)]*1000
        w=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)*.5
        np.testing.assert_allclose(w.sum(),a['area'],rtol=1.e-5)
        pieces.append(X);area.append(w);ids.append(np.full(len(w),i))
    X=np.concatenate(pieces);idx=np.concatenate(ids);wt=np.concatenate(area)
    # Original centroid compared with one centroid per child in a uniform four-way subdivision.
    bary=np.array([[2,2,2],[4,1,1],[1,4,1],[1,1,4]],float)/6
    query=(bary@X).reshape(-1,3)
    print('QUERY',n,len(query),flush=True)
    engine=Engine('cuda',d).fit(cloud)
    dist=engine.kneighbors(query,1,True)[0][:,0]
    sub=np.linspace(0,len(query)-1,min(4096,len(query)),dtype=int)
    error=abs(cKDTree(cloud).query(query[sub])[0]-dist[sub])
    assert error.max()<1.e-7
    print('CPU_VALID',n,len(sub),error.max(),flush=True)
    vis,_=classify(n,query[sub]*.001)
    delta=0
    for k,l in [('hidden','full_occ'),('all3','occ_all3'),('robust','robust_all3'),('front','before')]:
        delta+=int((strata(T(query[sub]),refs)[k].cpu().numpy()!=vis[l]).sum())
    assert delta<=4
    samples=[];cols=None
    for lo in range(0,len(query),262144):
        p=query[lo:lo+262144];x=T(p)
        mask=domain(p,obs,plane)
        valid=T(mask[0]&mask[1])
        st=strata(x,refs)
        z=T(dist[lo:lo+len(p)]);near=(z<=5)&valid
        parent=T(S.compute_distance(o.core.Tensor(np.ascontiguousarray(.001*p,dtype='f4')),nthreads=2).numpy())*1000.
        fields=dict(total=torch.ones_like(valid),valid=valid,hit5=near,hit10=valid&(z<=10),hit20=valid&(z<=20),
             far=valid&(z>20),novel=near&(parent>5),prior=valid&(parent<=5),free=st['front'],appear=st['seen'],
             supported_hidden=near&st['hidden'],supported_robust=near&st['robust'],
             new_robust=near&st['robust']&(parent>5),new_hidden=near&st['hidden']&(parent>5),
             **st)
        if cols is None:cols=list(fields)
        samples.append(torch.stack(list(fields.values()),1).cpu().numpy())
        if lo%1048576==0:print('QUAD',n,lo,len(query),round(time.monotonic()-t,1),flush=True)
    values=np.vstack(samples).reshape(-1,4,len(cols))
    rows=[]
    for order,vals in [(1,values[:,0]),(4,values.mean(1))]:
        sums=np.stack([np.bincount(idx,weights=wt*z,minlength=len(actions)) for z in vals.T],1)
        for i,a in enumerate(actions):
            row=dict(scan=n,order=order,**{k:y for k,y in a.items() if k not in ['path','sha']},**dict(zip(cols,sums[i])))
            assert abs(row['total']-row['area'])<1.e-4*row['total']
            rows.append(row)
        for key in ['safe','joint','pixel']:
            for mode in ['E','B']:
                g=[r for r in rows if r['order']==order and r[key] and r['mode']==mode]
                if not g:continue
                vals0=[sum(r[k] for r in g) for k in ['total','valid','hit5','novel','new_robust','new_hidden','far','free']]
                print('AREA',n,order,key,mode,len(g),*[round(e,2) for e in vals0],flush=True)
    table(d/'support.csv',rows)
    v.write(d/'sealed.json',dict(scan=n,truth=sig,source=io.sha(src/'sealed.json'),code=io.sha(Path(__file__)),cpu_error=float(error.max()),
      crosscheck=len(sub),visibility_deltas=delta,points=len(query),triangles=len(idx),calls=engine.calls,seconds=time.monotonic()-t,
      files={k:io.sha(d/k) for k in ['support.csv','knn-cost.json']},peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)
