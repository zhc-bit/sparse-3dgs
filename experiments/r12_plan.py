"""R12A. Input-only predictors for separating two occluded, independently executable modes.
Projected quadrilateral areas use centre visibility, never metric test labels.
"""
import argparse,math,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from . import r6_candidate_volume as v, real_anchor_surface as io
from .r7_mesh import folder,NS,IDS
from .r8_recheck import tri
from .r11_seams import inputs,prior10
from .r6_weak_fast import table

def arcbase(views,c):
    o=v.pose_center(views[c])
    return min(.25,max(np.linalg.norm(v.pose_center(t)-o) for t in views.values())*.5)
def aim(a,b):
    a=a/np.linalg.norm(a);b=b/np.linalg.norm(b)
    c=np.cross(a,b);angle=np.arctan2(np.linalg.norm(c),a@b)
    return Rotation.from_rotvec(c*(angle/max(1.e-12,np.linalg.norm(c)))).as_matrix()
def camera(cam,target,move,track):
    E=cam['w2c'].astype(float).copy();rot=E[:3,:3].copy()
    origin=v.pose_center(cam);pos=origin+rot.T@move
    if track:E[:3,:3]=aim(rot@(target-pos),rot@(target-origin))@rot
    E[:3,3]=-E[:3,:3]@pos
    return dict(K=cam['K'],w2c=E)
def paths(views,c,target):
    for name,path in v.route(views,c):yield name,'legacy',path
    start=views[c];B=arcbase(views,c)
    def direction(i):
        t=i*np.pi/4;return np.array([np.cos(t),np.sin(t),0.])
    for b,ext in [(B,''),(min(.25,B*1.75),'long_')]:
        if ext and b<=B+1e-6:continue
        for i in range(8):
            for turn in (0,-2,2):
                step=np.array([direction(i if j<8 else i+turn) for j in range(15)])*b/15.
                pos=step.cumsum(0)
                for track in [False,True]:
                    if not ext and not turn and not track and not i%2:continue
                    group=ext+('bend' if turn else 'line')+('_aim' if track else '')
                    name=group+f'_{i}_{turn}'
                    cams=[camera(start,target,u,track) for u in pos]
                    yield name,group,cams
def task_list(n):
    d=folder('R11')/'11D3'/f'scan{n}'
    a=io.read(d/'sealed.json')
    result=[]
    for row in a['rows']:
        if not all(row['guard']):continue
        j=row['ix'];p=d/f'task{j}'
        q=io.read(io.verified(p/'joint.json',a['files'][str(j)]))
        if row['reused'] is not None:p=folder('R11')/'11D2'/f'scan{n}'/('slot'+str(row['reused']))
        result.append((q['task'],q['checks'],p))
    return result,io.sha(d/'sealed.json')
def modes(task,checks,p):
    import open3d as o
    out=[]
    for k in ['E','B']:
        z=io.read(io.verified(p/k/'audit.json',checks[k]))
        assert z['task']==task and z['isolated']
        m=o.io.read_triangle_mesh(str(io.verified(p/k/'patch.ply',z['patch'])))
        out.append(np.asarray(m.vertices).copy().reshape(task['w']+1,task['L']+1,3))
    return np.stack(out)
def keyframes(views,c,track):
    origin=np.vstack([v.pose_center(views[c])]+[v.pose_center(cam) for cam in track])
    path=float(np.linalg.norm(np.diff(origin,axis=0),axis=1).sum())
    return origin[1:],path
@torch.no_grad()
def estimate(scene,xyz,views,c,task):
    to=lambda x:torch.as_tensor(x,dtype=torch.float64,device='cuda')
    names=[];centers=[];E=[];labels=[];costs=[]
    B=arcbase(views,c)
    for name,group,path in paths(views,c,np.array(task['center'])):
        origin,length=keyframes(views,c,path)
        centers.append(origin);E.append(np.stack([t['w2c'] for t in path]))
        if not group.startswith('long_'):assert length<=B+.00001,(name,length,B)
        names.append(name);labels.append(group);costs.append(length)
    centers=to(np.stack(centers));E=to(np.stack(E));K=to(views[c]['K'])
    P=to(xyz);Q=P.reshape(-1,3);N=len(names)
    def project(X):
        Y=X@E[:,:,:3,:3].transpose(-1,-2)+E[:,:,:3,3,None].transpose(-1,-2)
        uv=Y@K.T
        return uv[...,:2]/uv[...,2:].clamp_min(.01),Y[...,2]
    V=(P[:,1:,1:]+P[:,:-1,1:]+P[:,1:,:-1]+P[:,:-1,:-1])*.25
    V=V.reshape(2,-1,3);M=V.shape[1]
    pix,z=project(V.reshape(-1,3));pix=pix.reshape(N,15,2,M,2);z=z.reshape(N,15,2,M)
    corner,_=project(Q)
    q=corner.reshape(N,15,2,*P.shape[1:3],2)
    ab=q[:,:,:,1:,1:]-q[:,:,:,:-1,:-1];cd=q[:,:,:,1:,:-1]-q[:,:,:,:-1,1:]
    area=.5*(ab[...,0]*cd[...,1]-ab[...,1]*cd[...,0]).abs().flatten(-2)
    on=(pix>=0).all(-1)&(pix<=255).all(-1)&(z>.01)
    C=centers[:,:,None,None,:]
    D=V-C
    # Direction has camera axial component one. The CPU intersector returns metres.
    R=torch.cat([C.expand_as(D),D/z[...,None].clamp_min(.01)],-1)
    r=R.reshape(-1,6).float().cpu().numpy()
    old=to(np.concatenate([io.cast(scene,r[i:i+100000],2)[0] for i in range(0,len(r),100000)])).reshape(z.shape)
    visible=on&(~torch.isfinite(old)|(old>z+.005))
    each=(area*visible).sum(-1)
    potential=(area*on).sum(-1)
    common=visible.all(2)
    # For each frame compare movement of the same source-coordinate endpoint in both modes.
    ij=torch.triu_indices(15,15,1,device='cuda');i,j=ij
    def footprint(x):
        a=torch.minimum(x[:,i],x[:,j]);return a.min(-1).values
    avail=footprint(each)
    nominal=footprint(potential)
    ray=D/torch.linalg.vector_norm(D,dim=-1,keepdim=True)
    arrays=[]
    for low in range(0,N,8):
        sl=slice(low,low+8)
        dirs=ray[sl]
        allowed=common[sl][:,i]&common[sl][:,j]
        angle=((dirs[:,i]*dirs[:,j]).sum(-1)<math.cos(math.pi/180.)).all(2)
        shift=pix[sl][:,j]-pix[sl][:,i]
        separated=(shift.square().sum(-1)>=16.).all(2)
        mag=(shift[:,:,0]-shift[:,:,1]).norm(dim=-1)
        support=allowed&angle&separated
        mass=area[sl].min(2).values
        weight=torch.minimum(mass[:,i],mass[:,j])
        cells=(support*weight).sum(-1)
        value=(support*weight*mag.clamp_max(4.)).sum(-1)
        significant=((mag>=1.)&support).sum(-1)
        ready=(avail[sl]>=64.)&(support.sum(-1)>=3)
        # Keep scores when the projected area estimate is optimistic or conservative near 64.
        arrays.append(torch.stack((cells,value,significant.double(),ready.double(),(mag*support).amax(-1)),dim=-1))
    data=torch.cat(arrays);shared,score,large,ok,upper=data.unbind(-1)
    base=(torch.linalg.vector_norm(centers[:,i]-centers[:,j],dim=-1))
    joint=(score*ok).max(1)
    vals=dict(cost=np.array(costs),old_B=np.repeat(B,N),area=each[:,:,0].sum(1),cover=each.min(2).values.sum(1),
        common=shared.max(1).values,nominal=nominal.max(1).values,paired=avail.max(1).values,
        min_second=torch.topk(each.min(2).values,2,dim=1).values[:,1],
        baseline=base.max(1).values,usable_baseline=(base*ok).max(1).values,
        eligible=ok.sum(1),score=joint.values,loose=score.max(1).values,upper=upper.max(1).values,
        resolved=(large*ok).max(1).values,first=i[joint.indices]+1,last=j[joint.indices]+1)
    vals={k:(z.cpu().numpy() if torch.is_tensor(z) else z) for k,z in vals.items()}
    rows=[dict(ix=task['ix'],source=task['camera'],start=c,name=names[j],family=labels[j],**{k:float(t[j]) for k,t in vals.items()}) for j in range(N)]
    return rows,dict(names=np.array(names),area=each.float().cpu().numpy(),potential=potential.float().cpu().numpy(),
        pair_index=ij.cpu().numpy(),predictors=data.float().cpu().numpy(),origins=centers.cpu().numpy(),extrinsics=E.cpu().numpy())
def run(n):
    t=time.monotonic()
    d=folder('R12')/'12A'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    tasks,h=task_list(n)
    views,obs,box,data,source=inputs(n)
    parent=prior10(n,'10B',['flat'])['flat']
    mesh,S=tri(parent);files={};rows=[]
    for task,checks,path in tasks:
        xyz=modes(task,checks,path)
        for c in IDS:
            r,z=estimate(S,xyz,views,c,task)
            p=d/('task%d-v%d.npz'%(task['ix'],c));io.npz_atomic(p,**z)
            files[p.name]=io.sha(p);rows+=r
            print('PER',n,task['ix'],task['camera'],c,round(r[0]['old_B'],4),len(r),*[round(max(t['score'] for t in r if gate(t)),2) for gate in
                 [lambda t:t['family']=='legacy',lambda t:not t['family'].startswith('long'),lambda t:True]],flush=True)
    if rows:table(d/'proposals.csv',rows);files['proposals.csv']=io.sha(d/'proposals.csv')
    v.write(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),rows=len(rows),tasks=len(tasks),parent=parent,
        files=files,inputs=source,source=h,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('COMPLETE',n,len(rows),time.monotonic()-t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in p.parse_args().scan:run(n)

