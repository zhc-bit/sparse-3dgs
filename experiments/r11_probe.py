"""11D2. Full input and calibrated camera checks on archived G and parent mesh copies.
No held images or evaluation labels enter this experiment. Each task is reversible.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,collections,itertools,time,os
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from . import r6_candidate_volume as v
from . import real_anchor_surface as io
from .r7_mesh import folder,NS,IDS,write_mesh
from .r11_seams import inputs,prior10,tri
from .r9_front import legacy

def load(n,run):
    views,obs,box,maps,source=inputs(n)
    base=folder('R11')/'11D1'/f'scan{n}';seal=io.read(base/'sealed.json')
    assert seal['evidence']==v.clean(source)
    ref=prior10(n,'10B',['flat'])['flat'];assert ref==seal['parent']
    m,S=tri(ref)
    path=folder('R6')/'6DEv2'/'volume'/f'scan{n}'/f'scan{n}'/'identity.json'
    p=io.read(path);ckpt=io.verified(folder('R4')/'replay-optimizer'/f'scan{n}'/'chkpnt7000.pth',p['checkpoint_sha256'])
    assert p['evidence_sha256']==source['intervals'] and p['inputs_sha256']==source['frames']
    a=SimpleNamespace(threads=2,r3=folder('R3'),r4=folder('R4'),evidence=folder('R4')/'metrics/anchor-intervals',
        official=folder('R2')/'src'/'MAtCha-official',out=run)
    G=v.Gaussian(a,ckpt,views,obs,n)
    assert G.library==p['working_prefix_library_sha'] and G.native_audit['max_prefix_replay_error']<=5.e-6
    book=v.b3.collect_anchors(S,views,obs,2)
    print('GAUSSIANS',n,len(G.centers),G.zero['protected'],G.native_audit,flush=True)
    raw,_,_=legacy(n)
    frames=[]
    for j,c in enumerate(IDS):
        for side,cam in ((256,views[c]),(512,maps[c]),(1200,dict(K=raw['K'][j],w2c=raw['extrinsics'][j]))):
            uv=np.indices((side,side),dtype=np.int32)[::-1].reshape(2,-1).T
            rays=io.raw_rays(cam,uv)
            z=io.cast(S,rays,2)[0].reshape(side,side)
            frames.append((c,side,cam,z))
    return SimpleNamespace(base=base,seal=seal,views=views,obs=obs,box=box,G=G,book=book,threads=2,maps=maps,
        scene=S,verts=np.asarray(m.vertices),faces=np.asarray(m.triangles),mesh=m,frames=frames,ckpt=p['checkpoint_sha256'])
def guarded(s,probe,xyz):
    measures={}
    for c in IDS:
        rays,before,_=s.book[c]
        after=io.cast(probe,rays,2)[0]
        pins=np.isfinite(after)&(~np.isfinite(before)|(after<before-.0002))
        obs=s.obs[c];use=obs['status']==0
        z=io.cast(probe,io.raw_rays(s.views[c],obs['anchor_uv'][use]),2)[0]
        free=np.isfinite(z)&(z<obs['lower_z_m'][use]-.00005)
        _,surf,pixels=v.visibility(s,probe,s.views[c],xyz)
        measures[c]=dict(pins=int(pins.sum()),free=int(free.sum()),samples=int(surf.sum()),virtual_in_real=int(pixels))
    for c,side,cam,old in s.frames:
        uv,z=v.project(cam['w2c'],cam['K'],xyz)
        assert z.min()>.01
        lo=np.maximum(np.floor(uv.min(0)).astype(int)-2,0)
        hi=np.minimum(np.ceil(uv.max(0)).astype(int)+2,side-1)
        fail=0;front=0;added=0
        if np.all(hi>=lo):
            xy=np.indices(tuple((hi-lo+1)[::-1]))[::-1].reshape(2,-1).T+lo
            q=io.cast(probe,io.raw_rays(cam,xy),2)[0]
            p=old[xy[:,1],xy[:,0]]
            added=int((np.isfinite(q)&~np.isfinite(p)).sum())
            front=int((q<p-.0002).sum())
            fail=added+front
        measures[c][str(side)]=dict(intrusion=fail,added=added,earlier=front)
    return measures
def surfels(s,x,c):
    # Local orthonormal frames on the chart, one untextured surfel per quadrilateral.
    a,b=x[:-1,:-1],x[:-1,1:]
    d,e=x[1:,:-1],x[1:,1:]
    p=((a+b+d+e)*.25).reshape(-1,3);u=(b-a+e-d).reshape(-1,3)*.5;t=(d-a+e-b).reshape(-1,3)*.5
    def unit(y):
        length=np.linalg.norm(y,axis=1)
        assert length.min()>1.e-6
        return y/length[:,None],length
    ux,lx=unit(u);uz,_=unit(np.cross(ux,t))
    O=v.pose_center(s.views[c]);uz[((O-p)*uz).sum(1)<0]*=-1
    uy=np.cross(uz,ux)
    scale=.7*np.stack((lx,abs(np.sum(uy*t,axis=1))),1)
    assert scale.min()>1.e-7
    rot=Rotation.from_matrix(np.stack((ux,uy,uz),-1)).as_quat()[:,[3,0,1,2]]
    edits=v.add_surfels(s.G,p,s.views[c],.5)
    edits['_scaling']=np.log(scale);edits['_rotation']=rot
    return edits
def weld(x,f,ids,start):
    w,L=x.shape[0]-1,x.shape[1]-1
    assert len(f)==2*w*L and ids.shape==(w,2)
    row=f//(L+1);column=f%(L+1);owner=np.arange(len(f))[:,None]//(2*L)
    i,j=np.where(column==0)
    g=start+row*L+column-1
    strip=owner[i,0]
    g[i,j]=ids[strip,row[i,j]-strip]
    assert g.min()>=0 and g.max()<start+w*L+L
    return x[:,1:].reshape(-1,3),g
def validate_weld(s,x,f,ids):
    pts,h=weld(x,f,ids,len(s.verts))
    t=h.copy();old=t<len(s.verts);t[old]=0
    z=pts[np.maximum(0,t-len(s.verts))]
    z[old]=s.verts[h[old]]
    np.testing.assert_allclose(z,x.reshape(-1,3)[f],atol=2.e-7,rtol=0)
    # All attached pairs must be traversed in the reverse direction from the archived end.
    cap=len(s.verts);mask=np.isin(s.faces,ids.ravel()).sum(1)>=2
    edge=s.faces[mask]
    k=(edge.astype('i8')*cap+np.roll(edge.astype('i8'),-1,axis=1)).ravel()
    rev=(np.roll(h.astype('i8'),-1,axis=1)*cap+h).ravel()
    assert np.isin(rev,k).sum()==len(ids)
    return pts,h
def whole(s,x,f,ids,mode,d):
    if mode=='E':p,h=validate_weld(s,x,f,ids)
    else:p,h=x.reshape(-1,3),f+len(s.verts)
    b=write_mesh(d/'assembled.ply',[(np.vstack([s.verts,p]),np.vstack([s.faces,h]))])
    m,Q=tri(b)
    assert np.array_equal(np.asarray(m.vertices)[:len(s.verts)],s.verts)
    assert np.array_equal(np.asarray(m.triangles)[:len(s.faces)],s.faces)
    detail,ok=v.b3.anchor_depth_replay(Q,s.book,2)
    return dict(passes=ok,inputs=detail,mesh=b)
def gauged(s,task,xyz,edit,routes):
    result={}
    for name,path in v.route(s.views,task['camera']):
        best=routes[name]['best']
        if not best:continue
        bits=[];uvs=[];cams=[];counts=[];depths=[]
        for i in best['frames']:
            cam=path[i-1]
            cc=v.camera.calibrated_camera(cam,s.G.torch,256,256)
            s.G.reset();before=s.G.one(cc)['z']
            s.G.swap(edit)
            try:after=s.G.one(cc)['z']
            finally:s.G.reset()
            uv,z=v.project(cam['w2c'],cam['K'],xyz)
            p=np.rint(uv).astype(int)
            live=v.inside(p);x,y=p[live].T
            hit=(abs(after[y,x]-z[live])<=.005)&(~np.isfinite(before[y,x])|(before[y,x]-after[y,x]>.005))
            keep=np.zeros(len(z),bool);keep[live]=hit
            bits.append(keep);uvs.append(uv);cams.append(cam)
            counts.append(int(len(np.unique(y[hit]*256+x[hit]))))
            depths.append(int((np.isfinite(after)&(~np.isfinite(before)|(before>after+.005))).sum()))
        ix=np.where(bits[0]&bits[1]&(np.linalg.norm(uvs[0]-uvs[1],axis=1)>=4))[0]
        ok=False;nr=0
        if len(ix)>=3:
            p,a,b=v.triangulate(cams[0],cams[1],uvs[0][ix],uvs[1][ix])
            take=b&(a>=1.)&(np.linalg.norm(p-xyz[ix],axis=1)<.005);nr=int(take.sum())
            ok=min(counts)>=3 and nr>=3 and np.linalg.matrix_rank(p[take]-p[take].mean(0),tol=.0005)>=2
        result[name]=dict(frames=best['frames'],count=counts,visible=depths,shared=nr,success=bool(ok))
    return result
def evaluate(s,task,x,f,ids,mode,d):
    d.mkdir(parents=True,exist_ok=True)
    xyz=x.reshape(-1,3);probe=v.serialize_mesh(d/'patch.ply',xyz,f,2)
    if mode=='E':validate_weld(s,x,f,ids)
    inp=guarded(s,probe,xyz)
    edit=surfels(s,x,task['camera']);guard,_=s.G.replay(edit,d/'delta.npz')
    assert guard['rollback_rows_shared']
    routes=v.cone_routes(s,task,probe,xyz)
    good=[k for k,r in routes.items() if r['best']]
    blocked=[]
    mesh=all(not q['pins'] and not q['free'] for q in inp.values())
    if not mesh:blocked.append('anchor')
    if any(q['samples'] or q['virtual_in_real'] for q in inp.values()):blocked.append('visible')
    for key in ['256','512','1200']:
        if any(q[key]['intrusion'] for q in inp.values()):blocked.append('input'+key)
    if not guard['pass_work_prefix'] or not guard['native']['passes']:blocked.append('prefix')
    if guard['depth_changed'] or guard['rgb_changed']:blocked.append('rendered_change')
    if len(edit['_xyz'])>.05*len(s.G.centers):blocked.append('capacity')
    if task['root_fraction']<1:blocked.append('original_border')
    if ((xyz<s.box[0])|(xyz>s.box[1])).any():blocked.append('outside')
    dist=None
    if mode=='B':
        import open3d as o
        dist=float(np.min(s.scene.compute_distance(o.core.Tensor(xyz.astype('f4')),nthreads=2).numpy()))
        if dist<.005:blocked.append('close')
    protected=not blocked
    if not good:blocked.append('ideal')
    trial=dict(mode=mode,task=task,area_mm2=float(np.linalg.norm(np.cross(xyz[f[:,1]]-xyz[f[:,0]],xyz[f[:,2]]-xyz[f[:,0]]),axis=1).sum()*.5e6),
        patch=io.sha(d/'patch.ply'),sample_clearance=dist,added=len(edit['_xyz']),input=inp,gaussian=guard,ideal=good,routes=routes,
        isolated=protected,anchor=mesh,failures=blocked,actual=[],generation=False)
    if good:
        vr=gauged(s,task,xyz,edit,routes);trial['gaussian_virtual']=vr
        trial['actual']=[key for key,z in vr.items() if z['success']]
        if not trial['actual']:blocked.append('G_virtual')
    if not blocked:
        trial['full']=whole(s,x,f,ids,mode,d)
        if not trial['full']['passes']:blocked.append('export')
    trial.update(screen_pass=not blocked)
    v.write(d/'audit.json',trial)
    return trial
def run(n,stage):
    start=time.monotonic();d=folder('R11')/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d);rows=[];files={}
    for i,task in enumerate(s.seal['picked']):
        fn=f'slot{i}.npz'
        with np.load(io.verified(s.base/fn,s.seal['files'][fn])) as q:
            pair={}
            for mode in ['E','B']:
                path=d/f'slot{i}'/mode
                a=evaluate(s,task,q[mode],q['faces'],q['edges'],mode,path)
                files[str((path/'audit.json').relative_to(d))]=io.sha(path/'audit.json')
                pair[mode]=dict(ideal=a['ideal'],actual=a['actual'],guard=a['isolated'],ready=a['screen_pass'],failed=a['failures'])
                print('CHECK',n,i,mode,int(a['isolated']),len(a['ideal']),len(a['actual']),a['failures'],flush=True)
            pair['common']=sorted(set(pair['E']['actual'])&set(pair['B']['actual']))
            rows.append(pair)
    v.write(d/'sealed.json',dict(scan=n,source=io.sha(s.base/'sealed.json'),files=files,rows=rows,checkpoint=s.ckpt,
        prefix=s.G.library,zero=s.G.zero,native=s.G.native_audit,peak=torch.cuda.max_memory_allocated(),code=io.sha(Path(__file__)),seconds=time.monotonic()-start))
    print('COMPLETE',n,len(rows),sum(q['E']['ready'] for q in rows),sum(q['B']['ready'] for q in rows),time.monotonic()-start)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    a.add_argument('--stage',default='11D2');p=a.parse_args();assert p.stage.isalnum()
    for n in p.scan:run(n,p.stage)

