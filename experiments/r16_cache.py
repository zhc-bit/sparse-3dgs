"""16A. Depth caches for equal-count heading and axial displacement hypotheses. No dev truth."""
from pathlib import Path
import numpy as np
import torch,time,argparse
from .r12_verify import load,folder,NS,IDS
from . import r12_plan as plan,real_anchor_surface as io,r6_candidate_volume as v
from .r6_weak_fast import table

def alternatives(views,c,target):
    base=views[c];O=v.pose_center(base);B=plan.arcbase(views,c)
    for name,fam,path in plan.paths(views,c,np.zeros(3)):
        if 'aim' in fam or fam.startswith('long'):continue
        shift=[base['w2c'][:3,:3]@(v.pose_center(z)-O) for z in path]
        aimed=[plan.camera(base,target,x,True) for x in shift]
        assert max(np.linalg.norm(v.pose_center(u)-v.pose_center(z)) for u,z in zip(path,aimed))<1.e-6
        yield 'track/'+name,aimed
    for group,b in [('space',B),('long',min(.25,B*1.75))]:
        directions=[]
        for theta in (0.,np.pi/6,-np.pi/6):
            for phi in np.arange(8)*np.pi/4:
                directions.append(np.asarray([np.cos(phi)*np.cos(theta),np.sin(phi)*np.cos(theta),np.sin(theta)]))
        directions+=[np.array([0.,0.,a]) for a in (-1.,1.)]
        for j,direction in enumerate(directions):
            yield f'{group}/dir{j:02d}',[plan.camera(base,target,direction*b*t/15,True) for t in range(1,16)]
def fixed(views,c,target):
    bank=[views[c]];registry={};row={};distance={}
    for name,path in alternatives(views,c,target):
        total=plan.keyframes(views,c,path)[1]
        assert total<=.250001
        distance[name]=total
        pointers=[]
        for cam in path:
            tok=tuple(cam['w2c'].astype(float).ravel())
            if tok not in registry:
                registry[tok]=len(bank);bank.append(cam)
            j=registry[tok]
            np.testing.assert_array_equal(cam['K'],bank[j]['K'])
            pointers.append(j)
        assert len(pointers)==15
        row[name]=pointers

    assert len(row)==78
    return bank,row,distance
def anchor_frame(points,cam,mesh,gauss):
    x=points@cam['w2c'][:3,:3].T+cam['w2c'][:3,3]
    p=x@cam['K'].T;xy=(p[:,:2]/p[:,2:]).round().astype(int)
    active=(x[:,2]>0)&(xy>=0).all(1)&(xy<256).all(1)
    i,j=np.clip(xy,0,255).T
    present=active&(abs(mesh[j,i]-x[:,2])<=.005)&(abs(gauss[j,i]-x[:,2])<=.005)
    return present
def run(n):
    start=time.monotonic();torch.set_num_threads(2)
    d=folder('R16')/'16A'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d);files={};base=io.sha(s.base/'sealed.json')
    anchors=np.concatenate([a['anchor_xyz_world_m'][a['status']==0] for a in s.obs.values()]);target=np.median(anchors,axis=0)
    xy=np.indices((256,256),dtype=np.int32)[::-1].reshape(2,-1).T
    for c in IDS:
        loc=d/f'cam{c}';loc.mkdir(exist_ok=True)
        cams,paths,distance=fixed(s.views,c,target)
        if (loc/'verified.json').exists():
            p=io.read(loc/'verified.json')
            assert p['parent']==base and p['code']==io.sha(Path(__file__))
            for name,h in p['files'].items():io.verified(loc/name,h)
            files[str(c)]=io.sha(loc/'verified.json');continue
        v.write(loc/'meta.json',dict(paths=paths,distances=distance,target=target,real=c,real_index=0,count=len(cams),source=base,
            trajectory_cap_m=plan.arcbase(s.views,c)))
        rec=[];R=[];G=[];A=[];marks=[];t=time.monotonic()
        for i,cam in enumerate(cams):
            cc=v.camera.calibrated_camera(cam,s.G.torch,256,256)
            im=s.G.one(cc)
            r=io.cast(s.scene,io.raw_rays(cam,xy),s.threads)[0].reshape(256,256)
            z=im['z'];alpha=im['alpha']
            if i==0:
                np.testing.assert_allclose(s.G.parent[c]['z'],z,atol=2.e-6,equal_nan=True)
                np.testing.assert_allclose(next(x[3] for x in s.frames if x[0]==c and x[1]==256),r,atol=1.e-6)
            u=np.isfinite(r);w=np.isfinite(z);ok=u&w
            rec.append(dict(cam=c,ix=i,mesh=int(u.sum()),G=int(w.sum()),both=int(ok.sum()),one=int((u^w).sum()),
                close=int((abs(z[ok]-r[ok])<=.005).sum()),earlier=int((z[ok]+.005<r[ok]).sum()),later=int((z[ok]>r[ok]+.005).sum())))
            marks.append(anchor_frame(anchors,cam,r,z))
            R.append(r);G.append(z);A.append(np.clip(np.rint(255*alpha),0,255).astype('u1'))
            if i%48==0:print('CAMERA',n,c,i,len(cams),rec[-1]['close'],round(time.monotonic()-t,1),flush=True)
        binds=np.stack(marks)
        io.npz_atomic(loc/'anchors.npz',points=anchors,valid=binds)
        stats=[]
        for name,ptr in paths.items():
            keep=binds[ptr]&binds[0]
            stats.append(dict(name=name,meters=distance[name],anchors=len(anchors),source=int(binds[0].sum()),end=int(keep[-1].sum()),
                worst=int(keep.sum(1).min()),common=int(keep.all(0).sum()),median=float(np.median(keep.sum(1)))))
        table(loc/'preserved.csv',stats)
        print('ANCHOR',n,c,len(anchors),int(binds[0].sum()),*[round(distance[key],4) for key in ['space/dir00','long/dir00']],flush=True)
        table(loc/'coverage.csv',rec)
        io.npz_atomic(loc/'visibility.npz',w2c=np.stack([q['w2c'] for q in cams]),K=np.stack([q['K'] for q in cams]),
             mesh=np.stack(R).astype('f4'),gaussian=np.stack(G).astype('f4'),alpha=np.stack(A))
        h={nm:io.sha(loc/nm) for nm in ('visibility.npz','coverage.csv','meta.json','preserved.csv','anchors.npz')}
        v.write(loc/'verified.json',dict(parent=base,files=h,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
        files[str(c)]=io.sha(loc/'verified.json')
        print('SAVED',n,c,len(cams),round(time.monotonic()-start,1),flush=True)
    v.write(d/'sealed.json',dict(scan=n,files=files,parent=base,mesh=s.seal['parent'],G=s.ckpt,lib=s.G.library,
           code=io.sha(Path(__file__)),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
    print('DONE',n,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    for n in p.parse_args().scan:run(n)
