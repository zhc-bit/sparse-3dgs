"""R14A. Calibrated visibility cache. Real inputs plus virtual cameras only, no evaluation cameras."""
from pathlib import Path
import numpy as np
import torch,time,argparse
from .r12_verify import load,folder,NS,IDS
from . import r12_plan as plan,real_anchor_surface as io,r6_candidate_volume as v
from .r6_weak_fast import table
def fixed(views,c):
    bank=[views[c]];registry={};row={}
    for name,family,path in plan.paths(views,c,np.zeros(3)):
        if 'aim' in family or family.startswith('long'):continue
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
    assert len(row)==26
    return bank,row
def run(n):
    start=time.monotonic();torch.set_num_threads(2)
    d=folder('R14')/'14A'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d);files={};base=io.sha(s.base/'sealed.json')
    xy=np.indices((256,256),dtype=np.int32)[::-1].reshape(2,-1).T
    for c in IDS:
        loc=d/f'cam{c}';loc.mkdir(exist_ok=True)
        cams,paths=fixed(s.views,c)
        if (loc/'verified.json').exists():
            p=io.read(loc/'verified.json')
            assert p['parent']==base and p['code']==io.sha(Path(__file__))
            for name,h in p['files'].items():io.verified(loc/name,h)
            files[str(c)]=io.sha(loc/'verified.json');continue
        v.write(loc/'meta.json',dict(paths=paths,real=c,real_index=0,count=len(cams),source=base,
            trajectory_cap_m=plan.arcbase(s.views,c)))
        rec=[];R=[];G=[];A=[];t=time.monotonic()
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
            R.append(r);G.append(z);A.append(np.clip(np.rint(255*alpha),0,255).astype('u1'))
            if i%48==0:print('CAMERA',n,c,i,len(cams),rec[-1]['close'],round(time.monotonic()-t,1),flush=True)
        table(loc/'coverage.csv',rec)
        io.npz_atomic(loc/'visibility.npz',w2c=np.stack([q['w2c'] for q in cams]),K=np.stack([q['K'] for q in cams]),
             mesh=np.stack(R).astype('f4'),gaussian=np.stack(G).astype('f4'),alpha=np.stack(A))
        h={nm:io.sha(loc/nm) for nm in ('visibility.npz','coverage.csv','meta.json')}
        v.write(loc/'verified.json',dict(parent=base,files=h,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
        files[str(c)]=io.sha(loc/'verified.json')
        print('SAVED',n,c,len(cams),round(time.monotonic()-start,1),flush=True)
    v.write(d/'sealed.json',dict(scan=n,files=files,parent=base,mesh=s.seal['parent'],G=s.ckpt,lib=s.G.library,
           code=io.sha(Path(__file__)),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
    print('DONE',n,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    for n in p.parse_args().scan:run(n)
