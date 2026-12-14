"""Reconstruct an explicit manifest of three calibrated photos in the VRLab workspace.
No earlier experiment prediction, camera archive or scene identifier is required.

python -B -m experiments.r41_triplet --manifest triple.json --out new-directory --model K
Use --model N to run the single-prior version. For multiple manifests pass one
or more paths, each with a unique run name. Reuse of an existing run requires
an exact input/code match and a full file checksum pass.
"""
import argparse,hashlib,time,os
from pathlib import Path
import numpy as np
import torch,cv2
from e1.prepare import _read,_calibration
from .r7_sweep import scoped
from .r7_mesh import io,write_mesh
from .r32_fit import grid
from .r32_sources import table
from .r32_motion import T,precise,arr,Motion32,r22_fit,r23_fit,patch
from .r39_input import setup,getnet,prepare39,run_network39,apply,neutral39,prepare_evidence39,base,SHA
from .r39_repeat import reset39,kernel39
from .r39_measure import measure39,refine39
from .r39_field import solve39,Device,PROGRAM_W,verify34,emit34,calibration,cameras
from . import r34_points as points

def read_inputs(path):
    path=scoped(path);j=io.read(path)
    assert set(j)=={'name','units','aperture','photos'} and j['units']=='m'
    name=j['name'];assert isinstance(name,str) and name.isascii() and name.isalnum() and len(name)<=60
    assert j['aperture'] in ('rectified','matched') and len(j['photos'])==3
    Ks=[];Es=[];X=[];hs=[]
    for p in j['photos']:
        assert set(p)=={'K','w2c','file','sha256'}
        f=scoped(path.parent/p['file']);io.verified(f,p['sha256'])
        k,e,_,_=_calibration(p,None)
        a=_read(f,3);assert a.dtype==np.uint8 and a.ndim==3 and a.shape[2]==3
        h,w=a.shape[:2]
        assert h*4==w*3 and w>=672 and .0<k[0,2]<w and .0<k[1,2]<h
        Ks.append(k);Es.append(e);X.append(a);hs.append(p['sha256'])
    assert len(set(x.shape for x in X))==1
    c=np.stack([-e[:3,3]@e[:3,:3] for e in Es])
    assert min(np.linalg.norm(c[i]-c[j]) for i,j in [(0,1),(0,2),(1,2)])>1e-6
    trip=(np.stack(Ks),np.stack(Es),X,hs)
    if j['aperture']=='matched':
        assert X[0].shape==(1200,1600,3)
        trip=prepare39(trip,'matched')
    return name,trip,dict(manifest=io.sha(path),rgb=hs,aperture=j['aperture'])
def rawsha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

@torch.no_grad()
def estimate(trip,api,model,net,mode,d):
    rows=[]
    with kernel39('strict'):
        if mode=='K':
            w,basis=run_network39(model,api,trip,rows)
        else:
            first,run=apply(model,api,trip,672,source_hw=trip[2][0].shape[:2])
            w={k:first[k] for k in ['K','E','rgb','z','conf']};rows.append(dict(order='0-1-2',**run))
    table(d/'sensors.csv',rows);peak=max(int(x['peak']) for x in rows)
    pairs,flow=neutral39(w,net);table(d/'matches.csv',flow)
    evidence,summary=prepare_evidence39(w,pairs)
    w.update(evidence,ids=np.arange(3,dtype=np.int64))
    if mode=='K':w['basis']=arr(basis)
    assert len(flow)==6 and len(rows)==(8 if mode=='K' else 1)
    return w,summary,peak

def movement(w,mode,d,identity):
    if mode=='N':return dict(z=w['center'],rgb=w['rgb'].astype('f4')/255.)
    precise();reset39()
    x=T(w['center']);cfg=dict(w,Z={'base':arr(x)})
    directions=np.ascontiguousarray(w['basis'].transpose(1,0,2,3))*.001+w['z'][None]
    # Supply in-memory geometry to the same trainable chart constructor as R39.
    with patch.object(r22_fit,'views',return_value=(cfg,directions,None,None,None)):
        m=Motion32(0,'base')
    m.baseline_modes=m.modes.clamp(-15.9,15.9)
    m.bound=(T(w['low']),T(w['high']));m.gate=T(w['keep'])
    m.goal=(T(w['z'])*(.001*T(w['delta'])).exp()-m.z)*1000
    assert (m.bound[0]<=0).all() and (m.bound[1]>=0).all()
    with patch.dict(r23_fit.ARMS,{'Atlas':('atlas','none','all')}),patch.object(r23_fit,'coupling',lambda m,o,d,j:d.new_zeros(())):
        r23_fit.train(m,d,'Atlas',180,identity)
    with np.load(d/'Atlas/state.npz',allow_pickle=False) as a:
        return dict(z=arr(x+.001*T(a['delta'])),rgb=a['rgb'])

@torch.no_grad()
def surface(trip,w,a,d):
    precise()
    K,E,img,_=trip;im=T(np.stack(img))/255.;z=T(a['z'])
    p=measure39(0,w,T(K),im,z);tr=[]
    new,y,mask,counts=refine39(0,w,a,p,tr);table(d/'solver.csv',tr)
    data=dict(z=arr(new),target=arr(y),mask=arr(mask));del p
    views=dict(full=[(calibration(k,e,*im.shape[1:3]),x) for k,e,x in zip(arr(T(K)),E,im)],std=cameras(w))
    engine=Device(d,PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=verify34(engine);files={}
    q=solve39(0,'field',w,data,engine,views,d,files)
    emit34(d,[q['rate']],q['checks'],q['trace'],q['paint'],q['source'],q['export'])
    assert len(q['export'])==3 and q['state']['count']==3*672*504
    return q['state'],counts,tests

@torch.no_grad()
def export(d,w):
    obj=points.cuda(points.read(d/'field.npz'));z=[]
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        query=dict(K=k,w2c=e,hw=np.array([504,672]))
        io.npz_atomic(d/f'camera{i}.npz',**query)
        p=points.rays(obj,k,e,504,672)
        z.append(arr(p['z']))
    Z=np.stack(z);assert Z.shape==(3,504,672) and np.isfinite(Z).all()
    io.npz_atomic(d/'median.npz',z=Z,K=w['K'],E=w['E'])
    return write_mesh(d/'surface.ply',grid(w,Z))

def run(path,out,api,model,net,mode):
    reset39();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    name,trip,signals=read_inputs(path)
    identity=dict(**signals,mode=mode,code=io.sha(Path(__file__)),da3=base.UPSTREAM_SHA,raft=SHA,model=base.FILES)
    d=scoped(out/name/mode);assert out in d.parents
    stamp=d/'complete.json';config=d/'request.json'
    if config.exists():
        assert io.read(config)==identity
        if stamp.exists():
            q=io.read(stamp);assert q['identity']==identity
            for k,h in q['files'].items():io.verified(scoped(d/k),h)
            print('VERIFIED',name,mode,flush=True);return
    else:
        d.mkdir(parents=True,exist_ok=False);io.put(config,identity)
    w,info,peak=estimate(trip,api,model,net,mode,d)
    signs={k:rawsha(w[k]) for k in ['rgb','z','center','keep','low','high','delta']+(['basis'] if mode=='K' else [])}
    a=movement(w,mode,d,identity);field,counts,tests=surface(trip,w,a,d)
    torch.cuda.synchronize();a1=time.monotonic();mesh=export(d,w)
    files={str(p.relative_to(d)):io.sha(scoped(p)) for p in d.rglob('*') if p.is_file() and p!=stamp}
    result=dict(identity=identity,name=name,mode=mode,inputs=signs,field=field,mesh=mesh,summary=info,
                measurement=counts,tests=tests,files=files,field_s=a1-t,total_s=time.monotonic()-t,
                peak=max(peak,torch.cuda.max_memory_allocated()),video=0)
    io.put(stamp,result)
    print('EXPORT41',name,mode,field['count'],mesh['vertices'],mesh['faces'],round(result['total_s'],2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=['K','N'],required=True)
    a=p.parse_args();out=scoped(a.out)
    if not __debug__:raise RuntimeError('Assertions are required')
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model,api,_=setup();net=getnet()
    for path in a.manifest:run(path,out,api,model,net,a.model)
