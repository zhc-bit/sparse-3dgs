"""26A1. Measure full-scene nuisance response without changing the three optical centres."""
from .r24_front import *
from .r23_sweep import sampler,xy,T
from scipy.spatial.transform import Rotation
import cv2
def out26(n,name):
    assert name.isalnum()
    d=folder('R26')/name/f'scan{n}'
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b26(n,stage):return bundle23(n,stage,'R26')
def verified26(n,stage,f):
    d,q,h=b26(n,stage)
    return io.verified(d/f,q['files'][f])
def lock26(stage):
    hashes={}
    for n in NS:
        d,q,h=b26(n,stage)
        for f,g in q['files'].items():io.verified(d/f,g)
        hashes[str(n)]=h
    return hashes

def modes():
    for size in [672,1008]:
        for kind in ['zoom','right','up','yaw','pitch','roll']:
            for sign in ([0] if kind=='zoom' else [1,-1]):
                for pattern in (['sync'] if not sign else ['sync','counter']):
                    yield f'{size}_{kind}_{sign}_{pattern}',size,kind,sign,pattern
def prepare(orig,images,size,kind,sign,pattern):
    K,E,paths,img=orig;S=np.diag([SCALE,SCALE,1.]);K0=S@K
    K2=K0.copy();E2=E.copy().astype(float)
    if kind=='array':return list(img),K0,E2,np.tile(np.eye(3),(3,1,1)),0.
    RR=[];photos=[];h=3*size//4
    for i in range(3):
        s=sign*([1,-1,1][i] if pattern=='counter' else 1)
        R=Rotation.from_euler('xyz',[s*float(kind=='pitch'),s*float(kind=='yaw'),s*3*float(kind=='roll')],degrees=True).as_matrix()
        RR.append(R);E2[i,:3]=R@E[i,:3]
        zoom=1.20 if kind!='native' else 1.
        K2[i]=np.array([[zoom,0,(1-zoom)*W/2+24*s*(kind=='right')],[0,zoom,(1-zoom)*H/2+21*s*(kind=='up')],[0,0,1.]])@K0[i]
        K2[i,:2]*=size/W
        M=K2[i]@R@np.linalg.inv(K[i])
        edges=np.array([[0,0,1],[size-1,0,1],[0,h-1,1],[size-1,h-1,1]])@np.linalg.inv(M).T
        uv=edges[:,:2]/edges[:,2:]
        assert (uv>=-.01).all() and (uv<np.array([1600,1200])).all(),(kind,uv)
        photos.append(cv2.warpPerspective(images[i],M,(size,h),flags=cv2.INTER_LINEAR))
    center=lambda e:-e[:,:3,:3].transpose(0,2,1)@e[:,:3,3:4]
    err=float(abs(center(E2)-center(E)).max());assert err<1.e-6
    return photos,K2,E2,np.stack(RR),err
def project26(model,api,orig,images,size,kind,sign,pattern):
    photos,K,E,R,err=prepare(orig,images,size,kind,sign,pattern)
    raw={};torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    with torch.inference_mode(),patch.object(model,'_normalize_extrinsics',side_effect=normalizer(api)),\
         patch.object(model,'_align_to_input_extrinsics_intrinsics',side_effect=aligner(api,raw)):
        p=model.inference(photos,extrinsics=E.astype('f'),intrinsics=K.astype('f'),align_to_input_ext_scale=True,
            infer_gs=False,use_ray_pose=False,ref_view_strategy=base.REF_VIEW,process_res=size,process_res_method=base.PROCESS_METHOD)
    torch.cuda.synchronize()
    assert p.depth.shape==(3,3*size//4,size) and p.conf.shape==p.depth.shape
    np.testing.assert_allclose(p.extrinsics,E[:,:3],atol=1.e-6)
    np.testing.assert_allclose(p.intrinsics,K,atol=.0004,rtol=1.e-6)
    diff=abs(p.processed_images.astype('i')-np.stack(photos)).max();assert diff<=1
    assert np.isfinite(p.conf).all() and np.isfinite(p.depth).all() and (p.depth>.01).all()
    z=[];ok=[];conf=[];g=xy(H,W)
    K0=np.diag([SCALE,SCALE,1.])@orig[0]
    back=[]
    for i in range(3):
        A=K[i]@R[i]@np.linalg.inv(K0[i])
        v=torch.cat([g,torch.ones_like(g[...,:1])],-1)@T(A).T
        uv=v[...,:2]/v[...,2:]
        ok.append(((uv>=1).all(-1)&(uv<=T([size-2,3*size//4-2])).all(-1)).cpu().numpy())
        r=v@T(np.linalg.inv(A)).T
        back.append(float((r[...,:2]/r[...,2:]-g).abs().max()))
        z.append((sampler(T(p.depth[i]),uv)/v[...,2]).cpu().numpy())
        conf.append(sampler(T(p.conf[i]),uv).cpu().numpy())
    assert max(back)<.002
    arrays=dict(z=np.stack(z),confidence=np.stack(conf),ok=np.stack(ok),raw=raw['raw'],K=K,E=E,R=R,fit=np.array(raw['fit']))
    info=dict(secs=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),fit=raw['fit'],center=err,reproj=max(back),rgb=int(diff))
    return arrays,info
def run(n,out,model,api,prior):
    st=time.monotonic();d=out26(n,out);orig=originals(n)
    images=[cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB) for f in orig[2]]
    files={};records=[]
    for spec in [('base',),('repeat',),('array',672,'array',0,''),('native',672,'native',0,''),('high',1008,'native',0,''),*modes()]:
        k=spec[0]
        if len(spec)==1:
            a,r=infer(n,model,api,orig)
            a['ok']=np.ones_like(a['z'],bool);r.update(center=0.,reproj=0.,rgb=0)
            if k=='base':z0=a['z'].copy()
        else:a,r=project26(model,api,orig,images,*spec[1:])
        f=k+'.npz';io.npz_atomic(d/f,**a);files[f]=io.sha(d/f)
        for i,v in enumerate(IDS):
            mask=a['ok'][i];x=(a['z'][i]-z0[i])[mask]*1000
            records.append(dict(scan=n,mode=k,src=int(v),N=int(mask.sum()),mean=float(abs(x).mean()),bias=float(x.mean()),
                med=float(np.median(abs(x))),p95=float(np.quantile(abs(x),.95)),ratio=float(np.median(a['z'][i][mask]/z0[i][mask])),
                **{s:r[s] for s in ['secs','peak','fit','center','reproj','rgb']}))
        table(d/'records.csv',records)
        io.put(d/'progress.json',dict(files=files,last=records[-1]))
        print('SOURCE',n,len(files),k,round(records[-1]['med'],4),round(time.monotonic()-st,2),flush=True)
    assert len(files)==47
    close(d,records,files,prior,n,st,'original_three_only')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='26A1')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    prior=lock24('24A1')
    model,api,_=setup();precision();torch.set_num_threads(2)
    for n in a.scan:run(n,a.out,model,api,prior)
