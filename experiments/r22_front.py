"""22A. Split raw input photographs before inference. No held images or references.
The pair adapter uses only the norm of the predicted and known camera baselines.
"""
import argparse,contextlib,os,subprocess,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import real_anchor_surface as io
from . import r4_da3_pilot as base
from .dtu import HASHES,VIEWS,SCANS
from .r7_mesh import folder,scoped
from e1.prepare import _calibration

def baseline(E):
    x=base.centers(np.asarray(E,dtype=float))
    assert len(x)==2
    b=float(np.linalg.norm(x[1]-x[0]))
    if not np.isfinite(b) or b<=1e-6:raise ValueError('degenerate camera pair')
    return b

def inputs(n,ids):
    assert n in SCANS and len(ids)==len(set(ids)) and set(ids)<=set(VIEWS)
    d=folder('R1')/f'data/scan{n}'
    src=HASHES[n]
    cams=io.verified(scoped(d/'cameras.npz'),src[0])
    K=[];E=[];paths=[];sha=[]
    with np.load(cams,allow_pickle=False) as data:
        for v in ids:
            h=src[VIEWS.index(v)+1]
            paths.append(str(io.verified(scoped(d/f'image/{v:06d}.png'),h)))
            k,e,_,_=_calibration(dict(camera_id=int(v),size=[1600,1200]),data)
            e[:3,3]*=.001
            K.append(k);E.append(e);sha.append(h)
    return np.stack(K),np.stack(E),paths,sha

def config():
    for j in VIEWS:
        ids=[i for i in VIEWS if i!=j]
        for name,size,rev,scale,normal in [('std',672,False,1,True),('rev',672,True,1,True),
              ('hi',1008,False,1,True),('dbl',672,False,2,True),('api',672,False,1,False),
              ('api2',672,False,2,False)]:
            yield f'p{j}_{name}',(ids[::-1] if rev else ids),size,scale,normal
    for name,size,rev,scale in [('std',672,False,1),('rev',672,True,1),('hi',1008,False,1),('dbl',672,False,2)]:
        yield 'full_'+name,list(VIEWS[::-1] if rev else VIEWS),size,scale,False

def predict(n,ids,size,scale,normal,model,api,torch):
    K,E,paths,sha=inputs(n,ids);E[:,:3,3]*=scale;raw={}
    old=model.output_processor
    def capture(output):
        p=old(output)
        raw.update(depth=p.depth.copy(),extrinsics=p.extrinsics.copy())
        return p
    def norm(ext_t):
        x=ext_t @ api.affine_inverse(ext_t[:,:1])
        c=api.affine_inverse(x)[...,:3,3]
        L=(c[:,1]-c[:,0]).norm(dim=-1)
        assert (L>1.e-6).all()
        y=x.clone()
        y[...,:3,3]=x[...,:3,3]/L[:,None,None]
        return y
    def align(extrinsics,intrinsics,prediction,*args,**kwargs):
        e=extrinsics.cpu().numpy()
        factor=baseline(prediction.extrinsics)/baseline(e)
        prediction.intrinsics=intrinsics.cpu().numpy()
        prediction.extrinsics=e[...,:3,:]
        prediction.depth/=factor
        return prediction
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    st=time.monotonic()
    with contextlib.ExitStack() as s:
        s.enter_context(torch.inference_mode())
        s.enter_context(patch.object(model,'output_processor',side_effect=capture))
        if len(ids)==2:
            s.enter_context(patch.object(model,'_align_to_input_extrinsics_intrinsics',side_effect=align))
            if normal:s.enter_context(patch.object(model,'_normalize_extrinsics',side_effect=norm))
        p=model.inference(paths,extrinsics=E.copy(),intrinsics=K.copy(),align_to_input_ext_scale=True,
            infer_gs=False,use_ray_pose=False,ref_view_strategy=base.REF_VIEW,process_res=size,
            process_res_method=base.PROCESS_METHOD)
    torch.cuda.synchronize()
    h=size*3//4
    assert p.depth.shape==(len(ids),h,size) and p.conf.shape==p.depth.shape
    assert p.processed_images.shape==p.depth.shape+(3,) and p.processed_images.dtype==np.uint8
    assert np.isfinite(p.conf).all() and np.isfinite(raw['extrinsics']).all()
    np.testing.assert_allclose(E[:,:3],p.extrinsics,atol=1e-6,rtol=0)
    np.testing.assert_allclose(np.diag([size/1600,h/1200,1])@K,p.intrinsics,atol=2.e-4,rtol=1.e-6)
    if len(ids)==2:
        fac=baseline(raw['extrinsics'])/baseline(E)
    else:
        _,_,fac,_=api.align_poses_umeyama(raw['extrinsics'],E,ransac=False,random_state=42,return_aligned=True)
    ok=(p.depth>0)&np.isfinite(p.depth)
    frac=ok.mean((1,2));assert np.all(frac>0.5)
    np.testing.assert_allclose(p.depth[ok],raw['depth'][ok]/fac,atol=1e-6,rtol=2.e-5)
    q=dict(views=np.array(ids),depth_z=p.depth,confidence=p.conf,processed_rgb=p.processed_images,
        K_input=K,K_processed=p.intrinsics,w2c_input=E,predicted=raw['extrinsics'],
        raw_depth=raw['depth'],multiplier=np.array(scale))
    info=dict(ids=ids,sha=sha,res=size,multiplier=scale,normal=normal,fit=float(fac),
        valid=frac.tolist(),median_m=np.median(p.depth[ok]).item(),peak=torch.cuda.max_memory_allocated(),
        seconds=time.monotonic()-st)
    return q,info

def compare(d,meta):
    def get(tag):
        path=io.verified(d/(tag+'.npz'),meta[tag]['data'])
        with np.load(path) as p:
            I=np.argsort(p['views'])
            return p['depth_z'][I].astype(float)/float(p['multiplier']),p['processed_rgb'][I]
    out={}
    for k in ['p22','p25','p28','full']:
        for a,b in [('std','rev'),('std','dbl')]+([('std','api'),('api','api2')] if k!='full' else []):
            x,r=get(k+'_'+a);y,s=get(k+'_'+b);assert np.array_equal(r,s)
            mask=(x>0)&(y>0)&np.isfinite(x)&np.isfinite(y)
            delta=np.abs(x[mask]-y[mask])*1000.
            out[k+'_'+a+'_'+b]=np.quantile(delta,[.5,.95,.99,1.]).tolist()
    return out

def execute(scans,stage):
    import cv2,torch
    cv2.setNumThreads(1)
    import depth_anything_3.api as api
    da=folder('R4')/'da3';repo=scoped(da/'source-direct')
    assert repo in Path(api.__file__).resolve().parents
    git=lambda *args:subprocess.check_output(['git','-C',str(repo),*args],text=True).strip()
    assert git('rev-parse','HEAD')==base.UPSTREAM_SHA and not git('diff','--name-only','HEAD')
    modelroot=scoped(da/'model')
    for f,h in base.FILES.items():io.verified(scoped(modelroot/f),h)
    torch.manual_seed(601);np.random.seed(601)
    model=api.DepthAnything3.from_pretrained(str(modelroot),local_files_only=True,strict=True).cuda().eval()
    print('MODEL',base.MODEL_REV,torch.cuda.get_device_name(),flush=True)
    for n in scans:
        assert stage.isalnum()
        d=folder('R22')/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
        if (d/'sealed.json').exists():raise FileExistsError(d)
        meta={};t=time.monotonic()
        for tag,ids,res,scale,normal in config():
            file=d/(tag+'.npz');note=d/(tag+'.json')
            if note.exists():
                rec=io.read(note)
                assert rec['code']==io.sha(Path(__file__)) and rec['ids']==ids and rec['scan']==n and rec['tag']==tag
                io.verified(file,rec['data'])
            else:
                q,rec=predict(n,ids,res,scale,normal,model,api,torch)
                io.npz_atomic(file,**q)
                rec.update(code=io.sha(Path(__file__)),tag=tag,scan=n,data=io.sha(file))
                io.put(note,rec);del q
            meta[tag]=dict(data=rec['data'],record=io.sha(note))
            print('FRAME',n,tag,round(rec['median_m'],5),round(rec['fit'],5),round(rec['seconds'],2),round(time.monotonic()-t,1),flush=True)
        delta=compare(d,meta)
        r10=folder('R10')/'front'/f'scan{n}'
        old=io.read(r10/'sealed.json')['frames']['wide']
        with np.load(io.verified(r10/'wide.npz',old['file'])) as a,np.load(d/'full_std.npz') as b:
            assert np.array_equal(a['processed_rgb'],b['processed_rgb'])
            np.testing.assert_allclose(a['w2c_input'],b['w2c_input'],rtol=1.e-6,atol=1.e-6)
            delta['wide']=np.nanquantile(abs(a['depth_z']-b['depth_z'])*1000.,[.5,.95,.99,1.]).tolist()
        io.put(d/'sealed.json',dict(scan=n,frames=meta,delta_mm=delta,old=old['file'],seed=601,code=io.sha(Path(__file__)),
               upstream=base.UPSTREAM_SHA,model=base.FILES,torch=torch.__version__,seconds=time.monotonic()-t))
        print('DONE',n,len(meta),np.round(delta['wide'],6).tolist(),round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SCANS)
    p.add_argument('--out',default='22A')
    a=p.parse_args();execute(a.scan,a.out)
