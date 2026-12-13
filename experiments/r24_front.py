"""24A2. Condition a fixed multi-view estimator on an extra RGB exposure.
The first three camera centers alone set the network's input and output scales.
"""
from .r24_worlds import *
from .r22_gauge import setup
from .r22_front import inputs,base,patch,contextlib
def normalizer(api):
    def norm(ext):
        # Identical coordinate chart for the first three cameras across all conditions.
        x=ext@api.affine_inverse(ext[:,1:2])
        c=api.affine_inverse(x[:,:3])[...,:3,3]
        length=(c[:,:,None]-c[:,None,:]).norm(dim=-1).flatten(1).amax(1)
        assert (length>1.e-6).all()
        y=x.clone();y[...,:3,3]/=length[:,None,None]
        return y
    return norm
def aligner(api,marks):
    def align(extrinsics,intrinsics,prediction,*args,**kwargs):
        ext=extrinsics.cpu().numpy()
        raw=prediction.extrinsics.copy()
        def fit(n):
            return api.align_poses_umeyama(raw[:n],ext[:n],ransac=False,return_aligned=True,random_state=42)[2]
        scale=float(fit(3));other=float(fit(len(ext)))
        assert scale>0 and np.isfinite(scale+other)
        marks.update(raw=raw,fit=scale,joint=other)
        prediction.intrinsics=intrinsics.cpu().numpy()
        prediction.extrinsics=ext[...,:3,:]
        prediction.depth/=scale
        return prediction
    return align
def originals(n):
    K,E,paths,hashes=inputs(n,list(IDS))
    with np.load(valid24(n,'24A1','worlds.npz')) as p:
        np.testing.assert_allclose(E,p['E'],atol=1.e-6)
        np.testing.assert_allclose(np.diag([SCALE,SCALE,1.])@K,p['K'],atol=.0002,rtol=1.e-6)
        return K,E,paths,p['rgb']
def infer(n,model,api,orig,query=None):
    K,E,paths,img=orig
    photos=list(paths);a=None
    if query is not None:
        k,e,a=query
        photos.append(a);K=np.concatenate([K,k[None]]);E=np.concatenate([E,e[None]])
    raw={};torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    with torch.inference_mode(),patch.object(model,'_normalize_extrinsics',side_effect=normalizer(api)),\
         patch.object(model,'_align_to_input_extrinsics_intrinsics',side_effect=aligner(api,raw)):
        p=model.inference(photos,extrinsics=E.copy(),intrinsics=K.copy(),align_to_input_ext_scale=True,
            infer_gs=False,use_ray_pose=False,ref_view_strategy=base.REF_VIEW,process_res=W,process_res_method=base.PROCESS_METHOD)
    torch.cuda.synchronize()
    assert p.depth.shape==(len(photos),H,W) and p.conf.shape==p.depth.shape
    np.testing.assert_array_equal(p.processed_images[:3],img)
    np.testing.assert_allclose(p.extrinsics,E[:,:3],atol=1.e-6)
    ks=np.diag([SCALE,SCALE,1.])@K
    if isinstance(a,np.ndarray):
        assert a.dtype==np.uint8 and a.shape==(H,W,3)
        ks[-1]=K[-1]
        diff=np.abs(p.processed_images[3].astype(float)-a.astype(float))
        assert np.max(diff)<=1.,(float(np.mean(diff)),float(np.max(diff)))
    np.testing.assert_allclose(p.intrinsics,ks,atol=.0003,rtol=1.e-6)
    assert np.isfinite(p.conf).all() and np.isfinite(p.depth).all() and (p.depth>.01).all()
    arrays=dict(z=p.depth,confidence=p.conf,raw=raw['raw'],K=p.intrinsics,E=E,rgb=p.processed_images[-1],
              fit=np.array(raw['fit']),joint=np.array(raw['joint']))
    record=dict(secs=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),fit=raw['fit'],joint=raw['joint'],
                scale_error_pct=100*(raw['fit']/raw['joint']-1))
    return arrays,record
def save(d,fn,n,v,k,A,info,zprev,records,files):
    z=A['z'][:3]
    diff=(z-zprev)*1000.
    med,p95=np.quantile(abs(diff),[.50,.95])
    ratio=np.median(z/zprev)
    rec=dict(scan=n,cam=v,condition=k,file=fn,mean=float(abs(diff).mean()),signed=float(diff.mean()),median=float(med),p95=float(p95),
             de_scaled=float(np.median(abs(z-zprev*ratio))*1000.),ratio=float(ratio),**info)
    io.npz_atomic(d/fn,**A);files[fn]=io.sha(d/fn)
    records.append(rec);table(d/'records.csv',records)
    io.put(d/'progress.json',dict(files=files,code=io.sha(Path(__file__)),last=rec))
    print('FIT',n,v,k,len(records),round(float(med),5),round(info['scale_error_pct'],5),round(info['secs'],3),flush=True)
def close(d,records,files,prior,n,st,mode):
    files['records.csv']=io.sha(d/'records.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=prior,code=io.sha(Path(__file__)),upstream=base.UPSTREAM_SHA,
           mode=mode,model=base.FILES,torch=torch.__version__,ref=base.REF_VIEW,seconds=time.monotonic()-st))
    print('DONE',n,len(records),round(time.monotonic()-st,2),flush=True)
def run(n,out,model,api,prior):
    st=time.monotonic();d=outdir(n,out);orig=originals(n)
    files={};records=[]
    w=charts23(n,'full','23A2');base0=w['Z']['std']
    A,m=infer(n,model,api,orig)
    save(d,'base.npz',n,-1,'three',A,m,base0,records,files)
    zprev=A['z'].copy()
    B,m=infer(n,model,api,orig,(orig[0][1],orig[1][1],orig[2][1]))
    np.testing.assert_array_equal(B['rgb'],orig[3][1])
    save(d,'copy.npz',n,25,'copy',B,m,zprev,records,files)
    for v in TARGETS:
        with np.load(valid24(n,'24A1',f'query{v}.npz')) as q:
            k,e=q['K'],q['E']
            for t in CONDITIONS:
                A,m=infer(n,model,api,orig,(k,e,q[t+'_rgb']))
                save(d,f'{t}{v}.npz',n,v,t,A,m,zprev,records,files)
    with np.load(valid24(n,'24A1',f'query{TARGETS[0]}.npz')) as q:
        v=TARGETS[0]
        A,m=infer(n,model,api,orig,(q['K'],q['E'],q['unchanged_rgb']))
        with np.load(d/f'unchanged{v}.npz') as b:
            save(d,'repeat.npz',n,v,'repeat',A,m,b['z'][:3],records,files)
    assert len(records)==43
    close(d,records,files,prior,n,st,'source_only')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='24A2')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    prior=lock24('24A1')
    model,api,_=setup();precision();torch.set_num_threads(2)
    for n in a.scan:run(n,a.out,model,api,prior)
