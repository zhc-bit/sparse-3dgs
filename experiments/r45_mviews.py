"""45D1: calibrate just ONE extra real photo at a time, using independent
three-source pose controls. No veto RGB, no scan, no test depth, no task outcomes.
"""
from . import r45_relative as H,r22_gauge as gauge
from .r45_relative import C,S,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc,P
from .r45_sidedepth import R,torch,patch,M
from . import r43_equiv as eq
import os,contextlib,csv
KINDS=('Native','NoPose','Matched','Swapped','Erased')
ARM=tuple(k+'Layer' for k in KINDS)
MODES=ARM+tuple(k+'Global' for k in KINDS)+('DA3Layer','DecLayer')
SEED=601
def verify(n):
    # Only the two C9 prediction maps as locked comparators.
    original=C.read(n,H.OLD,H.LOCK);fields,pin=S.loadfields(n,H.OLD)
    cert=S.link(n,H.OLD,'depth')
    assert cert['request']['fields']==pin
    for cam,a in fields.items():
        assert (cam in original)==bool(a['active'][0])
        if cam in original:
            assert np.array_equal(a['query'],original[cam]['query']) and np.array_equal(a['mask'],original[cam]['mask'])
            assert np.isfinite(a['az']).all() and a['rgb'].shape==(504,672,3)
            assert M.sha(a['centres'])==M.sha(S.Z.volume(n)['xyz'].astype('f8'))
    return original,fields,pin
def contexts(n):
    src={};labels={}
    for name,role in [('Native','Native'),('Matched','K')]:
        d,q,h,k,e,z=eq.state(n,role);rgb=eq.lowres(n,role,q)
        assert rgb.shape==(3,504,672,3) and (k[:,0,0]>0.).all()
        for a,b in zip(k,e):P.check_cam(a,b)
        src[name]=(k.astype('f4'),e.astype('f4'),rgb)
        labels[name]=dict(source=h,centers=L.digest(dict(k=k,e=e)),rgb=M.sha(rgb))
    np.testing.assert_allclose(src['Native'][1],src['Matched'][1],atol=2.e-6,rtol=0.)
    assert not np.array_equal(src['Native'][0],src['Matched'][0])
    return src,labels
def pack(src,p,mode,replace=None):
    k,e,rgb=src['Matched' if mode=='Matched' else 'Native']
    im=p['rgb'].copy();n=0
    if mode=='Erased':
        mask=cv2.dilate(p['mask'].astype('u1'),np.ones((13,13),'u1'))>0
        im[mask]=replace[mask]
        assert not np.any(p['query']&~mask)
        n=int(mask.sum())
    A=np.concatenate([p['k'][None].astype('f4'),k],0);E=np.concatenate([p['e'][None].astype('f4'),e],0)
    if mode=='Swapped':
        E[[1,3]]=E[[3,1]].copy();A[[1,3]]=A[[3,1]].copy()
    ims=np.concatenate([im[None],rgb],0)
    for a,b in zip(A,E):P.check_cam(a,b)
    return A,E,ims,n
def infer(net,A,E,rgb,tokens):
    x=torch.as_tensor(rgb,device='cuda',dtype=torch.float32)/255.
    x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
    x=x.permute(0,3,1,2)[None].contiguous()
    pre=lambda a:torch.as_tensor(a,device=x.device,dtype=torch.float32)[None]
    k=pre(A) if tokens else None
    e=net._normalize_extrinsics(pre(E).clone()) if tokens else None
    if tokens:
        assert e.shape==(1,4,4,4) and k.shape==(1,4,3,3)
        assert torch.isfinite(e).all() and torch.isfinite(k).all()
        torch.testing.assert_close(e[0,0],torch.eye(4,device=x.device),atol=5.e-5,rtol=0.)
    evidence=[]
    def account(module,args,result):
        assert len(args)>=2 and torch.equal(args[0],e) and torch.equal(args[1],k)
        assert torch.isfinite(result).all()
        evidence.append(M.sha(R.sh.numpy(result.detach().float())))
    hook=net.model.cam_enc.register_forward_hook(account)
    torch.manual_seed(SEED);np.random.seed(SEED)
    try:
        with patch.object(net.model,'_process_camera_estimation',lambda feats,h,w,out:out):
            y=net.forward(x,extrinsics=e,intrinsics=k,export_feat_layers=[],infer_gs=False,use_ray_pose=False,ref_view_strategy='first')
    finally:hook.remove()
    assert 'extrinsics' not in y and len(evidence)==int(tokens)
    z=R.sh.numpy(y['depth'].float().squeeze())
    assert z.shape==(4,504,672) and np.isfinite(z).all() and z.min()>0.
    return z[0].copy(),evidence[0] if tokens else 'None'
def check(n):
    original,fields,pin=verify(n);src,labels=contexts(n)
    active=0
    for cam,p in fields.items():
        if cam not in original:continue
        active+=1;fresh=p['rgb']^np.uint8(255)
        a=[pack(src,p,k,fresh) for k in KINDS]
        assert np.array_equal(a[0][2],a[1][2]) and np.array_equal(a[0][2],a[3][2])
        assert not np.array_equal(a[0][1],a[3][1]) and not np.array_equal(a[0][2],a[2][2])
        assert a[4][3]>0 and not np.any(a[4][2][0][p['mask']]==p['rgb'][p['mask']])
        q,ds,_,_=C.weights(p);assert q.shape[1]==2 and ds.shape==(len(q),32)
    print('D1_VALID',n,active,pin[:14],flush=True)
@torch.no_grad()
def run(n,t,model):
    stamp=R.now();torch.cuda.reset_peak_memory_stats();net,source=model
    original,fields,pin=verify(n);src,labels=contexts(n)
    X,_,_,history=S.Routes.source(n)
    req=S.request(n,t,'prior',__file__,H.__file__,C.__file__,gauge.__file__,eq.__file__,
        sources=labels,history=history,field=pin,cameras=list(CAM),seed=SEED,model=source,
        controls=list(KINDS),depth=H.LOCK,pivot='side')
    d,done=S.start(n,t,'prior',req)
    if done:return
    rows=[];files=[]
    for cam,p in fields.items():
        if cam not in original:continue
        v=P.View('extra',p['k'],p['e'],504,672,'explore',cam)
        z=R.cpu(R.render(X.obj,v))
        assert np.array_equal(z['z'],p['original'])
        replace=np.clip(np.rint(z['rgb']*255.),0.,255.).astype('u1')
        data={};codes={};states={}
        for mode in KINDS:
            a,e,y,m=pack(src,p,mode,replace)
            start=R.now()
            val,token=infer(net,a,e,y,mode!='NoPose')
            elapsed=R.now()-start
            data[mode]=val;codes[mode]=token;states[mode]=M.sha(y)
            rows.append(dict(scan=n,cam=cam,mode=mode,replaced=m,inputs=M.sha(y),cams=L.digest(dict(K=a,E=e)),
                 token=token,depth=M.sha(val),low=float(val.min()),high=float(val.max()),seconds=elapsed))
        assert states['Native']==states['NoPose']==states['Swapped']!=states['Erased']
        assert codes['Native']==codes['Erased'] and codes['Native']!=codes['Swapped']
        assert len({M.sha(v) for v in data.values()})==len(KINDS)
        path=d/f'cam{cam}.npz';rk.pack(path,**data);files.append(path)
        print('D1_RUN',n,cam,len(data),flush=True)
    assert rows
    S.finish(n,t,'prior',req,stamp,files,rows,True)
def calibrate(n,t):
    st=time.monotonic()
    original,fields,lock=verify(n);a=S.link(n,t,'prior');h=rec.sha(S.site(n,t,'prior')/'verified.json')
    assert a['request']['field']==lock and a['request']['depth']==H.LOCK
    q=S.request(n,t,'depth',__file__,C.__file__,H.__file__,prior=h,fields=lock,original=H.LOCK,models=list(MODES))
    d,done=S.start(n,t,'depth',q)
    if done:return
    stats=[];files=[]
    for cam,p in fields.items():
        if cam not in original:continue
        f=f'cam{cam}.npz';raw=rk.arr(rec.match(S.site(n,t,'prior')/f,a['files'][f]))
        xy,ds,idx,w=C.weights(p);z=p['az']
        data={k:original[cam][k] for k in ('query','mask','DecLayer','DA3Layer')}
        assert np.array_equal(original[cam]['coords'],xy)
        x,y=xy.T
        for method in KINDS:
            g,anchors,row=C.fit_one(p,raw[method],method,0,n,cam)
            local=[];mass=[]
            for j in range(0,len(xy),8192):
                sl=slice(j,j+8192);near=anchors[idx[sl]]
                part,weight=C.correct(w[sl],g[y[sl],x[sl]],near,z[idx[sl]]-near)
                local.append(part[2]);mass.append(weight)
            layer=np.concatenate(local);u=xy[:,0];v=xy[:,1]
            row.update(support=float(np.median(np.concatenate(mass))),pixels=len(xy),
                       correction_mm=float(np.median(abs(layer-g[v,u]))*1e3))
            stats.append(row)
            for suffix,val in (('Layer',layer),('Global',g[v,u])):
                img=np.zeros_like(p['original'],dtype='f4');img[v,u]=val
                assert np.isfinite(img).all();data[method+suffix]=img
        assert set(data)==set(MODES)|{'mask','query'}
        path=d/f;rk.pack(path,**data);files.append(path)
    S.finish(n,t,'depth',q,st,files,stats)
def seal(t):
    pins={};summary=[]
    for n in rec.DEV:
        y=S.link(n,t,'depth');r=y['request'];assert r['models']==list(MODES)
        S.link(n,t,'prior',r['prior']);S.link(n,H.OLD,'fields',r['fields'])
        root=S.site(n,t,'depth')
        pins[str(n)]=rec.sha(root/'verified.json')
        with (root/'summary.csv').open() as f:summary+=list(csv.DictReader(f))
    dst=S.base(t,'depth')/'frozen'
    q=dict(tag=t,balls=S.Z.REACH,pins=pins,models=list(MODES),arms=list(ARM),
           **S.meta(__file__,S.__file__,C.__file__,H.__file__))
    rec.put(dst/'request.json',q);rec.table(dst/'summary.csv',summary)
    rec.seal(dst,q,[dst/'request.json',dst/'summary.csv']);rec.verify(dst,q)
    print('D1_DEPTH_LOCK',rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['unit','prior','calibrate','seal'])
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,default=list(rec.DEV));p.add_argument('--tag',default='mv1')
    a=p.parse_args();assert __debug__ and a.tag.startswith('mv') and a.tag.isalnum()
    cv2.setNumThreads(1);assert CAM==(46,42) and rec.INPUTS==(22,25,28)
    if a.action=='unit':
        import depth_anything_3.api as api
        assert gauge.folder('R4')/'da3/source-direct' in Path(api.__file__).resolve().parents
        for n in a.scan:check(n)
    elif a.action=='seal':seal(a.tag)
    elif a.action=='calibrate':
        for n in a.scan:calibrate(n,a.tag);gc.collect()
    else:
        model=S.load('prior')
        for n in a.scan:run(n,a.tag,model);gc.collect();torch.cuda.empty_cache()
