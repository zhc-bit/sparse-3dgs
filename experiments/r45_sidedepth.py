"""44F4/45C9a. One photo at a time and support outside the entire task mask.
No independent RGB, depth, or previous donor result is read here.
"""
from . import r45_guide as J,r45_volpaths as Z,r44_pairgate as Pair,r45_paths as Routes
from .r45_guide import A,B,M,P,R,rec,sh,meta,np,cv2,torch,gc,time,Path,argparse
from .r44_pairgate import L,rk
from scipy.spatial import cKDTree
from unittest.mock import patch
import os
CAM=(46,42)
DRAWS=4
ALGORITHM=('Replay','Dec','Shift','DA3')
PHOTO=('DecLayer','DecLocal','ReplayLayer','DA3Layer','Plane','ShiftLayer')
def base(t,k):
    assert t.isalnum() and k in ('fields','prior','sample','depth','query','veto','audit','reads')
    return rec.checked(rec.base(45)/'results'/('45C9-'+k)/t)
def site(n,t,k):
    assert n in rec.DEV
    return base(t,k)/f'scan{n}'
def link(n,t,stage,u=None):
    d=site(n,t,stage)
    if u:rec.match(d/'verified.json',u)
    a=rec.verify(d);b=a['request']
    assert b['scan']==n and b['tag']==t and b['stage']==stage and b['balls']==Z.REACH
    for key,h in b['code'].items():rec.match(Path(__file__).parent/key,h)
    return a
def request(n,t,k,*files,**more):
    return dict(scan=n,tag=t,stage=k,balls=Z.REACH,**more,
        **meta(__file__,Z.__file__,Pair.__file__,A.__file__,B.__file__,J.__file__,*files))
def start(n,t,stage,q):
    p=site(n,t,stage)
    if (p/'verified.json').exists():
        assert link(n,t,stage)['request']==q
        return p,True
    rec.put(p/'request.json',q);return p,False
def finish(n,t,k,q,stamp,files,stats,gpu=False):
    d=site(n,t,k);rec.table(d/'summary.csv',stats)
    rec.seal(d,q,[d/'request.json',d/'summary.csv',*files],seconds=time.monotonic()-stamp,
        peak=torch.cuda.max_memory_allocated() if gpu else 0)
    link(n,t,k);print('C9_READY',n,k,rec.sha(d/'verified.json'),flush=True)
def seedlist(n,b):
    assert n in rec.DEV and b in (0,1)
    return [4600000+100*n+10*b+i for i in range(DRAWS)]
def images(n):
    assert Pair.PAIRS['fit']==CAM
    k,e=Pair.cams(n,CAM);rgb,proof=Pair.pictures(n,Pair.target(rec.DEV),CAM)
    assert rgb.shape==(2,1200,1600,3) and set(proof)=={'46','42'}
    return k,e,rgb,proof
def taskmask(c,k,e):
    corner=(np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*.015
    uv,z=P.project((c[:,None]+corner).reshape(-1,3),k,e);assert z.min()>.1
    mask=np.zeros((504,672),'u1')
    for p in uv.reshape(24,8,2):
        lo=np.floor(p.min(0)).astype(int);hi=np.ceil(p.max(0)).astype(int)
        if lo[0]<672 and lo[1]<504 and hi[0]>=0 and hi[1]>=0:
            mask[max(0,lo[1]):hi[1]+1,max(0,lo[0]):hi[0]+1]=1
    return mask.astype(bool)
@torch.no_grad()
def fields(n,t):
    stamp=time.monotonic();torch.cuda.reset_peak_memory_stats()
    X,part,_,prior=Routes.source(n)
    c=Z.volume(n)['xyz'].astype('f8');K,E,rgb,proof=images(n)
    req=request(n,t,'fields',Routes.__file__,cameras=list(CAM),anchors=prior,rgb=proof,pose=Pair.CAMPIN,scale=.42,exclude=6)
    d,done=start(n,t,'fields',req)
    if done:return
    stats=[];files=[]
    for b,cam in enumerate(CAM):
        k=P.resize(K[b].astype('f8'),.42);e=E[b].copy()
        im=cv2.resize(rgb[b],(672,504),interpolation=cv2.INTER_AREA)
        v=P.View('extra',k,e,504,672,'explore',cam)
        out=R.cpu(R.render(X.obj,v));mask=taskmask(c,k,e)
        good,_,_=P.reliable(out,im);ids=out['id']
        stable=good&(ids>=0)&part['stable2'][np.maximum(ids,0)]
        ext=lambda x:cv2.dilate(mask.astype('u1'),np.ones((2*x+1,2*x+1),'u1'))>0
        query=ext(3);excluded=ext(6)
        azmask=stable&~excluded
        y,x=np.where(azmask);pts=np.stack([x,y],1)
        assert not np.any(azmask&excluded)
        z=out['z'][y,x].astype('f8');assert np.isfinite(z).all() and np.all(z>.1)
        active=bool(len(pts)>1024 and mask.any())
        if active:
            j,i=np.where(mask);near=cKDTree(pts).query(np.stack([i,j],1))[0]
            assert near.min()>6.
        row=dict(scan=n,cam=cam,active=int(active),good=int(stable.sum()),anchors=len(z),protected=int(excluded.sum()),
             query=int(query.sum()),targets=int(mask.sum()),distance=float(np.median(near)) if active else -1.,
             image=M.sha(im),stable=M.sha(pts),depth=M.sha(z))
        stats.append(row)
        p=d/f'cam{cam}.npz';rk.pack(p,pts=pts,az=z,rgb=im,k=k,e=e,mask=mask,query=query,active=np.array([active]),
             sensor=K[b],centres=c,original=out['z'])
        files.append(p);print('C9_ANCHORS',n,cam,row['anchors'],row['targets'],round(row['distance'],2),flush=True)
    finish(n,t,'fields',req,stamp,files,stats,True)
def loadfields(n,t):
    info=link(n,t,'fields');d=site(n,t,'fields')
    return {cam:rk.arr(rec.match(d/f'cam{cam}.npz',info['files'][f'cam{cam}.npz'])) for cam in CAM},rec.sha(d/'verified.json')
def deterministic():
    R.setup();cv2.setNumThreads(1)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True);torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
def load(mode):
    if mode=='sample':
        from diffusers.models.attention_processor import AttnProcessor
        deterministic()
        with torch.no_grad():net=B.load()
        for k in (0,1):net[k].set_attn_processor(AttnProcessor())
        return net,net[-1]
    assert mode=='prior'
    from . import r22_gauge as gauge
    R.setup()
    with torch.no_grad():net=gauge.setup()[0]
    return net,dict(model='DA3-Large',code=rec.sha(Path(gauge.__file__)),weights=gauge.base.FILES,source=gauge.base.UPSTREAM_SHA)
@torch.no_grad()
def prior(net,rgb):
    # 36 x 48 ViT patches of 14 x 14. No side information is appended.
    x=torch.as_tensor(np.array(rgb,copy=True),device='cuda',dtype=torch.float32)/255.
    x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
    x=x.permute(2,0,1)[None,None].contiguous()
    with patch.object(net.model,'_process_camera_estimation',lambda feats,h,w,out:out):
        y=net.forward(x,extrinsics=None,intrinsics=None,export_feat_layers=[],infer_gs=False,use_ray_pose=False,ref_view_strategy='first')
    assert 'extrinsics' not in y and 'intrinsics' not in y
    z=sh.cpu(y['depth'].squeeze().float())
    assert z.shape==(504,672) and np.isfinite(z).all() and z.min()>0.
    return z[None]
def sample(n,t,model,mode):
    net,info=model;a,h=loadfields(n,t);stamp=time.monotonic();torch.cuda.reset_peak_memory_stats()
    req=request(n,t,mode,fields=h,cameras=list(CAM),seeds=[seedlist(n,j) for j in range(2)],model=info)
    d,done=start(n,t,mode,req)
    if done:return
    files=[];summary=[];steps=[]
    for j,cam in enumerate(CAM):
        pack=a[cam];im=pack['rgb'];tic=R.now()
        row=dict(scan=n,cam=cam,rgb=M.sha(im),active=int(pack['active'][0]))
        if not row['active']:
            row.update(seconds=0.,calls=0);summary.append(row);continue
        if mode=='prior':
            result=dict(DA3=prior(net,im));row.update(calls=1)
        else:
            seeds=seedlist(n,j)
            with torch.no_grad():replay,eps,_=B.infer(net,im,seeds)
            with patch.object(B,'seeds',seedlist),patch.object(J,'SOURCES',CAM):
                guided,trace,noise,dt=J.sample(n,j,im,pack,net,'Dec')
            assert np.array_equal(noise,eps) and len(trace)==B.STEPS==50
            assert all(r['cam']==cam and r['mode']=='Dec' for r in trace)
            assert replay.shape==guided.shape==(4,504,672)
            assert len({M.sha(y) for y in noise})==4
            steps+=trace
            result=dict(Replay=replay,Dec=guided,initial=noise)
            row.update(calls=2*DRAWS*B.STEPS)
        p=d/f'cam{cam}.npz';rk.pack(p,**result);files.append(p)
        row['seconds']=R.now()-tic;summary.append(row)
        print('C9_RUN',mode,n,cam,row['calls'],round(row['seconds'],2),flush=True)
    if steps:
        assert len(steps)==sum(r['active'] for r in summary)*50
        rec.table(d/'trace.csv',steps);files.append(d/'trace.csv')
    finish(n,t,mode,req,stamp,files,summary,True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['fields','prior','sample'])
    p.add_argument('--scan',type=int,choices=rec.DEV,nargs='+',required=True);p.add_argument('--tag',required=True)
    a=p.parse_args();R.setup();cv2.setNumThreads(1);model=load(a.stage) if a.stage!='fields' else None
    for n in a.scan:
        if model is None:fields(n,a.tag)
        else:sample(n,a.tag,model,a.stage)
        gc.collect();torch.cuda.empty_cache()
