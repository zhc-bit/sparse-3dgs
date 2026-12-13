"""27D1. Frozen video pixels vs repeated imagery and geometry-only replays.
No new generation and no scene edits. Pose commands are diagnostic, never admissible.
"""
from .r27_layer import *
from .r24_video import OLD,MOTION,IDS4
from .r24_worlds import valid24,b24
from .r27_match import colorat
def check_vis(M):
    m=M.astype('u1')
    width=2.*float(cv2.distanceTransform(np.pad(m,1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE).max())-1. if m.any() else 0.
    return int(m.sum()>=64 and width>=4.)
def task_list(n,src):
    for row in rows(verified25(n,src,'tasks.csv')):
        if not int(row['admit']):continue
        with np.load(verified25(n,src,row['source'])) as f:
            B=tuple(T(f[k]) for k in 'XQSCA')
            yield int(row['task']),B,f['X'].astype(float),row
def registry(n,seed,mode):
    f=f'clip{seed}_{mode}.npz'
    with np.load(valid24(n,'24D0',f)) as p:
        data={k:p[k] for k in p}
    rec=[r for r in b24(n,'24D0')[1]['receipts'] if r['seed']==seed and r['mode']==mode]
    assert len(rec)==1 and hashlib.sha256(data['images'].tobytes()).hexdigest()==rec[0]['pixels']
    return data
def hidden_gate(a,b,X,minpx):
    ps=[project(r['K'],r['E'],X) for r in (a,b)]
    u,z=ps[0];v,t=ps[1]
    du=[occupied(r['M'],r['z'],p,d) for r,(p,d) in zip((a,b),ps)]
    common=du[0]&du[1]
    e=a['E'];O=-e[:3,3]@e[:3,:3]
    X1=X+(X-O)*.030/np.maximum(z[:,None],.01)
    u1,z1=project(b['K'],b['E'],X1)
    px=np.linalg.norm(u1-v,axis=-1)
    moving=common&(np.linalg.norm(u-v,axis=-1)>=4.)
    reliable=moving&(px>=minpx)&(z1>.01)
    area=min(hull(u[reliable]),hull(v[reliable]))
    visible=check_vis(a['M'])*check_vis(b['M'])
    return dict(visible=visible,first=a['N'],second=b['N'],shared=int(common.sum()),moving=int(moving.sum()),
                distinguish=int(reliable.sum()),area=area,geometry=int(visible and reliable.sum()>=3 and area>=4.),
                actor=int(a['event'] and b['event']),template=int(a['score']>.25 and b['score']>.25))
def visible(net,pair,imgs,orig,cfg):
    # Only one flow measurement per frame pair. Separate prompt forks are diagnostics.
    z=[r['depth'] for r in orig];centers=[float(l[l>.01].median()) for l in z]
    assert min(centers)>.03
    g,P,res=flowread(net,pair,imgs,centers,1)
    expected,pz=warp(P,z[0]);v=(z[0]>.01)&(orig[0]['alpha']>=.5)&inside(expected,256,256)&(pz>.01)
    v=v&(sampler(orig[1]['alpha'],expected.contiguous())>=.5)&((sampler(z[1],expected.contiguous())-pz).abs()<=.005)
    q30,d30=warp(P,z[0]+.030);dist=(q30-expected).norm(dim=-1)
    ok=v&(dist>=cfg['threshold'])&(d30>.01)&inside(q30,256,256)
    raw=[]
    for label,(q,Z,good,px,e,fb) in res.items():
        delta=(q-expected).norm(dim=-1);mov=(q-g).norm(dim=-1)
        got=v&good;agree=got&((Z-z[0]).abs()<=.005);read=agree&ok
        med=lambda a,m:float(a[m].median()) if m.any() else -1.
        raw.append(dict(**cfg,method=label,N=int(v.sum()),separable=int(ok.sum()),moved=int((v&(mov>=4)).sum()),
              good=int(got.sum()),agree=int(agree.sum()),reliable=int(read.sum()),med_px=med(delta,v),
              med_motion=med(mov,v),med30=med(dist,v),depth_mm=med((Z-z[0]).abs()*1000,got)))
    return raw
@torch.inference_mode()
def run(n,out,net,src='25A2'):
    d=out27(n,out);t=time.monotonic();torch.set_num_threads(2);cv2.setNumThreads(1);precision()
    w,z0,G,Q=seed_scene(n);tasks=list(task_list(n,src));raw=[];mask=[];source=[];tried=[]
    for j,B,X,r in tasks:assert digest(fuse([G,B]))==r['action']
    for seed in OLD:
        for mode in MOTION:
            sig=registry(n,seed,mode)
            k,e,y,err=[sig[m] for m in ['K','E','images','error']]
            for frame in ('actual','request'):
                poses={};views={};tests={}
                for i in IDS4:
                    if frame=='actual' and not np.isfinite(err[i]):continue
                    pose=sig[frame][i]@e;poses[i]=pose
                    ref=render0(calibration(k,pose,256,256),G);views[i]=ref
                    for j,B,X,row in tasks:
                        tests[i,j]=explain(y[i],k,pose,G,B)
                for i,l in combinations(IDS4,2):
                    valid=i in poses and l in poses
                    th=max(1.,2.*float(np.hypot(err[i],err[l]))) if valid and frame=='actual' else 1.
                    cfg=dict(scan=n,seed=seed,motion=mode,pose=frame,a=i,b=l,threshold=th)
                    source.append(dict(**cfg,localized=int(valid),tasks=len(tasks)))
                    if not valid:continue
                    pair=[(k,poses[h]) for h in (i,l)];images=[y[i],y[l]]
                    for j,B,X,row in tasks:
                        A=[tests[i,j],tests[l,j]]
                        data=hidden_gate(*A,X,th);mask.append(dict(**cfg,task=j,**data))
                        if not data['visible'] or not data['moving']:continue
                        # Eligibility is tested on predicted hypotheses. No identity is known in a generated clip.
                        # Strip all fields that require ground truth, retaining only the raw call.
                        refs=[dict(M=np.zeros_like(v['M']),zref=np.zeros_like(v['z'])) for v in A]
                        for r in read_layer(net,refs,G,B,X,A,images,1):
                            tried.append(dict(**cfg,task=j,**{a:r[a] for a in ('method','call','paired','N','N5','px30')},geometry=data['geometry']))
                    if frame=='request' and mode=='stationary':continue
                    parts=[views[i],views[l]]
                    variants=dict(video=images,repeat=[y[i],y[i]],render=list(map(picture,parts)))
                    for cond,img in variants.items():
                        raw.extend(visible(net,pair,img,parts,dict(**cfg,condition=cond)))
            for key,L in [('source',source),('observed',raw),('hidden',mask),('attempt',tried)]:
                if L:table(d/(key+'.csv'),L)
            io.put(d/'progress.json',dict(scan=n,seed=seed,mode=mode,rows=len(raw)))
            print('CLIP',n,seed,mode,len(source),len(raw),len(mask),len(tried),round(time.monotonic()-t,1),flush=True)
    files={p.name:io.sha(p) for p in d.glob('*.csv')}
    assert len(source)==72 and len(mask)==sum(r['localized']*len(tasks) for r in source)
    if n==24 and out=='27D1R':
        old=b27(n,'27D1')[1]
        assert old['files']==files
        print('24 CONTROL MATCHES',files,flush=True)
    io.put(d/'sealed.json',dict(scan=n,files=files,source=b24(n,'24D0')[2],proposals=b25(n,src)[2],
          records=len(raw),attempts=len(tried),tasks=len(tasks),model=SHA,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(raw),len(mask),len(tried),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='27D1')
    a=p.parse_args();net=getnet()
    for n in a.scan:run(n,a.out,net)
