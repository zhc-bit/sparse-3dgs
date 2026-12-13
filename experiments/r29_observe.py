"""29D2. Recover motion without access to the requested trajectory in the estimator.
Block out candidate locations and cross-check errors in unseen spatial anchors.
"""
from .r29_pilot import *
from .r27_raw import matched,points,solve27,realbank
from PIL import Image
from scipy.spatial.transform import Rotation

def clips29(n):
    base=folder('R29')/'29D0';lock=io.read(base/'pilot.json')
    assert lock['qualify']==io.sha(base/'qualification.csv') and lock['files'][str(n)]==io.sha(base/f'scan{n}'/'inputs.npz')
    with np.load(verified29(n,'29D0','inputs.npz')) as f:
        K=f['K'];ref=f['reference'];E=f['E'];C=f['command'];modes=list(f['modes']);seeds=list(f['seeds'])
    assert tuple(modes)==MODES and tuple(seeds)==SEEDS and lock['maximum']==16
    for a,seed in enumerate(SEEDS):
        for b,mode in enumerate(MODES):
            d=folder('R29')/'29D1'/f'scan{n}'/f'{seed}_{mode}'
            claim=d.with_suffix('.claim')
            j=io.read(claim);assert j['seed']==seed and j['input']==lock['files'][str(n)] and j['index']==a*4+b
            assert j['pilot']==io.sha(base/'pilot.json') and j['condition']==mode and j['reference']==fingerprint(ref)
            rec=io.read(d/'generation.json')
            assert rec['status']=='complete' and rec['seed']==seed and rec['reference_sha256']==j['reference']
            assert rec['model_units_per_metre']==1. and rec['sampler']['ddim_steps']==25
            np.testing.assert_allclose(rec['K_opencv'],K);np.testing.assert_allclose(rec['command_w2c_metres'],C[b])
            imgs=np.stack([np.array(Image.open(d/'frames'/f'{i:03d}.png').convert('RGB')) for i in range(16)])
            assert imgs.shape==(16,256,256,3) and fingerprint(imgs)==rec['frames_sha256']
            yield seed,mode,imgs,ref,K,E[b],dict(scan=n,seed=seed,mode=mode,input=j['input'],claim=io.sha(claim),
                status=io.sha(d/'generation.json'),images=rec['frames_sha256'],seconds=rec['total_seconds'],gpu=rec['gpu'],
                generation=rec['sample_seconds'],peak=rec['peak_allocated_bytes'],checkpoint=rec['checkpoint_sha256'],
                text=rec['prompt'],model=rec['upstream_commit_expected'])
def get_pose(net,bank,K,base,pic,X):
    # Stage one: unconditioned direct match for the exclusion mask only.
    u,q=matched(net,bank,K,base,pic,'plain',np.empty((0,3)),scale=2)
    old=points(bank,u,q);init=base;prior='reference'
    for k in ('src1','pooled'):
        pre,flags=solve27(K,old[k])
        if pre is not None:
            prior=k;init=pre;break
    # Stage two: identical region masked in both measurements.
    mask=cv2.dilate(roi(K,init,X),np.ones((55,55),'u1'))>0
    u,q=matched(net,bank,K,init,pic,'plain',X,scale=2)
    pts=points(bank,u,q)
    return mask,prior,[(k,*solve27(K,pts[k])) for k in ('src1','pooled')]
def report29(K,base,E,A,X):
    if A is None:return {k:-1. for k in 'shift target errmm errdeg rotdeg diff projection25 projection75 ratio along lateral'.split()}
    ideal=origin(E)-origin(base);tr=origin(A)-origin(base)
    mag=np.linalg.norm(ideal);use=mag>1.e-6
    u,z=project(K,E,X);v,q=project(K,A,X);dist=np.linalg.norm(u-v,axis=1)
    rel=(tr@ideal/mag**2) if use else 0.
    da=lambda e,f:np.rad2deg(Rotation.from_matrix(e[:3,:3]@f[:3,:3].T).magnitude())
    return dict(shift=np.linalg.norm(tr)*1000.,target=mag*1000.,errmm=np.linalg.norm(tr-ideal)*1000.,
          errdeg=da(A,E),rotdeg=da(A,base),diff=np.median(dist),projection25=np.quantile(dist,.25),projection75=np.quantile(dist,.75),
          ratio=rel,along=rel*mag*1000.,lateral=np.linalg.norm(tr-ideal*rel)*1000.)
@torch.no_grad()
def pose29(n,out,net):
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);bank=realbank(w,z0)
    tasks=tasks_d(n);X=np.concatenate([v[2] for v in tasks])
    cr=ROUTES[n];focus=np.concatenate([v[2] for v in tasks if v[0] in cr[1]])
    RH=[];K0=[];E0=[];M0=[];records=[];ledger=[];pics=[]
    for seed,mode,imgs,ref,K,cmd,receipt in clips29(n):
        ledger.append(receipt);base=lens(n,25,1.,256)[1]
        np.testing.assert_allclose(cmd[0],base,atol=1.e-6)
        for f,pic in enumerate(imgs):
            mask,prior,obs=get_pose(net,bank,K,base,pic,X)
            mats=[cmd[f]];ix=len(records)
            info=dict(scan=n,ix=ix,seed=seed,mode=mode,frame=f,pre=prior,excluded=int(mask.sum()),digest=fingerprint(pic),
                      src_mae=np.abs(pic.astype(float)-ref).mean(),frm_mae=np.abs(pic.astype(float)-imgs[0]).mean())
            records.append(info)
            for k,A,u in obs:
                mats.append(A if A is not None else np.full((4,4),np.nan))
                miss=int(((roi(K,A,X)>0)&~mask).sum()) if A is not None else -1
                RH.append(dict(**info,fit=k,miss=miss,**u,**report29(K,base,cmd[f],A,focus)))
            K0.append(K);E0.append(mats);M0.append(mask);pics.append(pic)
            if f%4==3:
                table(d/'pose.csv',RH);table(d/'frames.csv',records);table(d/'ledger.csv',ledger)
                io.npz_atomic(d/'camera.npz',K=np.stack(K0),E=np.array(E0),blocked=np.stack(M0),pic=np.stack(pics))
                io.put(d/'progress.json',dict(scan=n,count=ix+1,seconds=time.monotonic()-t))
                print('OBSERVE',n,seed,mode,f,ix+1,sum(r0['admit'] for r0 in RH),round(time.monotonic()-t,2),flush=True)
    assert len(RH)==256 and len(records)==128 and len(ledger)==8
    assert len({a['checkpoint'] for a in ledger})==len({a['text'] for a in ledger})==1
    files={p.name:io.sha(p) for p in [*d.glob('*.csv'),d/'camera.npz']}
    io.put(d/'sealed.json',dict(scan=n,files=files,parent=b25(n,'25A2')[2],input=b29(n,'29D0')[2],
          code=io.sha(Path(__file__)),model=SHA,frames=len(records),tasks=len(tasks),seconds=time.monotonic()-t))
    print('DONE',n,len(records),len(RH),flush=True)

@torch.no_grad()
def visibility29(n,out,src):
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    K,U=specs(n);R,V,J=sets(n);route,focus,ends=ROUTES[n];r=R[route]
    F=readrows(verified29(n,src,'frames.csv'));P=readrows(verified29(n,src,'pose.csv'))
    with np.load(verified29(n,src,'camera.npz')) as f:M=f['E'];blocked=f['blocked'];pics=f['pic']
    full=identity29(G,tasks,r);bank={}
    for j,(B,X,v) in tasks.items():
        # All originally proposed additions receive an opportunity on this query.
        # Composite tasks are tested in their complete, jointly guarded context.
        chosen=j in ids(r)
        parent=leave_one(G,tasks,r,j) if chosen else G
        new=full if chosen else fuse([parent,B])
        bank[j]=(parent,new,B,X,v)
    rows=[];pairs=[];priority=[];scores=[];files={}
    for start in range(0,len(F),16):
        I=list(range(start,start+16));z=F[start];seed=int(z['seed']);mode=z['mode']
        assert all(F[i]['mode']==mode and int(F[i]['seed'])==seed and int(F[i]['frame'])==i-start for i in I)
        assert all(fingerprint(pics[i])==F[i]['digest'] for i in I)
        for m,kind in enumerate(['command','src1','pooled']):
            matches={}
            for i in I:
                E=M[i,m];ok=bool(np.isfinite(E).all());err=0.
                if m:
                    q=P[i*2+m-1];assert q['fit']==kind and int(q['ix'])==i and int(q['admit'])==ok
                    err=float(q['err'])
                if ok:cam=calibration(K,E,256,256);refs={}
                for j,(parent,new,B,X,v) in bank.items():
                    meta=dict(scan=n,seed=seed,mode=mode,kind=kind,task=j,main=int(j in focus),in_group=int(j in ids(r)))
                    if ok:
                        if id(parent) not in refs:refs[id(parent)]=render0(cam,parent)
                        a,h=frame28d(K,E,cam,refs[id(parent)],new,blocked[i],X,m)
                    else:a=None;h=dict(count=-1,width=-1.,miss=-1,covered=0,vis=0,color=-1)
                    x=dict(**meta,ix=i,frame=i-start,pose=int(ok),err=err,**h)
                    rows.append(x);matches[j,i]=(x,a)
            for j,(parent,new,B,X,v) in bank.items():
                meta=dict(scan=n,seed=seed,mode=mode,kind=kind,task=j,main=int(j in focus),in_group=int(j in ids(r)))
                options=[]
                for i,k in combinations(I,2):
                    l,a=matches[j,i];y,b=matches[j,k]
                    known=l['pose']*y['pose'];safe=l['covered']*y['covered']
                    threshold=max(1.,2.*np.hypot(l['err'],y['err'])) if known else -1.
                    u=dict(**meta,i=i,k=k,first=i-start,last=k-start,requested=int((i-start,k-start)==(10,15)),
                        pose=known,protected=safe,px=threshold,left=l['count'],right=y['count'],visible=0,shared=0,moving=0,
                        distinguish=0,area=0.,geometry=0,strong=0,depth=0)
                    if known and l['vis'] and y['vis']:
                        res=hidden_gate(a,b,X,threshold)
                        for key in ['visible','shared','moving','distinguish','area','geometry']:u[key]=res[key]
                        u['strong']=hidden_gate(a,b,X,max(4.,threshold))['geometry']
                        u['depth']=sep29([a,b],B,X,Q[int(v['cam'])][-1])['depth']
                    u['passpair']=safe*u['geometry']
                    pairs.append(u)
                    if u['passpair']:options.append(u)
                if options:
                    top=max(options,key=lambda x:(x['area'],x['distinguish'],min(x['left'],x['right']),-x['i'],-x['k']))
                    priority.append(top)
                    if m:
                        use=[top['i'],top['k']];gen=Q[int(v['cam'])][-1]
                        test=score_case(parent,B,X,gen,[(K,M[i,m]) for i in use],[pics[i] for i in use])
                        for a in decode(test):
                            # The selected opportunity alone cannot certify the depth of the scene.
                            scores.append(dict(**meta,i=use[0],k=use[1],**{('joint_mm' if k=='joint' else k):v0 for k,v0 in a.items()}))
                        f=f'profile{start}_{kind}_{j}.npz';io.npz_atomic(d/f,off=OFF,curves=test[0],points=test[1]);files[f]=io.sha(d/f)
        for name,q in [('frames',rows),('pairs',pairs),('selection',priority),('readout',scores)]:
            if q:table(d/(name+'.csv'),q)
        io.put(d/'progress.json',dict(scan=n,start=start,count=len(pairs),profiles=len(scores),seconds=time.monotonic()-t))
        print('ACTUAL',n,seed,mode,len(rows),len(pairs),len(priority),len(scores),round(time.monotonic()-t,2),flush=True)
    assert len(pairs)==8*3*120*len(tasks) and len(rows)==128*3*len(tasks)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,input=b29(n,src)[2],parent=b25(n,'25A2')[2],code=io.sha(Path(__file__)),
        frames=len(rows),pairs=len(pairs),selected=len(priority),profiles=len(scores),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(pairs),len(priority),len(scores),flush=True)
if __name__=='__main__':
    from .r28_occvis import frame28d
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=list(ROUTES),required=True)
    p.add_argument('--out',required=True);p.add_argument('--mode',required=True,choices=['pose','visible']);p.add_argument('--src',default='29D2')
    a=p.parse_args();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    if a.mode=='pose':net=getnet()
    for n in a.scan:
        if a.mode=='pose':pose29(n,a.out,net)
        else:visibility29(n,a.out,a.src)
