"""27F. Evaluate camera recovery across render, real and generated domains.
No held-out evaluation view. Never use a fitted video camera as a reference label.
"""
from .r27_pose import *
from .r23_pool import META,PAIRS
from PIL import Image

def extra27(n,v):
    assert v in TARGETS
    d=folder('R23')/'23A0'/f'scan{n}';name=f'{v:06d}.png'
    h=io.read(d/'sealed.json')['files'][name]
    assert h==META[str(n)][str(v)][0]
    with Image.open(io.verified(d/name,h)) as im:x=np.asarray(im.convert('RGB'))
    assert x.shape==(1200,1600,3)
    return cv2.resize(x[:,200:1400],(256,256),interpolation=cv2.INTER_AREA)
def reference27(n):
    p=folder('R1')/'runs'/'dtu_e1'/f'scan{n}'
    with np.load(io.verified(p/'features.npz',io.read(p/'features.json')['sha256'])) as f:a=f['images'][0].copy()
    assert hashlib.sha256(a.tobytes()).hexdigest()==b24(n,'24D0')[1]['receipts'][0]['reference']
    return a
def center27(K,E):
    y,x=np.mgrid[120:136:3,120:136:3];uv=np.stack([x.ravel(),y.ravel()],1)
    return np.concatenate([undo(K,E,uv,np.full(len(uv),z)) for z in (.65,.85,1.05)],0)
def offset27(base,A):
    if A is None:return np.full(3,np.nan)
    ctr=lambda P:-P[:3,3]@P[:3,:3]
    return 1000.*base[:3,:3]@(ctr(A)-ctr(base))
def sep27(K,base,A):
    if A is None:return -1.
    X=center27(K,base);u,z=project(K,base,X);p,q=project(K,A,X)
    Y=undo(K,base,u,z+.03)
    good=(q>.05)&(p.min(1)>1.)&(p.max(1)<254.)
    if good.sum()<3:return -1.
    return float(np.median(np.linalg.norm((p-project(K,A,Y)[0])[good],axis=1)))
def metric(K,E,A):
    if E is None or A is None:return (-1.,-1.,-1.)
    return measured(center27(K,E),K,E,A)
def recovery(net,n,G,real,sift,method,K,init,img,X):
    if method=='dense':
        A,st=estimate(net,K,init,img,G,X)
        return A,st['points'],st['valid'],st['check'],st['err']
    area=cv2.dilate(roi(K,init,X),np.ones((55,55),'u1'))
    cv2.setRNGSeed(2705)
    A,st=outside_pose(img,K,area,real,sift)
    return A,st['distinct'],st['held'],st['check'],-1.
@torch.inference_mode()
def run(n,out,net,mode):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2);t=time.monotonic()
    d=out27(n,out);w,z0,G,Q=seed_scene(n);records=[];cameras=[];images={}
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.02)
    real=source_features(w,z0,sift)
    def test(domain,v,seed,move,i,method,start,K,base,plan,init,img,target,proxy=None):
        X=center27(K,init)
        A,pts,supported,held,err=recovery(net,n,G,real,sift,method,K,init,img,X)
        # Evaluation-only references first accessed after the solve. Always label proxies separately.
        px,mm,deg=metric(K,target,A);pp,pm,pd=metric(K,proxy,A)
        look=metric(K,plan,A);shift=offset27(base,A);cmd=offset27(base,plan)
        row=dict(scan=n,domain=domain,cam=v,seed=seed,motion=move,frame=i,method=method,start=start,
                  image=hashlib.sha256(img.tobytes()).hexdigest(),idx=len(records),admit=int(A is not None),points=pts,
                  held=held,supported=supported,err=err,coarse_px=metric(K,target,init)[0],
                  truth_px=px,truth_mm=mm,truth_deg=deg,plan_px=look[0],plan_mm=look[1],
                  proxy_px=pp,proxy_mm=pm,proxy_deg=pd,proxy_ok=int(proxy is not None),
                  command_x=cmd[0],motion_x=shift[0],motion_y=shift[1],motion_z=shift[2],
                  spread=sep27(K,base,A),spread_cmd=sep27(K,base,plan),spread_proxy=sep27(K,base,proxy))
        records.append(row);cameras.append(A if A is not None else np.full((4,4),np.nan))
    def save(v):
        table(d/'recovery.csv',records)
        io.npz_atomic(d/'fitted.npz',camera=np.stack(cameras))
        io.put(d/'progress.json',dict(scan=n,step=v,n=len(records)))
        print('F27',n,mode,v,len(records),sum(x['admit'] for x in records),round(time.monotonic()-t,1),flush=True)
    if mode=='real':
        angles={v:lens(n,v,1.,256) for v in TARGETS}
        images={v:extra27(n,v) for v in TARGETS}
        swap={a:b for u,v in PAIRS for a,b in [(u,v),(v,u)]}
        for v in TARGETS:
            K,E=angles[v];j=swap[v];L,P=angles[j]
            # Account for intrinsics shifts in paired negative controls.
            remap=cv2.warpPerspective(images[j],K@np.linalg.inv(L),(256,256),flags=cv2.INTER_LINEAR)
            synth=picture(render0(calibration(K,E,256,256),G))
            for domain,img,target in [('photo',images[v],E),('synth',synth,E),('mismatch',remap,P)]:
                for side in [0,1]:
                    for method in ['dense','sparse']:
                        test(domain,v,0,'real',side,method,['minus','plus'][side],K,E,E,perturb(E,side),img,target)
            save(v)
        assert len(records)==96
    else:
        ref=reference27(n)
        for seed in OLD:
            for motion in MOTION:
                q=registry(n,seed,motion);K,E=q['K'],q['E']
                for i in IDS4:
                    cmd=q['request'][i];plan=cmd@E
                    mini=cmd.copy();mini[:3,3]*=.12
                    frame=q['images'][i]
                    synth=picture(render0(calibration(K,plan,256,256),G))
                    fit0=q['actual'][i]@E if np.isfinite(q['error'][i]) else None
                    for domain,img,target,proxy in [('video',frame,None,fit0),('repeat',ref,E,None),('command',synth,plan,None)]:
                        for start,init in [('zero',E),('short',mini@E),('full',plan)]:
                            test(domain,25,seed,motion,i,'dense',start,K,E,plan,init,img,target,proxy)
                        test(domain,25,seed,motion,i,'sparse','zero',K,E,plan,E,img,target,proxy)
                save(str(seed)+motion)
        assert len(records)==288
    files={f:io.sha(d/f) for f in ('recovery.csv','fitted.npz')}
    io.put(d/'sealed.json',dict(scan=n,files=files,mode=mode,total=len(records),model=SHA,
            history=b24(n,'24D0')[2],seconds=time.monotonic()-t,code=io.sha(Path(__file__))))
    print('DONE',n,mode,len(records),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',required=True,choices=['real','video']);a=p.parse_args();net=getnet()
    for n in a.scan:run(n,a.out,net,a.mode)
