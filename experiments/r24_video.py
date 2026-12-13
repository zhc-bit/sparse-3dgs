"""24D0: audit the old official video and the measured, held-anchor poses.
The same three photos as 24A, development scenes only. No additional observations.
"""
from .r24_layers import *
from PIL import Image
import hashlib
OLD=(101,137)
MOTION=('positive','negative','stationary')
IDS4=(3,7,11,15)
def key24(seed,mode,frame):return 1000*seed+100*MOTION.index(mode)+frame
def fingerprint(a):return hashlib.sha256(a.tobytes()).hexdigest()
def clips(n):
    p=folder('R1')/'runs'/'dtu_e1'/f'scan{n}'
    feat=io.read(p/'features.json')
    assert feat['stage']=='complete' and feat['ids']==[25,22,28] and tuple(feat['inputs'])==tuple(HASHES[n])
    with np.load(io.verified(p/'features.npz',feat['sha256'])) as f:
        k=f['K'][0].astype(float);a=f['images'][0].copy()
        np.testing.assert_allclose(f['w2c'][0],np.eye(4),atol=1.e-5)
    assert a.shape==(256,256,3)
    scale=256./1200.
    center=np.array([[scale,0,(.5-200)*scale-.5],[0,scale,.5*scale-.5],[0,0,1.]])
    k0,e0=calib(n,25)
    raw=np.diag([1./SCALE,1./SCALE,1.])@k0
    np.testing.assert_allclose(k,center@raw,atol=.0003,rtol=1.e-6)
    r=folder('R3')/'metrics';scene=f'scan{n}'
    for seed in OLD:
        for mode in MOTION:
            d=scoped(r/'interface'/scene/'official'/f'seed{seed}'/mode)
            ident=io.read(d/'complete.json');cfg=ident['identity']
            assert (cfg['entry'],cfg['reference'],cfg['seed'],cfg['motion'])==('official',scene,seed,mode)
            assert cfg['input_sha256']==feat['sha256'] and cfg['reference_sha256']==fingerprint(a)
            g=io.read(io.verified(d/'generated.json',ident['generated']))
            meta=io.read(io.verified(d/'metrics.json',ident['metrics']))
            assert Path(g['folder']).name==g['folder']
            cp=scoped(d/g['folder'])
            for file,h in [('generation.json','generation_sha256'),('conditioning.json','caption_sha256'),('conditioned.npz','conditioned_sha256')]:
                io.verified(cp/file,g[h])
            frames=[]
            for i in range(16):
                with Image.open(cp/f'frames/{i:03d}.png') as im:frames.append(np.asarray(im.convert('RGB')))
            rgb=np.stack(frames)
            assert rgb.shape==(16,256,256,3)
            assert fingerprint(rgb)==meta['frame_digest']==io.read(cp/'generation.json')['frames_sha256']
            cmd=np.tile(np.eye(4),(16,1,1));cmd[:,:3]=np.loadtxt(cp/'camera.txt')[:,7:].reshape(-1,3,4)
            exp=np.tile(np.eye(4),(16,1,1));exp[:,0,3]=np.linspace(0,.38,16)*dict(positive=-1,negative=1,stationary=0)[mode]
            np.testing.assert_allclose(cmd,exp,atol=1.e-9)
            pose=r/'route3/queries'/scene/str(seed)/mode
            h=io.read(pose/'frozen.json')['identity']
            note=io.read(io.verified(pose/'pose.json',h['pose_sha']))
            ref=h['sample'];assert note['identity']['sample']==ref
            assert ref['identity']==cfg and ref['frame_hash']==fingerprint(rgb)
            assert ref['generation']==ident['generated'] and ref['query_receipt']==io.sha(d/'complete.json')
            with np.load(io.verified(pose/'poses.npz',note['archive'])) as f:
                P=f['poses'].astype(float);noise=f['noise']
            assert len(P)==len(noise)==16
            np.testing.assert_array_equal(np.isfinite(P).all((1,2)),np.isfinite(noise))
            np.testing.assert_array_equal(np.isfinite(noise),np.array([x['reason']=='ok' for x in note['checks']]))
            for i in np.flatnonzero(np.isfinite(noise)):
                np.testing.assert_allclose(P[i,3],np.eye(4)[3],atol=1.e-6)
                np.testing.assert_allclose(P[i,:3,:3].T@P[i,:3,:3],np.eye(3),atol=1.e-5)
            tag=dict(seed=seed,mode=mode,reference=fingerprint(a),pixels=fingerprint(rgb),source=feat['sha256'],
                 pose=h['pose_sha'],receipt=ref['query_receipt'],command=io.sha(cp/'camera.txt'),checkpoint=cfg['sha256_checkpoint'])
            yield tag,k,e0,a,cmd,rgb,P,noise
def gap(k,E,z,mask,threshold):
    a=transform(T(k),T(np.eye(4)),T(k),T(E),256,256)
    u,b=warp(a,z);v,c=warp(a,z+.03)
    ok=mask&(b>.01)&(c>.01)&(torch.minimum(u,v)>=0).all(-1)&(torch.maximum(u,v)<255).all(-1)
    dx=(v-u).norm(dim=-1)
    return int(ok.sum()),int((ok&(dx>threshold)).sum()),float(dx[ok].median()) if ok.any() else None
@torch.no_grad()
def run(n,out,prior):
    precision();torch.set_num_threads(2);t=time.monotonic();w,z=scene(n);base=build(w,z['unchanged'])
    d=outdir(n,out);files={};rows=[];receipts=[]
    for tag,k,e,a,cmd,rgb,poses,sig in clips(n):
        seed=tag['seed'];mode=tag['mode'];cam=calibration(k,e,256,256);orig=render(cam,*base)
        mask=(orig['alpha']>=.5)&(orig['depth']>.01);z0=orig['depth']
        assert mask.sum()>10000
        for i in range(16):
            ok=bool(np.isfinite(sig[i]));requested=-cmd[i,0,3]*1000.
            threshold=max(1.,float(sig[i])*2) if ok else 1.
            count,visible,mm=gap(k,cmd[i],z0,mask,threshold)
            err=xx=yy=zz=length=rot=mae=med=cos=None;m=b=0
            if ok:
                p=poses[i];center=-p[:3,3]@p[:3,:3]*1000.
                xx,yy,zz=map(float,center)
                length=float(np.linalg.norm(center))
                rot=float(np.degrees(np.arccos(np.clip((np.trace(p[:3,:3])-1)*.5,-1.,1.))))
                cos=float(xx*np.sign(requested)/length) if abs(requested)>1.e-6 and length>1.e-6 else None
                err=float(sig[i])
                view=render(calibration(k,p@e,256,256),*base)
                valid=(view['alpha']>=.5)&(view['depth']>.01)
                mae=float((view['rgb']-T(rgb[i])/255.).abs().mean(-1)[valid].mean()) if valid.any() else None
                m,b,med=gap(k,p,z0,mask,threshold)
            j=key24(seed,mode,i)
            rows.append(dict(scan=n,seed=seed,motion=mode,frame=i,cam=j,read=int(i in IDS4),valid=int(ok),input_n=int(mask.sum()),
                request=requested,px=err,x=xx,y=yy,z=zz,length=length,cos=cos,rotation=rot,delta=mae,
                threshold=threshold,req_in=count,req_pass=visible,req_median=mm,fit_in=m,fit_pass=b,fit_median=med,
                frame_hash=fingerprint(rgb[i]),change=float(np.abs(rgb[i].astype(float)-a).mean()/255.)))
        name=f'clip{seed}_{mode}.npz';receipts.append(tag)
        io.npz_atomic(d/name,K=k,E=e,images=rgb,actual=poses,request=cmd,error=sig)
        files[name]=io.sha(d/name)
        table(d/'poses.csv',rows)
        io.put(d/'progress.json',dict(scan=n,receipts=receipts,files=files,prior=prior))
        print('POSE',n,seed,mode,int(np.isfinite(sig).sum()),int(np.isfinite(sig[list(IDS4)]).sum()),xx,flush=True)
    assert len(rows)==96 and len(receipts)==6
    files['poses.csv']=io.sha(d/'poses.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=prior,code=io.sha(Path(__file__)),receipts=receipts,
        seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(set(q['frame_hash'] for q in rows)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24D0');a=p.parse_args()
    lock=lock24('24A1')
    for n in a.scan:run(n,a.out,lock)

