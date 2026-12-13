"""24D1: exact same declared fourth-camera image extent on replay, real-time sequence and controls."""
from .r24_video import *
from .r24_front import infer,originals,setup
BLOCKS=('play','reverse','first','replay','command','command_replay')
X0=(W-H)//2
def layout():
    f=H/256.
    return np.array([[f,0.,X0+.5*f-.5],[0.,f,.5*f-.5],[0.,0.,1.]])
def expand(preview,content):
    canvas=preview.copy()
    canvas[:,X0:X0+H]=cv2.resize(content,(H,H),interpolation=cv2.INTER_LINEAR)
    return canvas
def evidence(G,e,K,k,content):
    base=render(calibration(K,e,H,W),*G)
    full=bytes_rgb(base).cpu().numpy()
    uv=bytes_rgb(render(calibration(k,e,256,256),*G)).cpu().numpy()
    return full,uv,expand(full,uv)
def stream(n,prior,data='24D0'):
    d,q,h=b24(n,data);assert prior[str(n)]==h
    for seed in OLD:
        for mode in MOTION:
            with np.load(valid24(n,data,f'clip{seed}_{mode}.npz')) as f:
                k=f['K'];E=f['E'];rgb=f['images'];actual=f['actual'];request=f['request']
            K=layout()@k
            np.testing.assert_allclose(K[:2,:2],calib(n,25)[0][:2,:2],atol=.0003,rtol=1.e-6)
            for i in IDS4:
                cam=key24(seed,mode,i)
                valid=bool(np.isfinite(actual[i]).all())
                fields=dict(scan=n,cam=cam,seed=seed,motion=mode,frame=i,valid=int(valid))
                for layer in ('fit','request'):
                    if layer=='fit' and not valid:
                        for s in BLOCKS[:4]:yield dict(**fields,arm=s,pose=layer,used=0,source=-1),None
                        continue
                    parts=(('play',i),('reverse',18-i),('first',3),('replay',-1)) if layer=='fit' else (('command',i),('command_replay',-1))
                    e=(actual[i] if layer=='fit' else request[i])@E
                    for name,j in parts:
                        yield dict(**fields,arm=name,pose=layer,used=1,source=j),(K,e,k,rgb[j] if j>=0 else None)
def run(n,out,model,api,prior):
    st=time.monotonic();torch.set_num_threads(2);precision();cv2.setNumThreads(1)
    d=outdir(n,out);w,z=scene(n);G=build(w,z['unchanged'])
    orig=originals(n);base=depth(n,'base')[:3];files={};records=[];index={};view=None
    for meta,info in stream(n,prior):
        x=dict(**meta,file='',pixels='',key='',duplicate=0,seconds=0.,peak=0,median=None,p95=None,shape=None,scale_error_pct=None,mae=None)
        if info is not None:
            K,e,k,data=info
            token=fingerprint(np.concatenate([K.ravel(),e.ravel()]).astype('f8'))
            if token!=view:
                canvas,original,reference=evidence(G,e,K,k,data);view=token
            frame=expand(canvas,data) if data is not None else reference
            sig=fingerprint(frame)
            key=hashlib.sha256((token+sig).encode('ascii')).hexdigest()
            if key in index:
                old=index[key];x.update({v:old[v] for v in ('file','median','p95','shape','scale_error_pct','mae')})
                x['duplicate']=1
            else:
                A,r=infer(n,model,api,orig,(K,e,frame))
                name=f"v{meta['cam']}_{meta['arm']}.npz"
                io.npz_atomic(d/name,**A)
                files[name]=io.sha(d/name)
                diff=1000.*(T(A['z'][:3])-base)
                med,p95=torch.quantile(diff.abs(),T([.5,.95]))
                x.update(file=name,seconds=r['secs'],peak=r['peak'],median=float(med),p95=float(p95),
                    shape=float(signal(T(A['z']),base,z['unchanged']).abs().median()),scale_error_pct=r['scale_error_pct'],
                    mae=float(np.abs(frame.astype('f')-reference).mean()/255.))
                index[key]=x
            x.update(pixels=sig,key=key)
        records.append(x)
        if meta['arm']==BLOCKS[-1]:
            table(d/'readout.csv',records)
            io.put(d/'progress.json',dict(scan=n,cam=meta['cam'],prior=prior,files=files))
            print('INFER',n,meta['cam'],len(records),len(index),round(time.monotonic()-st,2),flush=True)
    assert len(records)==144 and all(r['used'] or r['pose']=='fit' for r in records)
    files['readout.csv']=io.sha(d/'readout.csv')
    io.put(d/'sealed.json',dict(scan=n,prior=prior,files=files,code=io.sha(Path(__file__)),model=io.sha(Path(__file__).with_name('r24_front.py')),
        baseline=b24(n,'24A2')[2],seconds=time.monotonic()-st,unique=len(index)))
    print('DONE',n,len(records),len(index),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24D1')
    a=p.parse_args();prior=lock24('24D0');model,api,_=setup()
    for n in a.scan:run(n,a.out,model,api,prior)

