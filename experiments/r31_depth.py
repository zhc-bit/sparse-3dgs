"""31A2. Vary the photometric condition without adding physical camera observations.
All inference uses the same three source images, calibration, normalization and weights.
"""
from .r31_cameras import *
from .r24_front import inputs,infer,setup,base
import hashlib
MODES=('raw','fill','shift')
def original31(n):
    w,d,q,h=inputs30(n,'30C2')
    k,e,paths,hashes=inputs(n,list(IDS))
    np.testing.assert_allclose(e,w['E'],atol=1.e-6)
    np.testing.assert_allclose(np.diag([SCALE,SCALE,1.])@k,w['K'],atol=.0003,rtol=1.e-6)
    return (k,e,paths,w['rgb']),hashes,h
def solve(n,out,stage,model,api,pre):
    t=time.monotonic();d=out31(n,out);ref,hashes,h=original31(n)
    src=b31(n,stage);assert src[2]==pre[str(n)] and h==src[1]['source']
    A,baseinfo=infer(n,model,api,ref);z=A['z'][:3].copy();files={};stats=[]
    archive31(d,'three.npz',files,**A)
    def fit(q,k,i,which):
        p=q[k];b,info=infer(n,model,api,ref,(q['K'],q['E'],p))
        assert b['z'].shape==(4,H,W)
        f=which+str(i)+'.npz'
        archive31(d,f,files,**b)
        delta=1000.*(b['z'][:3]-z)
        med,p95=np.quantile(abs(delta),[.5,.95]);ratio=np.median(b['z'][:3]/z)
        r=dict(scan=n,view=i,condition=which,file=f,source=hashlib.sha256(p.tobytes()).hexdigest(),
             uncertain=int(q['uncertain'].sum()),mean=float(abs(delta).mean()),signed=float(delta.mean()),
             median=float(med),p95=float(p95),relative=float(np.median(np.abs(b['z'][:3]-ratio*z))*1000.),
             scale=float(ratio),**info)
        stats.append(r);table(d/'records.csv',stats)
        io.put(d/'progress.json',dict(scan=n,last=r,seconds=time.monotonic()-t,files=files,source=pre))
        print('DEPTH',n,i,which,len(stats),round(float(med),5),round(info['secs'],3),round(time.monotonic()-t,1),flush=True)
        return b
    counts=[]
    for i in range(16):
        with np.load(verified31(n,stage,f'view{i}.npz')) as f:q={k:f[k] for k in f}
        for k in MODES:fit(q,k,i,k)
    for i in (0,12):
        with np.load(verified31(n,stage,f'view{i}.npz')) as f:q={k:f[k] for k in f}
        b=fit(q,'raw',i,'repeat')
        with np.load(d/f'raw{i}.npz') as a:
            for k in ['K','E','rgb']:np.testing.assert_array_equal(a[k],b[k])
            for j,label in [(slice(0,3),'source'),(3,'query')]:
                e=np.abs(b['z'][j]-a['z'][j])*1000.
                counts.append(dict(scan=n,view=i,side=label,median=float(np.median(e)),p95=float(np.quantile(e,.95)),
                     max=float(e.max()),over5=int((e>5.).sum()),num=e.size))
    assert len(stats)==50 and len(counts)==4
    table(d/'repeat.csv',counts)
    for f in ['records.csv','repeat.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,source=pre,images=hashes,code=io.sha(Path(__file__)),
           model=base.FILES,upstream=base.UPSTREAM_SHA,version=torch.__version__,start=baseinfo,ref=base.REF_VIEW,
           modes=MODES,seconds=time.monotonic()-t,peak=max(r['peak'] for r in stats)))
    print('DONE',n,len(stats),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31A2');p.add_argument('--src',default='31A1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    pre=lock31(a.src);model,api,_=setup();precision();torch.set_num_threads(2)
    for n in a.scan:solve(n,a.out,a.src,model,api,pre)