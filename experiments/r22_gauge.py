"""22A2. Same images, varied list order, gauge anchor, length convention.
Diagnostic outputs stay separate from the actual three-photo estimator.
"""
from .r22_front import *
from itertools import permutations,combinations
from .r6_weak_fast import table

def setup():
    import torch,cv2
    import depth_anything_3.api as api
    cv2.setNumThreads(1)
    da=folder('R4')/'da3';repo=scoped(da/'source-direct')
    assert repo in Path(api.__file__).resolve().parents
    git=lambda *a:subprocess.check_output(['git','-C',str(repo),*a],text=True).strip()
    assert git('rev-parse','HEAD')==base.UPSTREAM_SHA and not git('diff','--name-only','HEAD')
    modelroot=scoped(da/'model')
    for f,h in base.FILES.items():io.verified(scoped(modelroot/f),h)
    torch.manual_seed(601);np.random.seed(601)
    model=api.DepthAnything3.from_pretrained(str(modelroot),local_files_only=True,strict=True).cuda().eval()
    return model,api,torch

def gauge(ids,j,api):
    def norm(ext_t):
        i=ids.index(j)
        a=ext_t @ api.affine_inverse(ext_t[:,i:i+1])
        c=api.affine_inverse(a)[...,:3,3]
        length=(c[:,:,None]-c[:,None,:]).norm(dim=-1).flatten(1).amax(1)
        assert (length>1.e-6).all()
        a=a.clone()
        a[...,:3,3]/=length[:,None,None]
        return a
    return norm

def cases(pool):
    for ids in permutations(pool):
        for j in pool:
            yield 'common',ids,j
        if len(pool)==3:yield 'native',ids,ids[0]
    yield 'repeat',pool,pool[0]
    if len(pool)==3:yield 'native2',pool,pool[0]

def compare(n,pool,bank):
    keys=sorted(bank)
    for a,b in combinations(keys,2):
        ca,va,ja=a;cb,vb,jb=b
        if ca==cb=='common':
            kind='order' if ja==jb else ('anchor' if va==vb else 'mixed')
            if kind=='mixed' and (ja!=va[0] or jb!=vb[0]):continue
        elif va==vb and ja==jb and ca=='common' and cb in ('native','repeat'):
            kind='length' if cb=='native' else 'repeat'
        elif va==vb and ja==jb and ca=='native' and cb=='native2':kind='native_repeat'
        elif ca==cb=='native' and va[0]==vb[0]:kind='native_tail'
        else:continue
        x=bank[a];y=bank[b];ok=(x>0)&np.isfinite(x)&(y>0)&np.isfinite(y)
        x=x[ok].astype(float);y=y[ok].astype(float)
        r=np.median(y/x)
        m,p=np.quantile(np.abs(y-x)*1000.,[.5,.95])
        s,t=np.quantile(np.abs(y-x*r)*1000.,[.5,.95])
        yield dict(scan=n,group=pool,contrast=kind,a=va,anchor_a=ja,b=vb,anchor_b=jb,N=len(x),ratio=float(r),
                   ratio_pct=100*abs(r-1),median=m,p95=p,residual=s,q95=t)
def run(n,out,model,api,torch):
    st=time.monotonic();assert out.isalnum()
    d=folder('R22')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    files={};rows=[];groups={};records=[]
    for pool in [tuple(i for i in VIEWS if i!=k) for k in VIEWS]+[tuple(VIEWS)]:
        bank={}
        for cond,ids,j in cases(pool):
            tag=cond+'_'+'_'.join(map(str,ids))+f'_a{j}'
            f=tag+'.npz'
            if cond.startswith('native'):mode=contextlib.nullcontext()
            else:mode=patch.object(model,'_normalize_extrinsics',side_effect=gauge(ids,j,api))
            with mode:q,rec=predict(n,list(ids),672,1,False,model,api,torch)
            I=np.argsort(q['views']);Z=q['depth_z'][I].copy()
            bank[cond,ids,j]=Z
            io.npz_atomic(d/f,views=np.array(pool),depth=Z,confidence=q['confidence'][I],
                K=q['K_processed'][I],E=q['w2c_input'][I],raw=q['predicted'][I])
            files[f]=io.sha(d/f)
            records.append(dict(scan=n,file=f,cond=cond,anchor=j,order=ids,fit=rec['fit'],
                elapsed=rec['seconds'],peak=rec['peak'],median=rec['median_m']))
            table(d/'order.csv',records);io.put(d/'progress.json',files)
        rows.extend(compare(n,pool,bank))
        table(d/'delta.csv',rows)
        print('GROUP',n,pool,len(records),len(rows),round(time.monotonic()-st,2),flush=True)
    assert len(records)==41
    for f in ['order.csv','delta.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,seed=601,code=io.sha(Path(__file__)),
        front=io.sha(Path(__file__).with_name('r22_front.py')),upstream=base.UPSTREAM_SHA,model=base.FILES,
        torch=torch.__version__,seconds=time.monotonic()-st))
    print('DONE',n,len(records),len(rows),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=SCANS)
    a.add_argument('--out',default='22A2');b=a.parse_args()
    m,api,t=setup()
    for n in b.scan:run(n,b.out,m,api,t)
