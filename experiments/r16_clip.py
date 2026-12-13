"""R16D1,D2. Common chart cropping under parent mesh and Gaussian observations, no GT."""
from .r16_detached import *
from scipy.ndimage import maximum_filter,minimum_filter
import open3d as o

def candidates():
    start,end=np.triu_indices(25,4)
    r,c=np.indices((len(start),len(start))).reshape(2,-1)
    a,b,t,h=start[r],end[r],start[c],end[c]
    take=(b-a)*(h-t)>=64
    return np.stack([a,b,t,h],0)[:,take]
RECT=candidates()

def window(ok,rate,aware):
    # Enumerate every contiguous rectangle once using integral images.
    i,j,k,l=RECT
    def sum2(x):
        c=np.pad(x.cumsum(0).cumsum(1),((1,0),(1,0)))
        return c[j,l]+c[i,k]-c[i,l]-c[j,k]
    legal=sum2((~ok).astype(int))==0
    if not legal.any():return (0,24,0,24),True
    area=(j-i)*(l-k)
    tie=(i+j-24)**2+(k+l-24)**2
    score=area.astype(float)-tie*1.e-6
    if aware:
        # Preserve a path-sized footprint even if all nearby sites are risky.
        score=score/(1.+4.*sum2(rate)/np.maximum(area,1))
    idx=np.where(legal,score,-np.inf).argmax()
    return tuple(RECT[:,idx].tolist()),False

def crop(s,pos,G,aware):
    X=np.stack(list(pos.values())).reshape(-1,3)
    dist=s.scene.compute_distance(o.core.Tensor(X.astype('f4')),nthreads=2).numpy()
    fit=((X>=s.box[0])&(X<=s.box[1])).all(1)&(dist>=.005)
    risk=np.zeros(len(X))
    for c,side,cam,old in s.frames:
        uv,z=v.project(cam['w2c'],cam['K'],X)
        i,j=np.rint(uv).astype(int).T
        active=(i>=0)&(j>=0)&(i<side)&(j<side)
        i,j=i.clip(0,side-1),j.clip(0,side-1)
        h=old[j,i]
        fit&=~active|(np.isfinite(h)&(h<=z+.0002))
        if side==256:
            dep,al=G[c]
            risk+=active*((dep[j,i]>z-.005).astype(float)+10.*np.clip(1.-al[j,i],0.,.10))
    fit=fit.reshape(2,25,25).all(0)
    leak=risk.reshape(2,25,25).max(0)
    ok=fit[1:,1:]&fit[:-1,1:]&fit[1:,:-1]&fit[:-1,:-1]
    rate=np.maximum.reduce([leak[1:,1:],leak[1:,:-1],leak[:-1,1:],leak[:-1,:-1]])
    assert np.isfinite(rate).all()
    (i,j,k,l),fallback=window(ok,rate,aware)
    if not fallback:assert ok[i:j,k:l].all()
    return {key:val[i:j+1,k:l+1].copy() for key,val in pos.items()},topology(j-i,l-k,0),dict(bounds=[i,j,k,l],kept=(j-i)*(l-k),
       eligible=int(ok.sum()),fallback=fallback,mean=float(rate.mean()),current=float(rate[i:j,k:l].mean()),aware=aware)


@torch.no_grad()
def run(n,stage):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    root=folder('R16');d=root/stage/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    q=root/'16C2'/f'scan{n}'
    plan=io.read(io.verified(q/'planned.json',io.read(q/'sealed.json')['plan']))
    with np.load(io.verified(q/'ratings.npz',plan['ratings'])) as z:A=z['A'];X=z['X']
    files={};stats=collections.Counter();ctx={};s=load(n,d)
    G={c:(maximum_filter(np.nan_to_num(s.G.parent[c]['z'],nan=10.,posinf=10.),size=3),minimum_filter(s.G.parent[c]['alpha'],size=3)) for c in IDS}
    for idx,i in enumerate(plan['ix']):
        c=int(A[i,5]);p=d/f'task{i}';p.mkdir(exist_ok=True)
        if c not in ctx:ctx[c]=context(n,c,s)
        task=dict(scan=n,id=i,camera=c,center=A[i,:3].tolist(),attached=False)
        pos=generate(s,A[i])
        assert set(pos)=={'N','F'} and np.max(abs(np.stack([x[12,12] for x in pos.values()])-X[i]))<1e-5
        pos,f,task['crop']=crop(s,pos,G,stage=='16D2')
        stats['fallback']+=int(task['crop']['fallback'])
        stats['shrink']+=int(task['crop']['kept']<576)
        stats['cells']+=task['crop']['kept']
        check={k:audit(s,task,x,f,None,'B',p/k) for k,x in pos.items()}
        survey=dual(s,task,pos,f,check,p,ctx[c])
        for k,r in check.items():
            for reason in r['failures']:stats[k+'_'+reason]+=1
            stats[k]+=int(r['isolated'])
        stats['both']+=int(all(a['isolated'] for a in check.values()))
        for key in ['common','pixel']:stats[key]+=int(survey[key])
        v.write(p/'joint.json',dict(task=task,audit={k:io.sha(p/k/'audit.json') for k in pos},**survey))
        files[str(i)]=io.sha(p/'joint.json')
        if idx%5==0:
            v.write(d/'progress.json',dict(stats=dict(stats),files=files))
            print('DONE_PART',n,idx+1,len(plan['ix']),*[stats[k] for k in ('N','F','both','common','pixel')],round(time.monotonic()-t,2),flush=True)
    v.write(d/'sealed.json',dict(scan=n,stats=dict(stats),files=files,parent=s.seal['parent'],source=io.sha(q/'sealed.json'),
             code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),generation=False))
    print('FAIL',n,dict(stats),flush=True)
    print('DONE',n,len(files),*[stats[k] for k in ('N','F','both','common','pixel')],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    parser.add_argument('--stage',choices=['16D1','16D2'],required=True)
    a=parser.parse_args()
    for n in a.scan:run(n,a.stage)
