"""24C4V. Exact repeat: independent CPU support and distance checks up to the largest test cutoff. Post-lock analysis of new surfaces. Never emit scanner IDs, point labels or poses."""
from .r24_layers import *
from . import r15_support as s
def visibility(points,refs):
    return {k:v.cpu().numpy() for k,v in s.strata(s.T(points),refs).items()}
def dist(parent,p):
    x=s.o.core.Tensor(np.ascontiguousarray(.001*p,dtype='f4'))
    return parent.compute_distance(x,nthreads=2).numpy()*1000.
def audit(n,cam,source,masks,points,scene):
    obs,plane,cloud,refs,engine,tree,parent=scene
    assert points.shape==(H*W,3)
    labels=visibility(points,refs)
    valid=np.logical_and(*s.domain(points,obs,plane))
    edge=np.zeros(len(points),bool)
    edge[np.linspace(0,len(points)-1,2048,dtype=int)]=True
    x=points[valid|edge];distances=engine.kneighbors(x,1,True)[0][:,0]
    # CPU IDs are needed within 5 mm only. Bounding this query never truncates a GPU distance.
    # Check the entire vector through 20 mm and an evenly spaced unbounded sample too.
    near,ids=tree.query(x,k=1,distance_upper_bound=20.000001,workers=3)
    ref=np.linspace(0,len(x)-1,min(256,len(x)),dtype=int)
    far=tree.query(x[ref],k=1,workers=2)[0]
    tol=max(float(np.max(np.abs(np.minimum(near,20.)-np.minimum(distances,20.)))),
            float(np.max(np.abs(far-distances[ref]))))
    assert np.array_equal(near<=5.,distances<=5.)
    assert tol<1.e-7
    online=np.full(len(points),np.inf);online[valid|edge]=distances
    close=valid&(online<=5.);idx=np.full(len(points),-1,np.int64);idx[valid|edge]=ids
    seen=labels['seen'];robust=labels['robust']
    new=np.zeros(len(points),bool)
    actual=new.copy();truly_new=new.copy();supported=new.copy()
    if close.any():
        measurements=cloud[idx[close]]
        new[close]=dist(parent,points[close])>5.
        actual[close]=visibility(measurements,refs)['robust']
        supported[close]=np.logical_and(*s.domain(measurements,obs,plane))
        truly_new[close]=dist(parent,measurements)>5.
    joint=close&robust&new&actual&truly_new&supported
    flags=dict(inside=valid,hit5=close,hit2=valid&(online<=2.),far10=valid&(online>10.),far20=valid&(online>20.),
        robust=robust,front=labels['front'],seen=seen,vrobust=valid&robust,hidden5=close&robust,
        new5=close&new,new_robust=close&robust&new,paired=close&robust&actual,strict=joint,strict2=joint&(online<=2.))
    for k,m in masks.items():
        q=m.reshape(-1);ok=q&valid
        r=dict(scan=n,cam=cam,origin=source,arm=k,N=int(q.sum()),checked=len(x),err=tol,
            **{a:int((q&b).sum()) for a,b in flags.items()},unique5=len(np.unique(idx[close&q])),
            distinct=len(np.unique(idx[joint&q])),distinct2=len(np.unique(idx[joint&q&(online<=2.)])),
            cap20=float(online[ok].clip(0,20).sum()),sum5=float(online[close&q].sum()))
        yield r
@torch.no_grad()
def run(n,out,src,prior):
    start=time.monotonic();precision();torch.set_num_threads(2);d=outdir(n,out)
    q=b24(n,src)[1]
    obs,plane,cloud,refs,sig=s.loadref(n)
    print('REFERENCE',n,len(cloud),flush=True)
    half=io.read(folder('R23')/'23A2M'/f'scan{n}'/'sealed.json')['bank']['half']
    mesh,parent=s.tri(half)
    scene1=(obs,plane,cloud,refs,s.Engine('cuda',d).fit(cloud),s.cKDTree(cloud),parent)
    rows1=[];allowed={'real':set(ADDITIONS[:3]),'null':set(),'wrong':set()}
    for v in TARGETS:
        with np.load(valid24(n,src,f'masks{v}.npz')) as a:
            allm={k:a[k] for k in a.files}
        for name in KINDS:
            masks={k:b for k,b in allm.items() if k.startswith(name+'_') or k in allowed[name]}
            z,c,rgb,k,e=read4(n,v,name,q['act'])
            p=form(z,k,e,rgb)[0][0].double().cpu().numpy()*1000.
            rows1.extend(audit(n,v,name,masks,p,scene1))
        table(d/'support.csv',rows1)
        io.put(d/'progress.json',dict(scan=n,last=v,prior=prior,total=len(rows1)))
        print('SUPPORT',n,v,len(rows1),round(time.monotonic()-start,2),flush=True)
    assert len(rows1)==15*len(TARGETS)
    files={p:io.sha(d/p) for p in ['support.csv','knn-cost.json']}
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),refs=sig,prior=prior,src=src,
        base=half['sha'],seconds=time.monotonic()-start))
    print('DONE',n,len(rows1),max(r['err'] for r in rows1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24C4V');p.add_argument('--src',default='24C1')
    a=p.parse_args();prior=lock24(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)

