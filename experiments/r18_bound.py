"""18A. Evaluation only. Optimistic capacity by operation and observation support.
No per-ray targets, candidate ids, or oracle predictions are exported.
"""
from .r17_direct import *
from .r15_support import loadref,Engine,domain,cKDTree

def reduce_min(ids,v,n):
    a=torch.full((n,),torch.inf,device='cuda',dtype=torch.float64)
    return a.scatter_reduce_(0,ids,v.double(),reduce='amin',include_self=True)
def library(n,source,rays0):
    p,t,m=select(n,source);x,f=new_scene(p,t,m['union'])
    assert m['union'].all() and len(f)==len(m['union'])
    return scene(x,f),m,io.sha(p/'sealed.json')

@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2)
    r=folder('R18');d=r/'18A'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    R,y,weak,_,held=rays(n);N=len(y);Y=to(y.astype(float))
    target=folder('R17');bank=target/'6F17D3/frozen.json'
    parent0=io.read(bank)[d.name]['x_pair_mix'];ref,sha=cleanref(n,parent0)
    np.testing.assert_array_equal(y,ref['gt'])
    a=ref['x_pair_mix'];A=to(a);E=abs(A-Y);first=E.clamp(max=200)
    actual=target/'17D3'/d.name/'actual';direct=io.read(actual/'verified.json')
    assert direct['bank']==io.sha(bank)
    with np.load(io.verified(actual/'hits.npz',direct['files']['hits.npz'])) as q:
        data={k:abs(to(q[k])-Y) for k in ['front','hybrid','request','tilt']}
    masks,checks=score_groups(n,R,y.astype(float),weak,a)
    obs,plane,cloud,_,sig=loadref(n)
    engine=Engine('cuda',d).fit(cloud)
    X=R[:,:3].astype(float)*1000.+R[:,3:].astype(float)*y[:,None]
    D=engine.kneighbors(X,1,True)[0][:,0]
    delta=abs(cKDTree(cloud).query(X[::101])[0]-D[::101]).max()
    assert delta<1.e-7
    obj=np.logical_and(*domain(X,obs,plane))&(D<=5)
    regions={k:to(masks[k]) for k in ['all','weak','full_occ','robust_all3','crop_visible','new_visible','full_out']}
    regions['object']=to(obj)
    assert obj.sum()==int(next(x['m'] for x in __import__('csv').DictReader(open(target/'17E'/d.name/'regions.csv')) if x['part']=='object'))
    regions.update(miss=~A.isfinite(),early=A<Y-20,late=A.isfinite()&(A>Y+20),fine=E<=5,mid=(E>5)&(E<=20))
    for k in ('weak','full_occ','robust_all3','miss','crop_visible','new_visible','early','late','fine','mid'):
        regions['obj_'+k]=regions['object']&regions[k]
    data['parent']=E
    trials={k:E.clone() for k in ['union','real','request']}
    rows=[];audit=[];sources={};allbest=E.clone()
    for source in ['parent','17B2','17C1','17G1']:
        if source=='parent':
            mesh,S=tri(parent0);m=None
        else:
            S,m,sources[source]=library(n,source,R)
        rid,f,z=hits(S,R)
        Z=to(z);j=to(rid);q=to(f);dist=abs(Z-Y[j])
        lo=reduce_min(j,Z,N)
        u=cast(S,R)[0];u=to(np.where(np.isfinite(u),u,np.inf))
        missed=int((u.isfinite()!=lo.isfinite()).sum())
        off=int(((abs(u-lo)>.1)&u.isfinite()&lo.isfinite()).sum())
        audit.append(dict(scan=n,source=source,count=N,hits=len(z),missed=missed,off=off))
        assert missed==0 and off==0,(source,missed,off)
        if source=='parent':
            assert not torch.any((u.isfinite()!=A.isfinite())|(abs(u-A)>.1))
            old=reduce_min(j,dist,N);allbest=old.clone()
            data.update(reorder=old,move3=(E-3).clamp_min(0.),reorder3=(old-3).clamp_min(0.),
                 remove_all_early=torch.where(A<Y,0.,E))
        else:
            anybest=reduce_min(j,dist,N)
            allbest=torch.minimum(allbest,anybest)
            for k in trials:
                eligible=to(m[k])[q]&(Z<=A[j])
                alone=reduce_min(j[eligible],dist[eligible],N)
                trials[k]=torch.minimum(trials[k],alone)
                data[source+'_'+k]=torch.minimum(E,alone)
            for k,x in trials.items():data['upto_'+source+'_'+k]=x.clone()
        table(d/'checks.csv',audit)
        print('ENUM',n,source,len(z),missed,off,round(time.monotonic()-t,1),flush=True)
        del S
    for k,x in trials.items():data['add_'+k]=x
    data.update(choose_all=allbest,choose_all3=(allbest-3).clamp_min(0.),
        ideal_add=torch.where(A>=Y,0.,E))
    for key,x in data.items():
        assert not x.isnan().any()
        loss=x.clamp_max(200);gain=first-loss
        if key not in ['request','hybrid','front','tilt']:assert float(gain.min())>=-.1
        features=torch.stack([loss,gain,data['request'].clamp_max(200)-loss,x.clamp_max(5.),x.clamp_max(20.),
            ((E>20)&(x<=20)).double(),((E<=20)&(x>20)).double(),((E>5)&(x<=5)).double()],1)
        for part,v in regions.items():
            count=int(v.sum())
            L,g,de,c5,c20,save,harm,s5=features[v].sum(0).cpu().tolist()
            rows.append(dict(scan=n,op=key,part=part,n=N,m=count,L=L/count if count else None,mass=L/N,
                gain=g/N,over_request=de/N,cap5=c5/N,cap20=c20/N,save=int(save),hurt=int(harm),save5=int(s5)))
        print('BOUND',n,key,round(float(loss.mean()),6),round(float(gain.mean()),6),flush=True)
    table(d/'capacity.csv',rows)
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),held=held,sources=sources,bank=io.sha(bank),
        reference=sha,truth=sig,checks=checks,nearest_error=float(delta),seconds=time.monotonic()-t,
        files={k:io.sha(d/k) for k in ['knn-cost.json','capacity.csv','checks.csv']}))
    print('DONE',n,len(data),len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,required=True,nargs='+',choices=NS)
    for n in a.parse_args().scan:run(n)
