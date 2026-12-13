"""17D2. Post-selection area quadrature for each physical source."""
from .r15_support import *
from .r17_evaluate import select
@torch.no_grad()
def run(n):
    torch.set_num_threads(2);t=time.monotonic()
    r=folder('R17');d=r/'17D2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    obs,plane,cloud,refs,sig=loadref(n)
    engine=Engine('cuda',d).fit(cloud)
    rows=[];validation=[];sources={}
    for stage in ['17C1','17B2']:
        base,tag,masks=select(n,stage);sources[stage]=io.sha(base/'sealed.json')
        if stage=='17B2':masks={k:masks[k] for k in ('request','cautious','demand','tilt','net','agree','stable')}
        if stage=='17C1':m,S=tri(tag['parent'])
        total=np.logical_or.reduce(list(masks.values()));start=0
        for rec in tag['splits']:
            label=rec['name'];fn=label+'.npz';end=start+rec['faces'];g=total[start:end]
            flags={k:v[start:end][g] for k,v in masks.items()};start=end
            if not g.any():continue
            with np.load(io.verified(base/fn,tag['files'][fn])) as z:
                X=z['X'][z['F'][g]]*1000.;wt=z['area'][g]
            result=measure(n,d,engine,X,wt,S,refs,obs,plane,cloud)
            meta,cols,order1,order4=result
            validation.append(dict(stage=stage,source=label,**meta))
            for key,mask in flags.items():
                for k,values in [(1,order1),(4,order4)]:
                    sums=(wt*mask)@values
                    rows.append(dict(scan=n,stage=stage,source=label,arm=key,order=k,faces=int(mask.sum()),**dict(zip(cols,sums))))
            table(d/'parts.csv',rows);table(d/'validation.csv',validation)
            print('BLOCK',n,stage,label,len(X),round(time.monotonic()-t,1),flush=True)
    files={q:io.sha(d/q) for q in ['parts.csv','validation.csv','knn-cost.json']}
    io.put(d/'sealed.json',dict(scan=n,files=files,sources=sources,truth=sig,code=io.sha(Path(__file__)),calls=engine.calls,
      peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),sum(q['queries'] for q in validation),round(time.monotonic()-t,2),flush=True)
def measure(n,d,engine,X,wt,S,refs,obs,plane,cloud):
    bary=np.array([[2,2,2],[4,1,1],[1,4,1],[1,1,4]],float)/6
    query=(bary@X).reshape(-1,3)
    print('QUERY',n,len(query),flush=True)
    engine=Engine('cuda',d).fit(cloud)
    dist=engine.kneighbors(query,1,True)[0][:,0]
    sub=np.linspace(0,len(query)-1,min(512,len(query)),dtype=int)
    if not hasattr(engine,'validation_tree'):engine.validation_tree=cKDTree(cloud)
    error=abs(engine.validation_tree.query(query[sub])[0]-dist[sub])
    assert error.max()<1.e-7
    print('CPU_VALID',n,len(sub),error.max(),flush=True)
    vis,_=classify(n,query[sub]*.001)
    delta=0
    for k,l in [('hidden','full_occ'),('all3','occ_all3'),('robust','robust_all3'),('front','before')]:
        delta+=int((strata(T(query[sub]),refs)[k].cpu().numpy()!=vis[l]).sum())
    assert delta<=4
    samples=[];cols=None
    for lo in range(0,len(query),262144):
        p=query[lo:lo+262144];x=T(p)
        mask=domain(p,obs,plane)
        valid=T(mask[0]&mask[1])
        st=strata(x,refs)
        z=T(dist[lo:lo+len(p)]);near=(z<=5)&valid
        parent=T(S.compute_distance(o.core.Tensor(np.ascontiguousarray(.001*p,dtype='f4')),nthreads=2).numpy())*1000.
        fields=dict(total=torch.ones_like(valid),valid=valid,hit5=near,hit10=valid&(z<=10),hit20=valid&(z<=20),
             far=valid&(z>20),novel=near&(parent>5),prior=valid&(parent<=5),free=st['front'],appear=st['seen'],
             supported_hidden=near&st['hidden'],supported_robust=near&st['robust'],
             new_robust=near&st['robust']&(parent>5),new_hidden=near&st['hidden']&(parent>5),
             **st)
        if cols is None:cols=list(fields)
        samples.append(torch.stack(list(fields.values()),1).cpu().numpy())
        if lo%1048576==0:print('QUAD',n,lo,len(query),round(time.monotonic()-t,1),flush=True)
    values=np.vstack(samples).reshape(-1,4,len(cols))
    return dict(queries=len(query),abs_err=float(error.max()),checks=len(sub),vis=delta),cols,values[:,0],values.mean(1)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)
