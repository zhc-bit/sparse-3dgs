"""16C4. Post-seal support by actual physical state, with abstentions."""
from .r15_support import *
def report(n,d,rows,pl):
    data={};stats=[]
    for r in rows:
        if r['order']==4:data.setdefault(r['id'],{})[r['mode']]=r
    assert sorted(data)==sorted(pl['ix'])
    for policy,keys in [('union',pl['ix']),*pl['orders'].items()]:
        assert len(keys)==len(set(keys))
        for group in ('all','safe','both','joint','pixel'):
            selected=[(i,data[i]) for i in keys if group=='all' or any(x[group] for x in data[i].values())]
            def close(r):return r['hit5']>.5*r['valid']
            def far(r):return r['hit10']<.5*r['valid']
            valid=[u for i,u in selected if all(r['valid']>.5*r['total'] for r in u.values())]
            good=sum((close(u['N']) and far(u['F'])) or (close(u['F']) and far(u['N'])) for u in valid)
            for mode in ('N','F'):
                s=[u[mode] for i,u in selected if group!='safe' or u[mode]['safe']]
                row=dict(scan=n,policy=policy,group=group,mode=mode,budget=len(keys) if policy=='union' else 20,selected=len(keys),
                         instances=len(s),any_valid=sum(r['valid']>0 for r in s),
                         new_any=sum(r['new_robust']>0 for r in s),valid_both=len(valid),exclusive=good)
                for k in ('total','valid','hit5','hit10','hit20','far','prior','novel','supported_hidden','supported_robust','new_robust','free'):
                    row[k]=sum(r[k] for r in s)
                stats.append(row)
                if policy=='union' and group in ('all','both','pixel'):
                    print('STAT',n,group,mode,len(s),row['any_valid'],row['new_any'],len(valid),good,*[round(row[k],2) for k in ['total','valid','hit5','new_robust','far']],flush=True)
    table(d/'strategies.csv',stats)
@torch.no_grad()
def run(n,stage,output):
    root=folder('R16');d=root/output/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    t=time.monotonic();torch.set_num_threads(2)
    src=root/stage/f'scan{n}';tag=io.read(src/'sealed.json')
    base=root/'16C2'/f'scan{n}';pl=io.read(io.verified(base/'planned.json',io.read(io.verified(base/'sealed.json',tag['source']))['plan']))
    assert set(map(int,tag['files']))==set(pl['ix'])
    actions=[]
    for i in pl['ix']:
        p=src/f'task{i}'
        q=io.read(io.verified(p/'joint.json',tag['files'][str(i)]))
        assert q['task']['id']==i
        checks={k:io.read(io.verified(p/k/'audit.json',q['audit'][k])) for k in ('N','F')}
        for key,r in checks.items():
            actions.append(dict(stage=stage,id=i,mode=key,safe=r['isolated'],both=all(z['isolated'] for z in checks.values()),
               ideal=bool(r['ideal']),joint=q['common'],pixel=q['pixel'],area=r['area_mm2'],path=str(p/key/'patch.ply'),sha=r['patch']))
    if not actions:
        report(n,d,[],pl)
        v.write(d/'sealed.json',dict(scan=n,source=io.sha(src/'sealed.json'),code=io.sha(Path(__file__)),points=0,triangles=0,
                files={'strategies.csv':io.sha(d/'strategies.csv')},empty=True,seconds=time.monotonic()-t))
        print('DONE',n,0,'empty',flush=True);return
    m,S=tri(tag['parent'])
    obs,plane,cloud,refs,sig=loadref(n)
    print('SOURCE',n,len(actions),len(cloud),flush=True)
    pieces=[];ids=[];area=[]
    for i,a in enumerate(actions):
        obj=o.io.read_triangle_mesh(str(io.verified(scoped(a['path']),a['sha'])))
        X=np.asarray(obj.vertices)[np.asarray(obj.triangles)]*1000
        w=np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1)*.5
        np.testing.assert_allclose(w.sum(),a['area'],rtol=1.e-5)
        pieces.append(X);area.append(w);ids.append(np.full(len(w),i))
    X=np.concatenate(pieces);idx=np.concatenate(ids);wt=np.concatenate(area)
    # Original centroid compared with one centroid per child in a uniform four-way subdivision.
    bary=np.array([[2,2,2],[4,1,1],[1,4,1],[1,1,4]],float)/6
    query=(bary@X).reshape(-1,3)
    print('QUERY',n,len(query),flush=True)
    engine=Engine('cuda',d).fit(cloud)
    dist=engine.kneighbors(query,1,True)[0][:,0]
    sub=np.linspace(0,len(query)-1,min(4096,len(query)),dtype=int)
    error=abs(cKDTree(cloud).query(query[sub])[0]-dist[sub])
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
    rows=[]
    for order,vals in [(1,values[:,0]),(4,values.mean(1))]:
        sums=np.stack([np.bincount(idx,weights=wt*z,minlength=len(actions)) for z in vals.T],1)
        for i,a in enumerate(actions):
            row=dict(scan=n,order=order,**{k:y for k,y in a.items() if k not in ['path','sha']},**dict(zip(cols,sums[i])))
            assert abs(row['total']-row['area'])<1.e-4*row['total']
            rows.append(row)
        for key in ['safe','joint','pixel']:
            for mode in ['N','F']:
                g=[r for r in rows if r['order']==order and r[key] and r['mode']==mode]
                if not g:continue
                vals0=[sum(r[k] for r in g) for k in ['total','valid','hit5','novel','new_robust','new_hidden','far','free']]
                print('AREA',n,order,key,mode,len(g),*[round(e,2) for e in vals0],flush=True)
    table(d/'support.csv',rows)
    report(n,d,rows,pl)
    v.write(d/'sealed.json',dict(scan=n,truth=sig,source=io.sha(src/'sealed.json'),code=io.sha(Path(__file__)),cpu_error=float(error.max()),
      crosscheck=len(sub),visibility_deltas=delta,points=len(query),triangles=len(idx),calls=engine.calls,seconds=time.monotonic()-t,
      files={k:io.sha(d/k) for k in ['support.csv','strategies.csv','knn-cost.json']},peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    parser.add_argument('--stage',default='16C3');parser.add_argument('--out',default='16C4')
    a=parser.parse_args()
    for n in a.scan:run(n,a.stage,a.out)
