"""44A independent additions: rerun the full 36F4 and 37A selection procedures
on the frozen K source triplet. No old pools, masks, evaluation views or scans.
"""
import time,argparse,gc
from pathlib import Path
import torch,numpy as np
from . import r44_real as R,r44_rankrun as rk,r44_place as place
from . import r36_samples as gen,r36_extend as ext,r35_query as query,r36_parallax as par
from . import r37_game as game,r33_order as O,r22_surfel as surf,r35_cap as cap
from .r44_real import P,L,rec,sh
ORIGIN='f3f67d2de3858683f0971ffcadc6b913e0de83e3d36d29ff845fbbd25b997d45'
SIZES=(10160,25401,50803)
NAMES=tuple(game.RULES)+('VotedRandom','PivotGrid')
def meta(*files):
    return R.meta(__file__,*[p.__file__ for p in (rk,place,gen,ext,query,par,game,O,surf,cap)],*files)
def parent(n):
    p=R.location(n,'run1')
    q,y,part=R.load_saved(p)
    X=R.input_data(n,'anchor','Parent',ORIGIN)
    assert y.fingerprint==X.s.fingerprint and all(q['request'][k]==x for k,x in X.req.items())
    return X,part,rec.sha(p/'verified.json')
def charts(X):
    assert (game.H,game.W)==(504,672) and tuple(game.SOURCES)==tuple(rec.INPUTS)
    h,w=game.H,game.W
    y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    xy=torch.stack([x,y],-1).flatten(0,1).float()
    z=[];rows=[]
    for j,(k,e,pts) in enumerate(zip(X.K,X.E,X.obj['xyz'].chunk(3))):
        uv,d=query.uvw35(pts,k,e)
        err=float((uv-xy).abs().max())
        assert len(d)==h*w and torch.isfinite(d).all() and d.min()>.20
        t=sh.numpy(d.reshape(h,w));z.append(t)
        q=X.Z[j];v=q>.01
        rows.append(dict(view=rec.INPUTS[j],max_px=err,low=float(t.min()),high=float(t.max()),
            chart_median=float(np.median(t)),first_median=float(np.median(q)),
            absent=int((~v).sum()),surface_abs_mm=float(1000.*np.abs(t[v]-q[v]).mean())))
    assert max(a['max_px'] for a in rows)<.02,rows
    w=dict(K=X.K,E=X.E,z=np.stack(z),rgb=X.rgb,ids=list(rec.INPUTS))
    return w,rows
def paths(X,w):
    result=[]
    for i,((info,k,e),old) in enumerate(zip(game.paths37(w),X.virtual)):
        a=P.View(f'fan{i:02d}',k,e,504,672,old.role,info['view'])
        assert np.array_equal(old.k,k) and a.source==old.source
        A=P.center(e);B=P.center(old.e)
        delta=float(np.linalg.norm(A-B));assert delta<2.e-6
        angle=float(np.rad2deg(np.arccos(np.clip(e[2,:3]@old.e[2,:3],-1.,1.))))
        result.append((a,dict(index=i,**info,center_diff_mm=1000.*delta,axis_diff_deg=angle)))
    assert len(result)==72
    return result
def bundle(layers,data,z):
    out={'chart':z}
    for k in 'NTF':
        for j,x in enumerate(layers[k]):out[k+str(j)]=sh.numpy(x)
    out.update({'ann_'+k:sh.numpy(x) for k,x in data.items()})
    return out
def expand(info):
    T=lambda a:torch.as_tensor(a,device='cuda').contiguous()
    d={k:tuple(T(info[k+str(j)]) for j in range(5)) for k in 'NTF'}
    a={k[4:]:T(x) for k,x in info.items() if k.startswith('ann_')}
    return d,a
def pathsaved(n,tag):return R.location(n,tag,'44A-pool')
def rank(n,payload,xyz,budget):
    count=len(xyz);assert count>0
    k=min(count,budget)
    origin=game.choose37(n,payload,k)
    ties=np.random.default_rng(370100+n).permutation(count)
    vox=place.partition(xyz)
    orders={};selections={}
    for key in NAMES:
        if key=='Random':s=np.zeros(count)
        elif key=='Short':s=-payload['length'].astype(float)
        elif key=='VotedRandom':s=(payload['Pivot']>0).astype(int)
        elif key=='PivotGrid':s=payload['Pivot']
        else:s=payload[key]
        idx=place.sort(ties,s,vox if key=='PivotGrid' else None)
        orders[key]=idx[:k]
        selections[key]=np.sort(idx[:k])
        if key in origin:np.testing.assert_array_equal(origin[key],selections[key])
    stats=[]
    for key,ix in selections.items():
        stats.append(dict(name=key,budget=budget,count=len(ix),eligible=count,
            grid_cells=len(np.unique(vox[ix])),front_shift_px=float(np.mean(payload['length'][ix])),
            winners=int((payload['Pivot'][ix]>0).sum()),common_pivot=len(np.intersect1d(ix,origin['Pivot'])),
            **{f:float(payload[f][ix].sum()) for f in game.FIELDS}))
    return orders,stats
@torch.no_grad()
def create(n,tag):
    start=R.now()
    X,part,pin=parent(n);w,shape=charts(X);fan=paths(X,w)
    d=pathsaved(n,tag)
    req=dict(scan=n,tag=tag,parent=pin,base=X.s.fingerprint,book=ORIGIN,source=X.req,kind='full36F4',
             camera_count=72,seed=370000+n,draws=16,budgets=list(SIZES),**meta())
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE44POOL',n,rec.sha(d/'verified.json'),flush=True);return
    rec.put(d/'request.json',req)
    rec.table(d/'charts.csv',shape)
    print('CHART44',n,shape,flush=True)
    torch.cuda.reset_peak_memory_stats()
    layers,diag,info=gen.generate36(w,360000+n,'all')
    assert info['behind']==info['picked']>0 and torch.equal(diag['id'],torch.unique(diag['id']))
    count=info['picked']
    raw=bundle(layers,diag,w['z']);rk.pack(d/'pool.npz',**raw)
    loaded=rk.arr(d/'pool.npz');assert L.digest(raw)==L.digest(loaded)
    layers,diag=expand(loaded);N=layers['N']
    assert query.depth_behind(N[0],w).all() and query.depth_behind(layers['T'][0],w).all()
    print('POOL44',n,info,flush=True)
    dev=O.Device(R.location(n,tag,'44A-legacygame'),game.GAME,('collect','game'))
    direct=game.test37(dev)
    perm=game.permutations37(n,count)
    assert perm.shape==(16,count)
    total=perm.new_zeros((len(game.FIELDS),count),dtype=torch.float64)
    cams=[];check=0;tic=R.now()
    for i,(v,details) in enumerate(fan):
        cam,G=R.forward(X.obj,v)
        pkg=surf.fuse([G,N])
        z,met=O.incidence(dev,v.k,v.e,v.height,v.width,pkg,1)
        assert met['changed']<.001*v.height*v.width and met['mean_c']<.0001,met
        a,y=game.reduce37(dev,z,pkg[4].reshape(-1).contiguous(),len(G[0]),count,perm)
        base=game.read36(cam,G)[0].flatten()==0
        miss=y[:,0].bool();filled=y[:,2].bool()
        real=base&(z['aa']>=.5)
        dif=int((real!=filled).sum());old=int((base!=miss).sum())
        assert max(dif,old)<.001*v.height*v.width
        row=dict(scan=n,**details,**met,original_empty=int(base.sum()),analytic_empty=int(miss.sum()),
                 raised=int(filled.sum()),observed=int(real.sum()),mismatch=dif,parent_mismatch=old,
                 **{k:float(x) for k,x in zip(game.FIELDS,a.sum(1))})
        cams.append(row);check+=int(filled.sum());total+=a
        del z,a,y,pkg
        if (i+1)%12==0:print('FAN44',n,i+1,check,round(R.now()-tic,2),flush=True)
    assert check==float(total[4].sum()) and len(cams)==72
    scores=dict(id=sh.numpy(diag['id']),length=sh.numpy(diag['length']),
        **dict(zip(game.FIELDS,sh.numpy(total))))
    table=[];ranking={}
    for budget in SIZES:
        order,summary=rank(n,scores,raw['N0'],budget)
        table+=summary
        for key,idx in order.items():
            if key in ranking:np.testing.assert_array_equal(ranking[key],idx[:len(ranking[key])])
            ranking[key]=idx
    rk.pack(d/'scores.npz',**scores)
    rk.pack(d/'ranking.npz',**ranking)
    rk.pack(d/'fan.npz',K=np.stack([v.k for v,m in fan]),E=np.stack([v.e for v,m in fan]))
    rec.table(d/'votes.csv',cams);rec.table(d/'budgets.csv',table)
    files=['request.json','charts.csv','pool.npz','fan.npz','votes.csv','budgets.csv','scores.npz','ranking.npz']
    stats=dict(source=L.digest(raw),game=dev.sha,reference_error=direct,
        rows=info,voted=int((scores['Pivot']>0).sum()),pivots=check,score_digest=L.digest(scores),
        order_digest=L.digest(ranking),peak=torch.cuda.max_memory_allocated(),seconds=R.now()-start)
    rec.seal(d,req,[d/f for f in files],**stats);rec.verify(d,req)
    print('FINALPOOL44',n,count,stats['voted'],check,round(stats['seconds'],2),rec.sha(d/'verified.json'),flush=True)
def tests():
    n=24;count=11287
    f=np.random.default_rng(401);xyz=f.normal(size=(count,3))*.006
    payload=dict(id=np.arange(count),length=f.integers(1,13,count),**{k:f.integers(0,60,count)/16 for k in game.FIELDS})
    for budget in SIZES:
        o,r=rank(n,payload,xyz,budget)
        assert all(len(np.unique(a))==len(a)==min(count,budget) for a in o.values())
    print('RANK44 reference subsets pass',len(o),len(SIZES))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV)
    p.add_argument('--tag',default='ind1')
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    assert a.tag.isalnum()
    if a.test:tests()
    else:
        assert a.scan
        R.setup()
        for n in a.scan:create(n,a.tag);gc.collect();torch.cuda.empty_cache()
