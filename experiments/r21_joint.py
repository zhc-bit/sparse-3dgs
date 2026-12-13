"""21D1. Post-freeze joint correctness and occlusion transfer. Publish aggregates only."""
from .r21_bound import *
from .r15_support import loadref,Engine,domain,cKDTree

def score(n,d,targets):
    data,hash0=saved(n,'R20','20D2')
    A=data['both_buffer'].cpu().numpy();meshes={'both_buffer':A};history={'both_buffer':hash0}
    audit=[]
    for src in targets:
        name=f'scan{n}';q=folder('R21')/src/name
        if (q/'actual'/'verified.json').exists():
            values,hs=saved(n,'R21',src)
        else:
            a=io.read(q/'sealed.json')
            assert a['source']==io.sha(folder('R21')/a['stage']/name/'sealed.json')
            with np.load(io.verified(q/'hits.npz',a['files']['hits.npz'])) as z:
                values={k:to(z[k]).double() for k in z.files}
            hs=io.sha(q/'sealed.json')
        history[src]=hs
        for k,v in values.items():
            if k in meshes:
                audit.append(check(n,k,to(meshes[k]),v));continue
            meshes[k]=v.cpu().numpy()
    if audit:table(d/'compare.csv',audit)
    R,Y,weak,_,held=rays(n);Y=Y.astype(float);N=len(Y)
    M=np.stack(list(meshes.values()));assert M.shape==(len(meshes),N) and not np.isnan(M).any()
    assert not ((~np.isfinite(M))&np.isfinite(M[:1])).any()
    groups,checks=score_groups(n,R,Y,weak,A)
    obs,plane,cloud,_,signature=loadref(n);engine=Engine('cuda',d).fit(cloud)
    z=np.isfinite(M);change=(M!=M[:1])&z
    active=change.copy();active[0]=z[0]
    i,j=np.nonzero(active);pts=np.stack([j.astype(float),M[i,j]],axis=1)
    uq,inv=np.unique(pts,axis=0,return_inverse=True);inv=inv.reshape(-1)
    assert np.array_equal(uq[inv],pts)
    ids=np.r_[np.arange(N),uq[:,0].astype('i8')]
    depth=np.r_[Y,uq[:,1]]
    X=R[ids,:3].astype(float)*1000.+R[ids,3:].astype(float)*depth[:,None]
    valid,above=domain(X,obs,plane)
    dist=engine.kneighbors(X,1,True)[0][:,0]
    sub=np.arange(0,len(X),149);err=float(np.max(abs(cKDTree(cloud).query(X[sub])[0]-dist[sub])))
    assert err<1.e-7
    scan=valid&above;close=scan&(dist<=5.)
    near=np.zeros_like(M,dtype=bool);near[i,j]=close[N:][inv];near|=(M==M[:1])&near[:1].copy()
    scope=np.zeros_like(M,dtype=bool);scope[i,j]=scan[N:][inv];scope|=(M==M[:1])&scope[:1].copy()
    obj=close[:N];a=abs(A-Y);known=np.isfinite(A);sa=near[0]
    joint=obj&sa&(a<=5)
    masks=dict(all=groups['all'],object=obj,low=~above[:N],outside=above[:N]&~valid[:N],
      far=scan[:N]&~obj,hidden=obj&groups['robust_all3'],visible=obj&groups['crop_visible'],
      wider=obj&groups['new_visible'],ambiguous=obj&groups['uncertain'],weak=weak)
    assert np.all(np.stack([masks[k] for k in ('object','low','outside','far')]).sum(0)==1)
    rows=[]
    for ii,(key,Z) in enumerate(meshes.items()):
        e=abs(Z-Y);gain=np.minimum(a,200)-np.minimum(e,200)
        changed=z[ii]&(~known|((np.where(z[ii],Z,0.)-np.where(known,A,0.)) < -.0001))
        fill=changed&~known
        ok=obj&near[ii]&(e<=5)
        save=(~joint)&ok;hurt=joint&~ok
        counts=dict(prior=joint,now=ok,won=save,lost=hurt,repair=save&known,filled=fill,
           filled5=fill&(e<=5),fillscan=fill&near[ii],filljoint=fill&ok,valid=fill&scope[ii],
           fixed5=(a>5)&(e<=5),loss5=(a<=5)&(e>5),oldmiss=~known,
           late_fixed=(a>20)&known&(A>Y)&(e<=20),loss20=(a<=20)&(e>20),
           win20=(a>20)&(e<=20),false_front=(Z<Y-20)&(A>=Y-20))
        for part,m in masks.items():
            r=dict(scan=n,arm=key,part=part,n=N,m=int(m.sum()),mass=float(gain[m].sum()/N),
               from_miss=float(gain[m&~known].sum()/N),from_hit=float(gain[m&known].sum()/N),
               L=float(np.minimum(e[m],200.).mean()) if m.any() else None)
            for label,v in counts.items():r[label]=int((v&m).sum())
            r.update(netjoint=r['won']-r['lost'],net5=r['fixed5']-r['loss5'])
            assert r['now']-r['prior']==r['netjoint'] and r['won']==r['repair']+r['filljoint']
            rows.append(r)
        if ii%10==0:table(d/'joint.csv',rows);print('JOINT',n,key,ii,len(rows),flush=True)
    table(d/'joint.csv',rows)
    return dict(scan=n,reference=hash0,history=history,targets=held,truth=signature,checks=checks,queries=len(X),unique=len(uq),
       comparisons=len(audit),cpu_query=len(sub),cpu_error=err,code=io.sha(Path(__file__)),files={f:io.sha(d/f) for f in
          ['joint.csv','knn-cost.json']+(['compare.csv'] if audit else [])})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='21D1');p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--stages',nargs='+',default=['21B2','21C3d','21C3c','21C2bpair'])
    a=p.parse_args();torch.set_num_threads(2)
    for n in a.scan:
        d=folder('R21')/a.out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
        if (d/'sealed.json').exists():raise FileExistsError(d)
        start=time.monotonic();r=score(n,d,a.stages);r['seconds']=time.monotonic()-start;io.put(d/'sealed.json',r)
        print('DONE',n,r['queries'],r['comparisons'],r['cpu_error'],round(r['seconds'],2),flush=True)
