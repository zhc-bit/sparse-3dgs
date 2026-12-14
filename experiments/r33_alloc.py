"""R33F2B. Allocate a fixed surface budget by the residual transmission of actual rays.
All latent cameras are interpolated from the input triplet. All sets must preserve source replay.
"""
from .r33_bound import *
from .r33_order import incidence
ARMS2='all sample near low projection simple greedy weighted reliable stable slantflat flat'.split()
def exact_marginal(A,w,chosen):
    t=torch.prod(1.-A[:,chosen],dim=1)
    return (w*(1.-t)).sum(),(w*t)@A
def verify_math():
    a=torch.arange(48,dtype=torch.float64,device='cuda').reshape(8,6)
    A=(a*13.%47.)/54.;w=torch.linspace(.02,1.,8,dtype=torch.float64,device='cuda')
    initial=exact_marginal(A,w,[])[1]
    err=0.;count=0
    for k in range(A.shape[1]):
        S=list(range(k));v,g=exact_marginal(A,w,S)
        assert (g<=initial+1.e-10).all()
        for j in range(k,A.shape[1]):
            u,_=exact_marginal(A,w,S+[j])
            err=max(err,float(abs(u-v-g[j])));count+=1
        initial=g
    assert err<1.e-10
    return dict(checked=count,max_error=err)
def links(n,w,M,e):
    X=M['extra'][0];cnt=len(X)
    h,b=w['z'].shape[-2:];I=[];R=[];V=[];W=[];rows=[];proj=X.new_zeros(cnt)
    for j,(u,v,t,cam,k,z) in enumerate(synthetic_poses(w)):
        a=query(cam,M);p=tuple(g[-cnt:].contiguous() for g in a)
        base=render(cam,*tuple(g[:-cnt].contiguous() for g in a))
        x,s=incidence(e,k,z,h,b,p,1)
        r=torch.repeat_interleave(torch.arange(h*b,device='cuda'),x['ptr'].diff().long(),output_size=len(x['g']))
        idx=x['ids'].long();alpha=x['g']*p[4].flatten()[idx]
        keep=alpha>=1./255.;idx=idx[keep];r=r[keep];alpha=alpha[keep]
        assert len(idx)>0 and alpha.min()>0. and alpha.max()<=.86
        ii=r.unique();summed=torch.zeros(h*b,device='cuda')
        summed.scatter_add_(0,r,-torch.log1p(-alpha))
        pred=-torch.expm1(-summed)
        assert (x['aa']-pred).abs().mean()<.0002
        # Parent alpha can be saturated. Check approximate joint alpha against the actual kernel.
        before=base['alpha'].flatten()
        joint=render(cam,*a)['alpha'].flatten()
        change=(1.-before)*pred
        delta=(joint-before-change).abs()
        rows.append(dict(scan=n,i=u,j=v,fraction=t,links=len(idx),active=len(ii),
               gain=float(change.sum()),actual=float((joint-before).sum()),mean_error=float(delta.mean()),
               max_error=float(delta.max()),over=int((delta>.0016).sum())))
        I.append(idx);R.append(r+j*h*b);V.append(alpha);W.append((1.-before).square())
        f=(X@T(z[:3,:3]).T+T(z[:3,3]))@T(k).T
        co=f[:,:2]/f[:,2:].clamp_min(.0001)
        proj+=((f[:,2]>.2)&(co>=0).all(1)&(co<T([b,h])).all(1)).float()
    return tuple(torch.cat(x) for x in (I,R,V,W)),rows,proj
def alloc(link,prior,eligible,k,batches):
    idx,r,alpha,w=link
    v=prior[idx]*alpha
    density=-torch.log1p(-v)
    use=torch.zeros_like(eligible)
    assert int(eligible.sum())>=k
    value=[];initial=None
    for it in range(batches+1):
        cost=torch.zeros_like(w);cost.scatter_add_(0,r,density*use[idx])
        rem=w*torch.exp(-cost)
        objective=float((w-rem).double().sum())
        if value:assert objective+.05>=value[-1]
        value.append(objective)
        if it==batches:break
        gain=torch.zeros_like(prior);gain.scatter_add_(0,idx,rem[r]*v)
        if initial is None:initial=gain
        take=(it+1)*k//batches-it*k//batches
        which=torch.argsort(torch.where(eligible&~use,gain,-torch.inf),descending=True,stable=True)[:take]
        use[which]=True
    assert int(use.sum())==k and eligible[use].all()
    return torch.where(use)[0],value,initial
def choose_all(n,w,M,F,tags,dist,sets,link,proj,k):
    safe=T(sets['slant'])==0;flat=T(sets['plane'])==0
    common=safe&flat;assert common.sum()>=k
    generator=torch.Generator(device='cuda').manual_seed(3305+n)
    noise=torch.rand(dist.shape,device=dist.device,generator=generator)
    def pick(x,valid=safe):
        return torch.argsort(torch.where(valid,x,-torch.inf),descending=True,stable=True)[:k].sort().values
    spread=1000.*torch.linalg.norm(M['extra'][0]-F['extra'][0],dim=1)
    conf=1./(1.+dist/40.+spread/8.)
    ids=dict(all=torch.where(safe)[0],sample=pick(noise),near=pick(-dist+.00001*noise),
          low=pick(-T(sets['slant_peak'])+noise*1.e-9),projection=pick(proj+.001*noise),stable=pick(conf))
    history=[];scores={}
    for label,p,m in [('simple',dist*0.+1,1),('greedy',dist*0.+1,32),('weighted',conf,1),('reliable',conf,32),
                      ('slantflat',conf,32)]:
        sel,cost,x=alloc(link,p,common if label=='slantflat' else safe,k,m)
        ids[label]=sel;scores[label]=arr(x)
        for i,val in enumerate(cost):history.append(dict(scan=n,arm=label,iter=i,steps=m,expected=val))
    ids['flat']=ids['slantflat']
    return ids,history,dict(confidence=arr(conf),distance=arr(dist),spread=arr(spread),**scores)
@torch.no_grad()
def apply_alloc(n,tag,src,passage,base,lock,k):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        d,q,h=receipt(n,tag);assert q['lock']==lock[src] and q['budget']==k
        for file,h in q['files'].items():io.verified(d/file,h)
        return
    d=out(n,tag);files={};rows=[];states={};rates=[];tests=verify_math()
    for s0,h in lock.items():assert receipt(n,s0)[2]==h[str(n)]
    w,P,ids,views,hs=bankdata(n,src,base)
    q=receipt(n,passage)[1];assert q['violations']==0 and q['lock']==lock[src] and q['base_arm']==base
    sets=get(n,passage,'sets')
    m,tags,dist=ring(w,P);flat,owners,_=ring(w,P,flat=True)
    assert torch.equal(tags,owners)
    eng=Device(d)
    link,trace,proj=links(n,w,m,eng)
    table(d/'links.csv',trace)
    print('LINKS',n,len(link[0]),sum(a['over'] for a in trace),round(time.monotonic()-t,3),flush=True)
    chosen,history,state=choose_all(n,w,m,flat,tags,dist,sets,link,proj,k)
    table(d/'objective.csv',history);archive(d,files,'preference',**state)
    del link
    checks=[];parent=get(n,src,base)
    for name in ARMS2:
        tic=time.monotonic()
        ii=chosen[name];data=subset(flat if name=='flat' else m,tags,ii)
        H,J=extension(P,data,ids)
        replay_all(n,name,views,H,checks)
        bad=sum(a['bad'] for a in checks[-len(views):])
        table(d/'replay.csv',checks)
        assert bad==0,(n,name,bad)
        a,pack=replay_cam(w,H,J,n,name)
        np.testing.assert_array_equal(pack['z'],parent['z'])
        archive(d,files,name,**pack,**data)
        states[name]=dict(digest=signature33(data),fields=sorted(data))
        raw=state['confidence'][arr(ii)];spread=state['spread'][arr(ii)]
        row=dict(scan=n,arm=name,count=len(J),extra=len(ii),distance=float(dist[ii].mean()),
          conf=float(raw.mean()),spread=float(spread.mean()),seconds=time.monotonic()-tic)
        rates.append(row);rows+=a
        table(d/'source.csv',rows);table(d/'rates.csv',rates)
        print('PAID',n,name,len(ii),round(row['distance'],3),round(row['conf'],5),round(time.monotonic()-t,2),flush=True)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='ring',parent=src,base_arm=base,states=states,arms=ARMS2,
        budget=k,lock=lock[src],admission=lock[passage],photos=hs,math=tests,ptx=eng.sha,
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(states),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    p.add_argument('--src',default='33E1');p.add_argument('--out',required=True);p.add_argument('--admit',default='33F2A')
    p.add_argument('--base',default='bothrgb');p.add_argument('--budget',type=int,default=11760)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock={s:freeze(s,ns) for s in [a.src,a.admit]}
    for n in a.scan:apply_alloc(n,a.out,a.src,a.admit,a.base,lock,a.budget)
