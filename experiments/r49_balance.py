"""49B: condition the *local anchor term* by geometry. No target lookup.
All lengths in the working gauge: m for depths; mm for ranges and errors.
The local precision of a triangulated point is a scale, not a probability.
"""
import r49_init as I
from r49_init import *
import r49_jacobian as synthetic
VERSION_H=sha(Path(__file__).resolve())
HROOT=J/'results/49Bfix'
TAGS=['D8','perm','count','shrink']
PARAM=dict(method='sigma_parallel=sqrt(.35^2+.5*fb^2+epi^2), perp=.45, one directed observation per other source',
    rank='linearized sigma and two-camera difference in quadrature; undefined below .005 px/mm',
    robust='anchor minus D7, 1.345 Huber on scaled residual; relative precision (2mm/s)^2 clipped .25..4',
    block=32,normalization='restore total anchor weight per nonoverlap block, frozen ties, original bounds intersect new bounds and valid data bands',
    dispute='all conflicts and incompatible, ill-conditioned or empty intersections revert to D7. Never turn propagated points into anchors',
    permutation='count, depth edge 5mm, sensitivity <1/1-2/>2 px per 1cm, seed 490023, per view',
    controls='permutation, support count and uniform shrink to D2 matched to D8 L1 change; restore 8 ceiling, double only controls below .995 of goal up to 128, 1 for uniform shrink',
    calibrated='three other development scenes, held scene not used. No GT scaling enters the predictor',
    candidates='only D8 can advance; require outrunning controls, parent and K5 guards and concordant calibration',
    fixes='at most one rerun for unit or implementation inconsistency, no post-score window or loss adjustment')
def signed_range(w,p,fields,count):
    z,K0,E=map(k.T,(w['z'],w['K'],w['E']))
    rows=[];low=[];high=[];prec=[];defined=[];spread=[];sensitivity=[];edgeinfo={}
    for i in range(3):
        g=fields['keep'][i];ray=[]
        for j in range(3):
            if i==j:continue
            a=p[i,j];x=a['zero'];P=front.geometry32(K0,E,i,j,z);D0,t=P
            den=(D0[...,2]*x+t[2]).clamp_min(.01)
            jac=(D0[...,:2]*t[2]-D0[...,2:]*t[:2])*.001/den[...,None].square()
            slope=jac.norm(dim=-1)
            eps=(.35**2+.5*a['fb'].square()+a['epi'].square()).sqrt()
            allowed=.6+.4*a['fb'].clamp(0.,1.)
            l,okl=front.recover(P,x,-allowed);h,okh=front.recover(P,x,allowed)
            test=g&a['ok']
            valid=test&okl&okh&(slope>.005)&eps.isfinite()
            inv=torch.where(valid,(slope/eps).square(),0.)
            safe=lambda v:v[valid].double()
            e=safe(allowed/slope.clamp_min(.005))
            approx=safe(500*(h-l))
            def avg(q):return float(q.mean()) if len(q) else None
            def med(q):return float(q.median()) if len(q) else None
            # Physical reprojection of both exact endpoints relative to the matched point.
            def uv(v):
                b=D0*v[...,None]+t
                return b[...,:2]/b[...,2:].clamp_min(.01)
            err=torch.maximum(((uv(l)-uv(x)).norm(dim=-1)-allowed).abs(),((uv(h)-uv(x)).norm(dim=-1)-allowed).abs())
            mx=float(err[valid].max()) if valid.any() else 0.
            assert mx<.003,(i,j,mx)
            rows.append(dict(i=i,j=j,possible=int(test.sum()),valid=int(valid.sum()),weak=int((test&~valid).sum()),
                mean_derivative=avg(safe(slope)),median_linear_mm=med(e),median_exact_mm=med(approx),
                median_abs_mm=med((approx-e).abs()),err_band_px=mx))
            edgeinfo[f'e{i}{j}_jac']=k.arr(slope.half())
            edgeinfo[f'e{i}{j}_sigma_px']=k.arr(eps.half())
            ray.append((x,valid,inv,torch.where(valid,l,0.),torch.where(valid,h,100.),slope))
        u,v=ray
        info=u[2]+v[2];ok=(info>0)&(count[i]==(u[1].int()+v[1].int()))&g
        defined.append(ok)
        prec.append(info)
        low.append(torch.maximum(u[3],v[3]));high.append(torch.minimum(u[4],v[4]))
        spread.append(torch.where(u[1]&v[1],(u[0]-v[0]).abs()*1000,0.))
        sensitivity.append(torch.maximum(u[5],v[5]))
    valid,info,l,h,d,jac=map(torch.stack,(defined,prec,low,high,spread,sensitivity))
    s0=torch.where(valid,info.clamp_min(1.e-12).rsqrt(),torch.inf)
    sigma=(s0.square()+.25*d.square()).sqrt()
    valid&=(l<=h)
    return dict(s=sigma,s0=s0,valid=valid,lower=l,upper=h,spread=d,jac=jac),rows,edgeinfo
def normalize(x,mask,raw):
    b=32
    def pooling(a):
        return torch.nn.functional.avg_pool2d(a[:,None].double(),b,b,ceil_mode=True,count_include_pad=False)[:,0]
    def restore(a):return a.repeat_interleave(b,1).repeat_interleave(b,2)[:,:x.shape[1],:x.shape[2]]
    # Frozen direct terms are excluded from redistribution. Both pool totals are checked.
    base=torch.where(mask,raw,0.)
    desired=pooling(base);now=pooling(base*x)
    m=restore(desired/now.clamp_min(1e-15))
    w=torch.where(mask,raw*x*m,raw).float()
    err=float((pooling(w)-pooling(raw)).abs().max())
    assert err<1.e-6 and torch.equal(w>0,raw>0) and w.isfinite().all()
    return w,err
def shuffled(factor,valid,count,jac,edge):
    rng=np.random.default_rng(490023);out=factor.clone()
    strata=((count*2+edge.int())*3+(jac>=.1).int()+(jac>=.2).int()).cpu().numpy()
    xx=valid.cpu().numpy();rows=[]
    for i in range(3):
        for l in range(18):
            idx=np.flatnonzero(xx[i]&(strata[i]==l))
            if not len(idx):continue
            order=rng.permutation(idx)
            out[i].flatten()[k.T(idx,torch.long)]=factor[i].flatten()[k.T(order,torch.long)]
            rows.append(dict(i=i,group=l,total=len(idx),changed=int((idx!=order).sum())))
    assert torch.equal(out[valid].sort()[0],factor[valid].sort()[0])
    return out,rows
def edgeof(z):
    pool=lambda a:torch.nn.functional.max_pool2d(a[:,None],3,1,1)[:,0]
    return (pool(z)+pool(-z)>.005)
def propose(w,p,f,L,b,off,count,parent):
    info,rows,edges=signed_range(w,p,f,count)
    c=k.T(parent['center']);valid=info['valid'];s=info['s'];z=k.T(w['z'])
    target=z*(.001*f['delta']).exp()
    scaled=1000.*(target-c).abs()/s.clamp_min(.25)
    robust=(1.345/scaled.clamp_min(1e-6)).clamp_max(1.)
    factor=torch.where(valid,((2./s.clamp_min(.25)).square()*robust).clamp(.25,4.),1.)
    edge=edgeof(z)
    perm,exchange=shuffled(factor,valid,count,info['jac'],edge)
    cand={};weights={};notes={}
    for a,r in [('D8',factor),('perm',perm),('count',count.float().clamp_min(1.))]:
        value,error=normalize(r,valid,f['weight'])
        g=dict(f,weight=value)
        # Retain the cross-view link pool. Only the diagonal local observation changes.
        x=z*torch.exp(.001*front.diffuse32(w,g,L,off,cross=True))
        cand[a]=x;weights[a]=value;notes[a]=dict(block_max_error=error)
    cand['shrink']=z*torch.exp(.001*off[:,None,None]);weights['shrink']=f['weight'];notes['shrink']={}
    oldl,oldh=k.T(parent['low']),k.T(parent['high'])
    lo=c+.001*oldl;hi=c+.001*oldh
    low=torch.where(valid,torch.maximum(lo,info['lower']),lo)
    high=torch.where(valid,torch.minimum(hi,info['upper']),hi)
    allowed=(~f['conflict'])&(~f['keep']|valid)&(low<=high)
    # Never force a snap across an interval which excludes the incumbent.
    allowed&=(low<=c)&(c<=high)
    info['allowed']=allowed;info['edge']=edge;info['factor']=factor
    results={};goal=None
    for a,x0 in cand.items():
        delta=x0-c
        def cap(scale):
            return torch.where(allowed,torch.minimum(torch.maximum(c+scale*delta,low),high),c)
        def amount(x):return float((x-c).abs().double().mean())*1000.
        if goal is None:scale=1.;goal=amount(cap(1.))
        else:
            u,v=0.,1. if a=='shrink' else 8.
            if a!='shrink':
                while v<128. and amount(cap(v))<.995*goal:v*=2.
            for _ in range(24):
                mid=(u+v)*.5
                if amount(cap(mid))>goal:v=mid
                else:u=mid
            scale=(u+v)*.5
        x=cap(scale)
        bounds,summary=front.bounds32(w,p,f,x)
        l,h=bounds['joint']
        l=torch.maximum(l,(low-x)*1000);h=torch.minimum(h,(high-x)*1000)
        move=allowed&(x!=c)&(l<=0)&(h>=0)
        x=torch.where(move,x,c);l=torch.where(move,l,oldl);h=torch.where(move,h,oldh)
        assert ((l<=0)&(h>=0)).all() and torch.equal(x[~allowed],c[~allowed])
        assert (x+.001*l>=lo-2e-7).all() and (x+.001*h<=hi+2e-7).all()
        notes[a].update(scale=scale,mean_change_mm=amount(x),goal_mm=goal,change=int(move.sum()),eligible=int(allowed.sum()),
            empty=int((low>high).sum()),exclude_parent=int(((low<=high)&((low>c)|(high<c))).sum()),
            rollback=int(((x0!=c)&~move).sum()),frozen=int((~allowed).sum()),bounds=summary)
        results[a]=(dict(w,center=k.arr(x),low=k.arr(l),high=k.arr(h),keep=k.arr(f['keep']),delta=k.arr(f['delta'])),move,weights[a])
    return results,notes,info,rows,edges,exchange
def predict_h(n,group):
    src=I.input_path(n);a=I.ROOT/I.rel(n);d=HROOT/I.rel(n)
    p0=read(I.ROOT/(group+'-sealed.json'))[str(n)]
    lock=R.read(a/'sealed.json',p0)
    req=dict(scan=n,group=group,source=sha(src/'verified.json'),program=VERSION_H,backend=VERSION,parent=p0)
    if (d/'sealed.json').exists():
        old=read(d/'sealed.json');assert old['request']==req
        for arm,h in old['cells'].items():R.match(d/arm/'verified.json',h);R.verify(d/arm)
        R.verify(d/'ranges');return
    R.put(d/'request.json',req)
    w,p,f,L,b,off,count=I.evidence(src)
    R.match(a/'D7/verified.json',lock['cells']['D7'])
    parent=I.loadcenter(w,f,a,'D7');I.checkd7(src,parent)
    start=N.sync();torch.cuda.reset_peak_memory_stats()
    results,notes,info,rows,edges,exchange=propose(w,p,f,L,b,off,count,parent)
    sec=N.sync()-start
    q=d/'ranges'
    if not (q/'verified.json').exists():
        save(q/'ranges.npz',**{t:k.arr(x) for t,x in info.items()})
        save(q/'derivatives.npz',**edges)
        R.table(q/'analytic.csv',rows);R.table(q/'permutation.csv',exchange)
        R.seal(q,req,B.allfiles(q),joint_seconds=sec,peak=torch.cuda.max_memory_allocated(),direct=int(f['keep'].sum()),
            defined=int(info['valid'].sum()),width=float(info['s'][info['valid']].median()))
    R.verify(q,req)
    print('RANGE',n,int(f['keep'].sum()),int(info['valid'].sum()),round(sec,4),max(x['err_band_px'] for x in rows),flush=True)
    cells={};verification=[]
    prior=J/'results/49B'/I.rel(n)
    if group=='dev':old=R.read(prior/'sealed.json',read(prior.parent/'dev-sealed.json')[str(n)])
    for tag,(ww,move,value) in results.items():
        dst=d/tag
        if not (dst/'verified.json').exists():
            data,raw=I.direct(w,p,f,k.T(ww['center']))
            save(dst/'result.npz',**{t:ww[t] for t in ('center','low','high')},moved=k.arr(move),weight=k.arr(value))
            save(dst/'reprojection.npz',**raw);R.table(dst/'reprojection.csv',data)
            R.seal(dst,dict(req,tag=tag),B.allfiles(dst),meta=notes[tag],hashes=B.sig(ww))
        R.verify(dst);cells[tag]=sha(dst/'verified.json')
        r=notes[tag];deviation=abs(r['mean_change_mm']-r['goal_mm'])/max(1.e-10,r['goal_mm'])
        if group=='dev':
            prv=R.read(prior/tag/'verified.json',old['cells'][tag])
            m0=prv['meta'];ratio=m0['mean_change_mm']/max(m0['goal_mm'],1.e-10)
            equal=prv['hashes']==B.sig(ww)
            if tag=='D8' or ratio>=.995:assert equal,(n,tag,ratio)
            verification.append(dict(scan=n,tag=tag,previous=ratio,new_deviation=deviation,identical_inputs=equal))
            assert R.sha(prior/'ranges/ranges.npz')==R.sha(q/'ranges.npz')
        assert deviation<=.01,(n,tag,deviation)
        print('MOVE',n,tag,r['change'],round(r['mean_change_mm'],7),round(r['scale'],4),r['empty'],r['exclude_parent'],flush=True)
    if verification:R.table(d/'balance.csv',verification)
    R.put(d/'sealed.json',dict(request=req,cells=cells,ranges=sha(q/'verified.json'),balance=sha(d/'balance.csv') if verification else None))
    print('SCENE',n,sha(d/'sealed.json'),flush=True)
@torch.no_grad()
def main(group):
    init();k.reset39();k.precise()
    tests=synthetic.test()
    print('SYNTH',tests,flush=True)
    assert group in ('dev','six','eth')
    if group!='dev':assert read(I.ROOT/'decision.json')['D8']
    seq=read(I.ROOT/(group+'.json'))['seq']
    protocol=dict(seq=seq,group=group,run_arms=TAGS,program=VERSION_H,jacobian=sha(Path(synthetic.__file__)),tests=tests,config=PARAM,
              init=VERSION,source=sha(I.ROOT/(group+'-sealed.json')),input_plan=sha(I.ROOT/(group+'.json')),seed=601,history=PIN)
    R.put(HROOT/(group+'.json'),protocol)
    for n in seq:predict_h(n,group);gc.collect()
    R.put(HROOT/(group+'-sealed.json'),{str(n):sha(HROOT/I.rel(n)/'sealed.json') for n in seq})
    print('LOCK',group,sha(HROOT/(group+'-sealed.json')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
