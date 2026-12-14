"""34B2 proposal ranking. Same triplet, two aperture responses; no held-out or ground truth reads."""
from .r34_light import *
from .r33_joint import load_joint as crop_field
from .r34_context import axes34,inside34
def competition(n):
    return ('34AJoint','33D3') if n in DEV else ('34TJoint','33TJoint')
def field_rays(n,A,B):
    w,P,_=load_joint(n,A,'jointly')
    c,Q,_=crop_field(n,B,'jointly')
    assert tuple(w['ids'])==tuple(c['ids'])==SOURCES
    np.testing.assert_allclose(w['E'],c['E'],atol=1.e-6,rtol=0.)
    def rays(m):
        return torch.stack([depth32(render(cam,*query(cam,m))) for cam,_ in cameras(w)])
    x=rays(P);y=rays(Q)
    np.testing.assert_array_equal(arr(x),get(n,A,'jointly')['z'])
    assert x.shape==y.shape==(3,504,672)
    return w,c,x,y
def score_view(w,K,img,A,B,i,j):
    h,b=A.shape[1:];uv=uvgrid(h,b)
    # Evaluate both projected neighborhoods on the SAME set of reference positions.
    gray=T([.299,.587,.114])
    u=(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2]
    lum=sample(img[i],u)@gray
    fold=((uv[:,:,0]+uv[:,:,1]).long()%2).float()
    fold=torch.stack((fold,1.-fold))
    common=(A[i]>.2)&(B[i]>.2);raw=[];cycle=[];back=[]
    for z in (A,B):
        v,t=transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i])
        inside=(v>=1.).all(-1)&(v<T([b-2,h-2])).all(-1)&(t>.2)
        vv=torch.cat((v,torch.ones_like(t[...,None])),2)
        pos=(vv@torch.linalg.inv(T(w['K'][j])).T@K[j].T)[...,:2]
        common&=inside
        raw.append(sample(img[j]@gray,pos))
        gap=(t-sample(A[j],v))*1000.
        alt=(t-sample(B[j],v))*1000.
        cycle.append(gap);back.append(alt)
    outs=[cost(lum,u[None],common[None],fold,7)[:,0] for u in raw]
    assert outs[0].shape==(2,h,b)
    a,o=outs;g=a-o
    current,proposed=cycle
    score=g.mean(0)
    receipt_a=torch.minimum(current.abs(),back[0].abs())
    receipt_b=torch.minimum(proposed.abs(),back[1].abs())
    # Signed evidence, in common ZNCC units; positive means every named constraint passed.
    def least(*x):return torch.stack(x,0).amin(0)
    def vote(delta,new,own,rival):
        # A projected point in front of a deeper surface may fill a gap. A point occluded by
        # the receiver cannot acquire an extra vote solely from its texture.
        phot=least(delta.amin(0)-.04,.40-new.amax(0))
        depth=least((5.-own.abs())/25.,(5.-rival)/25.)
        return least(phot,depth),phot
    evidence,fg=vote(g,o,back[1],proposed)
    reverse,ag=vote(-g,a,current,back[0])
    cf=(current.abs().clamp_max(50.)-proposed.abs().clamp_max(50.))/50.
    own=(current.abs().clamp_max(50.)-back[1].abs().clamp_max(50.))/50.
    return dict(ok=common.float(),photo=score,fold=fg,opp=ag,
        geom=cf,sym=own,reciprocal=(receipt_a.clamp_max(50.)-receipt_b.clamp_max(50.))/50.,
        evidence=evidence,negative=reverse,hybrid=score+.35*own)
def choose_top(score,allow,k):
    assert score.shape==allow.shape and torch.isfinite(score).all() and 0<=k<=int(allow.sum())
    inds=torch.where(allow.flatten())[0];out=torch.zeros_like(allow)
    if k:
        order=torch.argsort(score.flatten()[inds],descending=True,stable=True)[:k]
        out.flatten()[inds[order]]=True
    assert int(out.sum())==k
    return out
@torch.no_grad()
def nominate(n,tag,lock):
    precise();t=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1];assert q['lock']==lock
        for k in q['files']:sealed(n,tag,k)
        return
    for r,h in lock.items():assert h[str(n)]==receipt(n,r)[2]
    d=out(n,tag);files={};p,q=competition(n)
    w,c,A,B=field_rays(n,p,q)
    K,im,hs=photos(n,w)
    core=[];conf=[]
    for i in range(3):
        v=axes34(w['K'][i],c['K'][i],504,672)
        core.append(inside34(v,504,672,6))
        conf.append((sample(T(c['conf'][i]),T(v)).clamp_min(.00001).log()-T(w['conf'][i]).clamp_min(.00001).log()))
    overlap=T(np.stack(core),torch.bool)&(A>.2)&(B>.2)
    allow=overlap&((A-B).abs()>=.001)
    data=[ [score_view(w,K,im,A,B,i,j) for j in range(3) if i!=j] for i in range(3)]
    merge=lambda key:torch.stack([torch.stack([v[key] for v in both],0) for both in data],1)
    ok=merge('ok').bool()
    def peak(k):return torch.where(ok,merge(k),-5.).amax(0)
    def mean(k):return torch.where(ok,merge(k),0.).sum(0)/ok.float().sum(0).clamp_min(1.)
    # One anchored positive receiver and no strongly opposing receiver.
    support=peak('evidence');opposition=peak('negative')
    score=torch.minimum(support,.02-opposition)
    rng=torch.Generator(device=A.device).manual_seed(34000+n)
    ranking=dict(protected=score,photo=peak('photo'),mean=mean('photo'),fold=peak('fold'),
        geometry=mean('geom'),cycle=mean('sym'),both=mean('reciprocal'),hybrid=peak('hybrid'),
        positive=support,conf=torch.stack(conf),random=torch.rand(A.shape,device=A.device,generator=rng),
        central=-((uvgrid(504,672)[:,:,:2]-T([335.5,251.5]))/T([336.,252.])).square().sum(-1)[None].expand_as(A))
    k=int((allow&(score>0)).sum());z=int(allow.sum())
    assert z>1000
    rows=[];record={}
    for key,x in ranking.items():
        assert torch.isfinite(x).all()
        record[key]=arr(x[allow])
        for size,count in [('auto',k),('pct01',z//100),('pct05',z//20),('pct20',z//5)]:
            mask=choose_top(x,allow,count)
            if key=='protected' and size=='auto':assert torch.equal(mask,(x>0)&allow)
            rows.append(dict(scan=n,arm=key,rule=size,overlap=int(overlap.sum()),candidates=z,selected=count,
                positive=int((mask&(support>0)).sum()),opposed=int((mask&(opposition>.02)).sum()),
                multi=int((mask&ok.all(0)).sum()),med=float((A-B).abs()[mask].median()*1000) if count else 0.))
    table(d/'nomination.csv',rows)
    archive(d,files,'bank',A=arr(A),B=arr(B),allow=arr(allow),overlap=arr(overlap))
    archive(d,files,'ranking',**record)
    finish(n,tag,d,files,__file__,lock=lock,photos=hs,arms=list(ranking),candidates=z,k=k,seconds=time.monotonic()-t)
    print('DONE',n,int(overlap.sum()),z,k,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns)
    lock={k:freeze(k,ns) for k in competition(ns[0])}
    for n in a.scan:nominate(n,a.out,lock)
