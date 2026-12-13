"""28C6. Joint inverse depth on antipodal trajectories.
Nuisance: an arbitrary source-point-dependent 2D displacement shared by both frames.
Use measured projections from spatially disjoint fits. No scanner or held-out label dependency.
"""
from .r28_vote import *
from .r23_pool import PAIRS as PHOTO_PAIRS

def proj_terms(sc,rec,z,idx,mat,q,fb):
    i=idx;v=int(rec[i]['view']);key={'known':'fixed','command':'intent','center':'central_rigid','pool':'pooled_rigid'}[mat]
    j=list(z['keys']).index(key)
    P=T(z['P'][i,j]);alive=T(z['admit'][i,j],torch.bool)
    sig=T(z['sigma'][i,j]).clamp(.25,3.5)
    if key in ('fixed','intent'):alive[:]=True;sig[:]=.65
    f=folds28(q)
    def term(x,point):
        l=(x.reshape(-1,3)@P[:,:,:3].transpose(1,2))
        if point:l=l+P[:,:,3][:,None]
        return l[f.ravel(),torch.arange(f.numel(),device=f.device)].reshape(*f.shape,3)
    a=term(sc['X'],True);b=term(sc['R'],False)*.001
    Z=a[...,2:].clamp_min(.01);y=a[...,:2]/Z
    J=(b[...,:2]-y*b[...,2:])/Z;h=b[...,2]/Z[...,0]
    base=inside(q,256,256)&inside(xy(256,256),256,256)&(fb<.75)&(sc['Z']>.15)&(sc['Z']<2.5)&(a[...,2]>.08)
    if v in IDS:base[list(IDS).index(v)]=False
    noise=(sig[f].square()+.25*fb.clamp_max(5).square()).sqrt()
    center=-(torch.linalg.pinv(P[:,:,:3])@P[:,:,3:]).squeeze(-1)
    return dict(obs=q-y,j=J,h=h,mask=base&alive[f],noise=noise,center=center,ok=alive)

def trajectory(t,x):
    inv=(1+t['h']*x).clamp_min(.25).reciprocal()[...,None]
    return t['j']*(x[...,None] if torch.is_tensor(x) else x)*inv,t['j']*inv.square()

def paired(a,b,diff):
    ok=a['mask']&b['mask'];na=a['noise'];nb=b['noise']
    ns=(na.square()+nb.square()).sqrt()
    def combine(x,y):
        if diff:return (x-y)/ns[...,None]
        return torch.cat([x/na[...,None],y/nb[...,None]],-1)
    def terms(d):
        p,j=trajectory(a,d);q,k=trajectory(b,d)
        return combine(p,q),combine(j,k)
    e=combine(a['obs'],b['obs'])
    x=torch.zeros_like(ns)
    for _ in range(3):
        p,j=terms(x);rhs=(j*(e-p)).sum(-1);lhs=j.square().sum(-1)
        x=(x+rhs/lhs.clamp_min(1.e-10)).clamp(-105.,105.)
    p,j=terms(x)
    resid=(e-p).norm(dim=-1)/(1. if diff else 3.**.5)
    # Use the weaker side and add a floor for the measured incompatible component.
    sep=torch.minimum(terms(30.)[0].norm(dim=-1),terms(-30.)[0].norm(dim=-1))
    ratio=sep/(1.+resid.square()).sqrt()
    base=ok&(sep>.05)&torch.isfinite(x)&(x.abs()<=100.)
    good=base&(resid<=2.)
    strong=good&(ratio>=2.)
    level=base.byte()+good.byte()+strong.byte()
    weight=torch.where(good,(ratio/4.).clamp(0.,1.).square(),0.)
    change=torch.where(base,x.clamp(-30.,30.),0.)
    # One common pair is selected globally, ranking on central source only.
    # The ranking has no access to the inferred sign, selected residual, or scanner.
    m=ok[1];both=a['ok']&b['ok']
    dist=(a['center']-b['center']).norm(dim=-1)
    R=dict(cover=m.sum(),noise=(ns[1]*m).sum()/m.sum().clamp_min(1),
           baseline=dist[both].median().nan_to_num()*1000.,
           information=(m*(sep[1]/4.).clamp_max(1.).square()).sum(),
           selected=strong[1].sum(),raw=base[1].sum(),all_valid=ok.sum(),all_strong=strong.sum())
    return change,level,weight,torch.stack(list(R.values())),list(R)

def choose(objs):
    D,L,W,vals=[torch.stack(x) for x in zip(*[v[:4] for v in objs])]
    V=vals.cpu().numpy();scores=objs[0][-1]
    live=V[:,0]>=64
    for key,idx in [('cover',0),('quiet',1),('baseline',2),('information',3)]:
        i=int(np.argmax(np.where(live,(-1 if idx==1 else 1)*V[:,idx],-np.inf))) if live.any() else -1
        out=(D[i],L[i],W[i]) if i>=0 else tuple(torch.zeros_like(a[0]) for a in [D,L,W])
        yield key,i,out,V,scores
    # Correlated frames do not reduce the uncertainty bound. A single good pair
    # remains admissible, and strong consensus requires at least half of mass.
    V0,I=torch.sort(D,dim=0)
    U=torch.gather(W,0,I);s=W.sum(0);half=.5*s
    idx=(U.cumsum(0)<half).sum(0,keepdim=True).clamp_max(len(D)-1)
    center=torch.gather(V0,0,idx)[0]
    near=((D-center).abs()<=5.)&(L>=2)
    strong=(W*near*(L>=3)).sum(0)>=half
    z=torch.where(s>0,center,0.)
    state=(s>0).byte()*(2+strong.byte())
    yield 'aggregate',-2,(z,state,W.amax(0)),V,scores

def test_pair28(sc):
    shp=sc['Z'].shape;A=torch.ones_like(sc['Z']);j=torch.stack((A*.12,A*.02),-1)
    mask=A>0
    def exact(d,h,J,bias):
        return dict(j=J,h=A*h,obs=bias+J*d/(1+h*d),mask=mask,noise=.3*A,
                     center=A[0,:4,:3],ok=mask[0,0,:4])
    for d in [-15.,15.]:
        a=exact(d,.001,j,2.);b=exact(d,.0012,-j*.7,2.)
        x,l,_,_,_=paired(a,b,True)
        assert (x-d).abs().max()<.001 and (l==3).all()
        _,l,_,_,_=paired(a,a,True);assert not l.any()

@torch.no_grad()
def run28pair(n,out,fine):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out28(n,out);t=time.monotonic();sc=geom28(n);test_pair28(sc)
    A=[];B=[];files={};refs={};directions=('positive','negative','stationary')
    for real,stage in [(True,'28B3' if fine else '28B1'),(False,'28B4' if fine else '28B2')]:
        rec,z,src=readfit28(n,stage);refs[stage]=b28(n,stage)[2]
        groups=[('input',0),('extra',0)] if real else list(dict.fromkeys((r['entry'],int(r['seed'])) for r in rec))
        for entry,seed in groups:
            if real:
                views={int(r['view']):int(r['idx']) for r in rec}
                I=[views[x] for x,y in ([(22,28)] if entry=='input' else PHOTO_PAIRS)]
                J=[views[y] for x,y in ([(22,28)] if entry=='input' else PHOTO_PAIRS)]
                settings=[('known','diff',J),('known','raw',J)]
                if entry=='extra':settings.extend([('center','diff',J),('pool','diff',J)])
            else:
                g={(r['mode'],int(r['frame'])):int(r['idx']) for r in rec if r['entry']==entry and int(r['seed'])==seed}
                I,J,Q=[[g[x,i] for i in range(1,16)] for x in directions]
                settings=[('center','diff',J),('center','raw',J),('center','still',Q),('center','shift',J[7:]+J[:7]),
                          ('pool','diff',J),('command','diff',J)]
            qlist={ix:read28(n,src,ix) for ix in set(I).union(*(v for m,k,v in settings))}
            cache={}
            def get(ix,mat):
                if (ix,mat) not in cache:cache[ix,mat]=proj_terms(sc,rec,z,ix,mat,*qlist[ix])
                return cache[ix,mat]
            for mat,kind,Tgt in settings:
                obs=[paired(get(i,mat),get(j,mat),kind!='raw') for i,j in zip(I,Tgt)]
                header=dict(scan=n,scale=2 if fine else 1,entry=entry,seed=seed,camera=mat,kind=kind)
                for policy,ix,values,V,fields in choose(obs):
                    if policy=='cover':
                        B.extend([dict(**header,pair=l,first=i,second=j,**{k:float(q) for k,q in zip(fields,row)}) for l,(i,j,row) in enumerate(zip(I,Tgt,V))])
                    change,state,weight=values
                    assert torch.isfinite(change).all() and torch.isfinite(weight).all()
                    f='map%03d.npz'%len(A)
                    io.npz_atomic(d/f,delta=(change*4.).round().to(torch.int8).cpu().numpy(),stage=state.byte().cpu().numpy(),
                            weight=(weight*255).round().byte().cpu().numpy())
                    files[f]=io.sha(d/f)
                    A.append(dict(**header,policy=policy,selected=ix,first=I[ix] if ix>=0 else -1,second=Tgt[ix] if ix>=0 else -1,
                                  file=f,center=int((state[1]>=3).sum()),support=int((state>=3).sum())))
            table(d/'selection.csv',A);table(d/'choices.csv',B)
            io.put(d/'progress.json',dict(scan=n,count=len(A),files=files,seconds=time.monotonic()-t))
            print('PAIR',n,entry,seed,len(A),len(B),round(time.monotonic()-t,2),flush=True)
            cache.clear()
    assert len(A)==180
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,src=refs,base=sc['base'],code=io.sha(Path(__file__)),rows=len(A),alternatives=len(B),
            seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(A),len(B),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--out',required=True);p.add_argument('--fine',action='store_true');a=p.parse_args()
    for n in a.scan:run28pair(n,a.out,a.fine)

