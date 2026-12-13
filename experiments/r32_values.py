"""32C4. Calibrate the value of a geometry query on six controlled disocclusions.
Only synthetic panels, the three fixed input cameras and their photos are used.
All pre-query features are computed before opening the model reading.
"""
from .r32_transport import *
from .r22_surfel import render as draw
def take32(v,idx):return tuple(a[idx].contiguous() for a in v)
def cat32(A):
    if not A:return None
    return fuse(A)
def swap32(A,B,mask):
    if A is None:return B
    if B is None:return A
    return tuple(torch.where(mask[:,None],b,a) for a,b in zip(A,B))
def paint32(G,colors):
    return G[:3]+(colors,G[4])
def feat32(w,p,alt=None):
    z=T(p['copy']);before=T(p['before']);empty=before<.01;h,b=z.shape
    a=T(p['alpha']).clamp(0,1);d=T(p['dist'])
    pos=map32(w,p,z,alt)
    # Cheap policy may look at source poses, support and rival extensions only.
    idx=(empty&pos['clear']).flatten().nonzero().flatten()
    mn=z.median()
    near=(z/mn.clamp_min(.01)-1).clamp(-.5,.5)
    # Separable local limits in the nearest-point extension, no model inference.
    def maximum(x,r):
        x=F.max_pool2d(x[None],(2*r+1,1),1,(r,0))
        return F.max_pool2d(x,(1,2*r+1),1,(0,r))[0]
    def span(r):
        return (1000*(maximum(z,r)+maximum(-z,r))).clamp(0,250)
    lo=span(4);hi=span(24)
    n=len(w['E']);allin=pos['visible'].float()/n;hidden=pos['back'].float()/n
    read=pos['near'].float()/n;gap=(pos['gap']/.12).clamp(0,1)
    xy=uvgrid(h,b)
    edge=(torch.minimum(torch.minimum(xy[...,0],b-1-xy[...,0]),torch.minimum(xy[...,1],h-1-xy[...,1]))/56.).clamp(0,1)
    margin=((maximum(z,24)-z)*1000).clamp(0,250)
    focus=(d/12.).clamp(0,1)
    a0=T(p['alt']);other=(a0>.01).float();disagree=(abs(a0-z)/.06).clamp(0,1)*other
    f=[a,focus,(d/90.).clamp(0,1),read,hidden,allin,gap,near,edge,lo/250.,hi/250.,margin/250.,other,disagree,
       hidden*focus,hidden*edge,focus*read,gap*allin,focus*hi/250.,(gap<.04).float(),(lo>5).float(),
       (lo>30).float(),(hi>80).float(),(d<=3).float(),(d>=20).float(),(edge<.1).float(),(hidden==1).float()]
    U=torch.stack([v.flatten()[idx] for v in f],1)
    assert U.isfinite().all()
    return idx,U,dict(empty=int(empty.sum()),valid=len(idx),rival=int((hi.flatten()[idx]>40).sum()),
                     near=int((read.flatten()[idx]>0).sum()),strict=int((hidden.flatten()[idx]==1).sum()))
def query32(w,p,q,idx,pre,alt=None):
    z=T(q['z'][-1]);src=T(p['copy']);conf=T(q['conf'][-1]);g=map32(w,p,z,alt)
    n=len(w['E'])
    valid=g['clear'].flatten()[idx]
    diff=(z-src)*1000
    dev=(diff/60.).clamp(-2,2)
    gap=(g['gap']/.12).clamp(0,1)
    edge=(1000*(F.max_pool2d(z[None],7,1,3)+F.max_pool2d(-z[None],7,1,3))[0]).clamp(0,250)
    c=(conf.clamp_min(.0001).log()-conf.clamp_min(.0001).log().median()).clamp(-3,3)
    more=[g['clear'].float(),g['visible'].float()/n,g['back'].float()/n,g['near'].float()/n,gap,dev,dev.abs(),
          (diff>5).float(),(diff< -5).float(),(abs(diff)>30.).float(),(abs(diff)>100.).float(),edge/250.,
          c,c*dev.abs(),edge/250.*dev,dev*g['back'].float()/n,(g['back']==n).float(),dev*gap]
    obs=torch.stack([v.flatten()[idx] for v in more],1)
    post=torch.cat([pre,obs,pre[:,[2,4,5,7,10,11,13]]*obs[:,5:6]],1)
    assert post.isfinite().all()
    return post,valid
def charge32(cam,P,B,old,teacher,photo):
    # Sum of contributions of the new layer, with disjoint color ownership.
    trial=draw(cam,*fuse([P,B]));a=depth32(old)*1000;b=depth32(trial)*1000
    e=torch.where(a>0,abs(a-teacher),200.);y=torch.where(b>0,abs(b-teacher),200.)
    long=(e.clamp_max(200)-y.clamp_max(200))/200.
    short=(e.clamp_max(20)-y.clamp_max(20))/20.+.5*((y<=5).float()-(e<=5).float())
    phot=abs(old['rgb']-photo).mean(-1)-abs(trial['rgb']-photo).mean(-1)
    gains=torch.stack([short,long,phot],-1)
    extra=draw(cam,*fuse([paint32(P,torch.zeros_like(P[3])),paint32(B,torch.ones_like(B[3]))]))
    total=extra['rgb'][...,0:1]
    assert torch.equal(depth32(extra),depth32(trial))
    # Reverse only pixels reached by the new layer. No depth derivative is claimed.
    on=total>1.e-5
    with torch.enable_grad():
        color=B[3].detach().clone().requires_grad_(True)
        response=draw(cam,*fuse([P,paint32(B,color)]))['rgb']
        seed=torch.where(on,gains/total.clamp_min(1.e-5),0.)
        reward=torch.autograd.grad(response,color,seed.contiguous())[0].detach()
    assert reward.isfinite().all()
    target=(gains*on).double().sum((0,1))
    gap=abs(reward.double().sum(0)-target)
    norm=gains.abs().double().sum((0,1)).clamp_min(1)
    err=gap/norm
    info=dict(short=float(gains[...,0].sum()),long=float(gains[...,1].sum()),photo=float(gains[...,2].sum()),
        uncovered=float((gains*(~on)).abs().sum()),energy=float(norm.sum()),gap=float(gap.max()),relative=float(err.max()),
        fill=int(((a==0)&(b>0)).sum()),damage=int(((e<=5)&(y>5)).sum()),fixed=int(((e>5)&(y<=5)).sum()))
    return reward,info
@torch.no_grad()
def examples32(n,src,stage):
    precise();d=out(n,stage);f={};rows=[];t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    _,q,parent=receipt(n,src);source=q['inputs'];assert receipt(n,source)[2]==q['source']
    for j,v in enumerate(SOURCES):
        w=get(n,source,f'p{v}_std');P=build(w)
        assert digest(P)==q['variants'][str(v)]['base']
        alt=get(n,src,f'p{v}_abB')['z']
        spec=get(n,src,f'p{v}_rig');h,b=w['z'].shape[-2:]
        camera0=calibration(spec['K'][0],spec['E'][0],h,b);old=draw(camera0,*P)
        for i in [1,2]:
            key=f'p{v}_{i}';p=get(n,src,key)
            idx,U,ctx=feat32(w,p,alt)
            model=get(n,src,key+'_resize')
            V,s= query32(w,p,model,idx,U,alt)
            if len(idx)==0:
                # A physically ineligible panel contributes no examples or value. Preserve both rows.
                blank=np.zeros((0,3),dtype=np.float32)
                archive(d,f,key,pre=arr(U),post=arr(V),valid=arr(s),idx=arr(idx),copy=blank,inference=blank)
                for arm in ('copy','inference'):
                    rows.append(dict(scan=n,target=v,panel=i,key=key,arm=arm,read=0,short=0.,long=0.,photo=0.,
                       uncovered=0.,energy=0.,gap=0.,relative=0.,fill=0,damage=0,fixed=0,**ctx))
                table(d/'value.csv',rows)
                continue
            C=layer(p,T(p['copy']),idx);A=layer(p,T(model['z'][-1]),idx)
            assert torch.equal(C[3],A[3])
            candidate=swap32(C,A,s)
            # Open the withheld photo and the triplet teacher only after proposals, support and features are fixed.
            truth=get(n,source,'full_std');assert truth['ids'][j]==v
            np.testing.assert_allclose(truth['K'][j],spec['K'][0],atol=.0005)
            target=T(truth['z'][j])*1000;image=T(truth['rgb'][j])/255.
            payoff={}
            for arm,B in [('copy',C),('inference',candidate)]:
                r,stat=charge32(camera0,P,B,old,target,image)
                payoff[arm]=arr(r)
                rows.append(dict(scan=n,target=v,panel=i,key=key,arm=arm,read=int(s.sum()),**stat,**ctx))
            archive(d,f,key,pre=arr(U),post=arr(V),valid=arr(s),idx=arr(idx),**payoff)
            table(d/'value.csv',rows)
            print('VALUE',n,key,len(idx),int(s.sum()),round(stat['short'],2),round(stat['long'],2),stat['relative'],round(time.monotonic()-t,2),flush=True)
    finish(n,stage,d,f,__file__,source=parent,inputs=src,base=source,num=len(rows),seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    a=p.parse_args()
    for n in a.scan:examples32(n,a.src,a.out)
