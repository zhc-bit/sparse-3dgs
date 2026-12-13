"""28B5-8. Closed-form depth votes with camera parameters from disjoint spatial cells.
Every accepted observation is expressed as a correction to the same unmodified parent.
Stores raw and uncertainty-filtered magnitudes without reading any label.
"""
from .r28_fit import *
MODES28=['fixed','central_rigid','pooled_rigid','central_flex','pooled_flex','central_plane','intent','opposite']
def readfit28(n,stage):
    d,u,h=b28(n,stage);src=u['src']
    assert b28(n,src)[2]==u['input']
    a=rows(verified28(n,src,'frames.csv'))
    with np.load(verified28(n,stage,'camera.npz')) as z:
        assert len(a)==len(z['P'])
        return a,{k:z[k] for k in z},src
def stack28(n,rec,z,sc):
    i=int(rec['idx']);k=int(rec['view'])
    ix=[list(z['keys']).index(m) for m in MODES28[:-1]]
    P=z['P'][i,ix].copy();accept=z['admit'][i,ix].copy();sigma=z['sigma'][i,ix].copy()
    # The first is true calibration for photos; for generated images it is the repeated input.
    # Intent is a literal commanded pose for video and a repeated central camera for photos.
    accept[[0,6]]=True;sigma[[0,6]]=.65
    if k>=0:
        opposites={a:b for v,w in PAIRS for a,b in [(v,w),(w,v)]}
        l,e=lens(n,opposites.get(k,{22:28,25:25,28:22}.get(k,k)),1.,256)
        pp=l@e[:3]
    else:
        e=sc['E'][1].copy();e[0,3]+=float(rec['intent']);pp=sc['K'][1]@e[:3]
    return (T(np.concatenate([P,np.repeat(pp[None,None],4,axis=1)],0)),
        T(np.concatenate([accept,accept[:1]],0),torch.bool),T(np.concatenate([sigma,sigma[:1]],0)))
def votes28(q,fb,sc,P,accept,sigma,view):
    N=3*256*256;f=folds28(q).reshape(-1);idx=torch.arange(N,device='cuda')
    R=sc['R'].reshape(-1,3);X=sc['X'].reshape(-1,3);Y=q.reshape(-1,2)
    # Evaluate only the camera for which this target region was never a fitting or noise-estimation point.
    def take(a):return a.permute(1,0,2,3)[f,:,idx].transpose(0,1).contiguous()
    A=take((P[...,:3]@X.T).transpose(-2,-1)+P[...,3].unsqueeze(-2))
    B=take((P[...,:3]@R.T).transpose(-2,-1))*.001
    S=sigma[:,f].clamp(.25,3.5)
    e=A[...,2];d=B[...,2]
    y=A[...,:2]/e[...,None].clamp_min(1.e-5)
    # Exact nearest point on the epipolar line in the output pixel plane, then invert its fractional depth.
    t=B[...,:2]-y*d[...,None]
    v=Y-y;g=(t*v).sum(-1)/t.square().sum(-1).clamp_min(1.e-16)
    denom=1.-d*g
    dz=e*g/denom.clamp_min(.00001)
    ortho=(v-g[...,None]*t).norm(dim=-1)
    amp=t.norm(dim=-1)
    sense=amp/e.clamp_min(.001)
    valid=(fb<.75)&inside(xy(256,256),256,256)&(sc['Z']>.15)&(sc['Z']<2.5)
    if view in IDS:valid[list(IDS).index(view)]=False
    base=valid.ravel()&(e>.08)&(denom>.3)&(e+dz*d>.05)&(dz.abs()<=100.)&(ortho<=1.5)&(sense>.002)
    ok=base&accept[:,f]&(ortho<=(1.5*S).clamp(.6,1.5))
    rel=(S.square()+.25*fb.reshape(-1).square()+ortho.square()).sqrt()
    def sep(mm):return (amp*float(mm)/(e+mm*d).clamp_min(.01)).abs()
    ss={mm:torch.minimum(sep(mm),sep(-mm)) for mm in (5,15,30)}
    ratio=ss[30]/rel
    sound=ok&(ratio>=2.)
    precision=(ratio/4.).clamp_max(1.).square()
    g0=dz.clamp(-30.,30.)
    def three(a):return a.reshape(len(P),3,-1)
    def total(a):return three(a.float()).sum(-1)
    def mean(a,m):return total(torch.where(m,a,0.))/total(m).clamp_min(1)
    stats=dict(raw=total(base),admit=total(ok),reliable=total(sound),negative=total(sound&(dz<0)),signed=mean(g0,sound),
            rawchange=mean(g0.abs(),base),magnitude=mean(g0.abs(),sound),noise=mean(rel,ok),motion=mean(sense,ok),
            orthogonal=mean(ortho,ok),leverage=total(precision*ok),unsaturated=total(sound&(dz.abs()<30.)))
    for mm,x in ss.items():
        stats['sep'+str(mm)]=mean(x,ok);stats['snr'+str(mm)]=total(ok&(x>=2.*rel))
    # 0 means absent in each support channel; signed corrections retain quarter-mm resolution.
    clamp=lambda a:a.round().clamp(1.,255.).byte()
    maps=dict(delta=torch.where(base,(g0*4.).round(),0.).to(torch.int8),
            stage=base.byte()+ok.byte()+sound.byte(),
            weight=torch.where(ok,clamp(precision*255.),0))
    return {k:y.reshape(len(P),3,256,256).contiguous() for k,y in maps.items()},stats

def tests28(sc):
    k=sc['K'][1];e=sc['E'][1].copy();e[0,3]-=.075
    P=T(k@e[:3])[None,None].expand(1,4,-1,-1)
    for dd in [-15.,15.]:
        q=(sc['X']+.001*dd*sc['R'])@P[0,0,:,:3].T+P[0,0,:,3]
        q=q[...,:2]/q[...,2:].clamp_min(.01)
        a,b=votes28(q,torch.zeros_like(q[...,0]),sc,P,torch.ones_like(P[...,0,0]).bool(),torch.ones_like(P[...,0,0])*.3,-1)
        ok=a['stage'][0,1]>=2
        assert ok.sum()>10000 and (a['delta'][0,1][ok]==4*dd).float().mean()>.999
def maps28(n,stage,i):
    with np.load(verified28(n,stage,f'map{i:03d}.npz')) as f:
        return T(f['delta'])/4.,T(f['stage']),T(f['weight'])/255.
@torch.inference_mode()
def run28v(n,out,src):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out28(n,out);t=time.monotonic();sc=geom28(n);tests28(sc)
    records,z,orig=readfit28(n,src);A=[];files={}
    print('TEST_DEPTH_OK',n,flush=True)
    for i,rec in enumerate(records):
        q,fb=read28(n,orig,i)
        maps,stats=votes28(q,fb,sc,*stack28(n,rec,z,sc),int(rec['view']))
        data=torch.stack(list(stats.values()),-1).cpu().numpy()
        for m,key in enumerate(MODES28):
            for a,cam in enumerate(IDS):
                item=dict(**rec,method=key,src=int(cam),**{k:float(v) for k,v in zip(stats,data[m,a])})
                A.append(item)
        f=f'map{i:03d}.npz'
        io.npz_atomic(d/f,**{k:x.cpu().numpy() for k,x in maps.items()})
        files[f]=io.sha(d/f)
        if (i+1)%8==0 or i==len(records)-1:
            table(d/'votes.csv',A);io.put(d/'progress.json',dict(scan=n,last=i,files=files,seconds=time.monotonic()-t))
            print('VOTE',n,i+1,len(A),round(time.monotonic()-t,1),flush=True)
    files['votes.csv']=io.sha(d/'votes.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,src=src,input=b28(n,src)[2],base=sc['base'],records=records,methods=MODES28,
                       code=io.sha(Path(__file__)),count=len(A),seconds=time.monotonic()-t))
    print('DONE',n,len(A),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--src',required=True);a=p.parse_args()
    for n in a.scan:run28v(n,a.out,a.src)
