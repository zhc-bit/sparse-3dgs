"""28B. Partition the destination image *before* calibration. 2/4 blocks for fitting,
1/4 for scale and rejection, 1/4 to test. No scanner or held-out images are read.
"""
from .r28_tracks import *
from .r24_response import scene as base_scene
from .r20_close import rows
from .r23_sweep import sampler
import torch.nn.functional as ft

def geom28(n):
    w,z=base_scene(n)
    with np.load(verified28(n,'28A1','sources.npz')) as a:
        K=a['K'].astype(float);E=a['E'].astype(float)
    assert list(w['ids'])==list(IDS)
    g=xy(256,256)
    u=(g+.5)*(1200./256.)-.5;u[...,0]+=200.;u*=.42
    Z=torch.stack([sampler(a,u.contiguous()) for a in z['unchanged']])
    ray=[];origin=[]
    for i,(k,e) in enumerate(zip(K,E)):
        ray.append(ft.pad(g,(0,1),value=1.)@T(np.linalg.inv(k).T@e[:3,:3]))
        origin.append(-e[:3,3]@e[:3,:3])
        a=ft.pad(u,(0,1),value=1.)@T(np.linalg.inv(w['K'][i]).T@w['E'][i,:3,:3])
        assert (a-ray[-1]).abs().max()<2.e-5
    O=T(np.stack(origin))[:,None,None,:];R=torch.stack(ray)
    X=Z[...,None]*R+O
    # Well-scaled projective coordinates relative to camera 25.
    D=np.array([[1./128,0,-1.],[0,1./128,-1.],[0,0,1.]])
    H=D@K[1]@E[1,:3]
    M=np.stack([*H[:2],5.*(np.array([0.,0.,0.,1.])-1.2*H[2]),H[2]])
    return dict(K=K,E=E,D=D,M=M,Z=Z,O=O,R=R,X=X,base=b24(n,'24A1')[2])

def read28(n,src,idx):
    with np.load(verified28(n,src,f'f{idx:03d}.npz')) as f:
        return T(f['q']),T(f['fb'])
def folds28(q):
    return ((q[...,0].floor().long()//16)+3*(q[...,1].floor().long()//16))%4
def project28(P,X):
    y=(P[...,:3]@X.T).transpose(-2,-1)+P[...,3].unsqueeze(-2)
    return y[...,:2]/y[...,2:].clamp_min(.0001),y[...,2]
def fits28(X,Y,fit,scene,wrong):
    # Plane, full projective, and randomized inverse-depth regression.
    D=scene['D'];B=T(scene['M'],torch.float64)
    x=ft.pad(X.double(),(0,1),value=1.)@B.T
    x=x/x[:,3:].clamp_min(1.e-4)
    h=x.clone();h[:,2]=0
    r=x.clone();r[:,2]=x[wrong,2]
    U=torch.stack([h,x,r]);V=Y.double()/128.-1.
    n=len(X);V0=V[:,:,None]*U[:,:,None,:3]
    A=torch.cat([U[:,:,None,:]*T([1.,0.])[None,None,:,None],U[:,:,None,:]*T([0.,1.])[None,None,:,None],-V0],-1)
    A=A.reshape(3,2*n,11)
    C=torch.cat([A,V.reshape(1,-1,1).expand(3,-1,-1)],-1)
    weight=fit.double()[:,None,:].expand(-1,3,-1);original=weight
    for it in range(7):
        L=C.transpose(1,2)@(weight.repeat_interleave(2,-1)[...,None]*C)
        b=torch.linalg.solve(L[...,:11,:11]+torch.eye(11,dtype=L.dtype,device='cuda')*1.e-7,L[...,:11,11:])
        pred=ft.pad(b.squeeze(-1),(0,1),value=1.).reshape(len(fit),3,3,4)
        q=(pred@U.transpose(-2,-1)).transpose(-2,-1)
        cost=(q[...,:2]/q[...,2:].clamp_min(.01)-V).norm(dim=-1)*128.
        weight=original*(.7/cost.clamp_min(.01)).clamp_max(1.)/q[...,2].clamp(.5,2.).square()
    P=T(np.linalg.inv(D),torch.float64)@pred@B
    return P.float(),cost.float()

def rigid28(X,Y,fit,K):
    X,Y=X.cpu().numpy().astype(float),Y.cpu().numpy().astype(float)
    P=[]
    for sel in fit.cpu().numpy():
        x=X[sel];y=Y[sel];p=np.zeros((3,4))
        if len(x)>=96:
            cv2.setRNGSeed(2801)
            ok,r,t,ii=cv2.solvePnPRansac(x,y,K,None,iterationsCount=220,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
            if ok and ii is not None and len(ii)>=48:
                i=ii.ravel();r,t=cv2.solvePnPRefineLM(x[i],y[i],K,None,r,t)
                a=K@np.c_[cv2.Rodrigues(r)[0],t]
                if np.isfinite(a).all():p=a
        P.append(p)
    return T(np.stack(P))
def selectors(f,allow):
    masks=torch.arange(4,device='cuda')[:,None]
    a=(f[None]-masks)%4
    return [allow[None]&(a>=2),allow[None]&(a==1),allow[None]&(a==0)]
def unit28(sc):
    dev='cuda';g=torch.Generator(device=dev).manual_seed(280121)
    K,E=sc['K'],sc['E'];Z=torch.rand((650,),generator=g,device=dev)*.42+.64
    x=torch.rand((650,2),generator=g,device=dev)*170+37
    X=ft.pad(x,(0,1),value=1.)@T(np.linalg.inv(K[1]).T@E[1,:3,:3])*Z[:,None]+sc['O'][1,0,0]
    e=E[1].copy();e[0,3]-=.026
    Y,_=project28(T(K[1]@e[:3]),X)
    fit,noise,test=selectors(folds28(Y),Z>0)
    assert torch.all((fit.int()+noise.int()+test.int())==1)
    P,cost=fits28(X,Y,fit,sc,torch.arange(len(X),device=dev).roll(31))
    q,z=project28(P[:,1],X)
    assert (q-Y).abs().max()<.002 and cost[:,0].median()>.5
    p=rigid28(X,Y,fit,K[1]);q0,z=project28(p,X)
    assert (q0-Y).abs().max()<.002
    return [float(v) for v in (cost[:,0].median(),cost[:,1].median(),cost[:,2].median())]

def fit_frame28(sc,record,q,fb,n):
    k,e=sc['K'],sc['E'];j=int(record['view']);photo=j>=0
    # Fixed stride. Eliminate trivial copies of the target from its own calibration.
    good=(fb<.75)&inside(xy(256,256),256,256)&(sc['Z']>.15)&(sc['Z']<2.5)
    if j in IDS:good[list(IDS).index(j)]=False
    sm=torch.zeros_like(good);sm[:,1::3,1::3]=True;good&=sm
    I=torch.where(good)[0];X=sc['X'][good];Y=q[good];fold=folds28(Y)
    if len(Y)==0:
        X=sc['X'][1,0,:1];Y=q[1,0,:1];I=torch.full((1,),-1,device='cuda');fold=folds28(Y)
    masks=[selectors(fold,b) for b in (I==1,I>=0)]
    fit,noise,test=[torch.cat(a) for a in zip(*masks)]
    assert not ((fit&noise)|(fit&test)|(noise&test)).any()
    # Use random depths from each block fold, never from other splits.
    perm=torch.arange(len(Y),device='cuda')
    gen=torch.Generator(device='cuda').manual_seed(28177)
    for f in range(4):
        z=perm[fold==f];perm[fold==f]=z[torch.randperm(len(z),device='cuda',generator=gen)]
    P,c=fits28(X,Y,fit,sc,perm)
    l,b=lens(n,j,1.,256) if photo else (k[1],e[1])
    R=rigid28(X,Y,fit,l);p0=T(l@b[:3]);pa=T(k[1]@e[1,:3])
    if photo:
        alt=pa
    else:
        a=e[1].copy();a[0,3]-=float(record['intent'])
        alt=T(l@a[:3])
    names=[];mats=[];scores=[];modes=[]
    for u,prefix in enumerate(['central','pooled']):
        for lab,M in [('plane',P[:,0]),('flex',P[:,1]),('permuted',P[:,2]),('rigid',R)]:
            sl=slice(4*u,4*u+4)
            names.append(prefix+'_'+lab);mats.append(M[sl]);modes.append(u)
            scores.append(c[sl,2] if lab=='permuted' else None)
    for lab,M in [('fixed',p0),('intent',alt)]:
        names.append(lab);mats.append(M.expand(4,3,4));modes.append(1);scores.append(None)
    P=torch.stack(mats);pred,z=project28(P,X)
    err=(pred-Y).norm(dim=-1);err=torch.where((z>.03)&torch.isfinite(err),err,999.)
    for i,v in enumerate(scores):
        if v is not None:err[i]=v.nan_to_num(nan=999.)
    def select(a):return a.reshape(2,4,len(Y))[modes]
    va=select(noise);te=select(test);tr=select(fit)
    near=(err<=1.5)&va
    count=lambda a:a.sum(-1)
    def mid(x,m):
        return torch.nanmedian(x.masked_fill(~m,float('nan')),dim=-1).values.nan_to_num(nan=999.)
    sigma=mid(err,va)
    accepted=(count(tr)>=96)&(count(va)>=48)&(count(near)>=48)&(count(near)>=.6*count(va))
    accepted&=(P.abs().sum((-1,-2))>0)
    xx=T(center27(k[1],e[1]));qt,zt=project28(P,xx);qr,_=project28(p0,xx)
    poseerr=(qt-qr).norm(dim=-1).median(-1).values if photo else torch.zeros_like(sigma)-1
    delta=(qt[:,:,None]-qt[:,None,:]).norm(dim=-1).median(-1).values.amax(-1)
    V=sc['R'][good] if good.any() else sc['R'][1,0,:1]
    vals=dict(train=count(tr),scale=count(va),test=count(te),admit=accepted,noise=sigma,valid=count(near),
        loss=(err.clamp_max(3)*te).sum(-1)/count(te).clamp_min(1),held=mid(err,te),in15=count(te&(err<=1.5)),
        control=poseerr,instability=delta)
    for mm in [5,15,30]:
        q1,z1=project28(P,X+.001*mm*V)
        sep=(q1-pred).norm(dim=-1)
        vals['px'+str(mm)]=mid(sep,te&(z>.03)&(z1>.03))
        vals['snr'+str(mm)]=count(te&(sep>sigma[...,None].clamp_min(.25)*2)&(z>.03)&(z1>.03))
    stats=torch.stack([a.float() for a in vals.values()],-1).cpu().numpy()
    rec=[dict(**record,estimator=key,fold=f,**{t:float(x) for t,x in zip(vals,stats[i,f])}) for i,key in enumerate(names) for f in range(4)]
    return names,P.cpu().numpy(),sigma.cpu().numpy(),accepted.cpu().numpy(),rec

@torch.inference_mode()
def run28b(n,out,src):
    assert src in ['28A1','28A2','28A3','28A4']
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out28(n,out);t=time.monotonic();sc=geom28(n);unit=unit28(sc)
    print('UNIT',n,unit,flush=True)
    y=rows(verified28(n,src,'frames.csv'));U=[];S=[];A=[];B=[]
    for i,rec in enumerate(y):
        assert int(rec['idx'])==i
        q,fb=read28(n,src,i)
        keys,P,sigma,admit,stats=fit_frame28(sc,rec,q,fb,n)
        U.append(P);S.append(sigma);A.append(admit);B.extend(stats)
        if (i+1)%8==0 or len(y)<=11 or i==len(y)-1:
            table(d/'fits.csv',B)
            io.npz_atomic(d/'camera.npz',keys=np.array(keys),P=np.stack(U),sigma=np.stack(S),admit=np.stack(A))
            io.put(d/'progress.json',dict(scan=n,last=i,count=len(B),seconds=time.monotonic()-t))
            print('FIT',n,i+1,len(B),round(time.monotonic()-t,1),flush=True)
    files={k:io.sha(d/k) for k in ['fits.csv','camera.npz']}
    io.put(d/'sealed.json',dict(scan=n,files=files,unit=unit,src=src,input=b28(n,src)[2],base=sc['base'],
                       code=io.sha(Path(__file__)),count=len(B),seconds=time.monotonic()-t))
    print('DONE',n,len(B),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--src',required=True);a=p.parse_args()
    for n in a.scan:run28b(n,a.out,a.src)
