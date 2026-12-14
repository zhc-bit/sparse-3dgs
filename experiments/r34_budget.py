"""Sparse optical reconstruction before radiance fitting. CPU tests live in r34_card."""
from .r34_light import *
from .r34_card import diagonal,test_bounds
CARD=PROGRAM+r"""
extern "C" __global__ void select34(
 const int *ptr,const int *idx,const int *ab,const float *lo,const float *off,const float *hi,
 const float *mix,const float *x,const float *coverage,float *grad,float *diag,float *stats,
 float lab,float vis,int mode,int n,int N){
    int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;
    int f=ptr[r],t=ptr[r+1],b=ab[2*r],e=ab[2*r+1];
    float L=0.f,U=0.f,C=0.f,L2=0.f,U2=0.f,C2=0.f,L1=0.f,U1=0.f,C1=0.f;
    for(int j=f;j<t;j++){
        int i=idx[j];float l=lo[j],u=hi[j],bias=off[j],z=mix[i];
        float a=(1.f-z)*x[i]+z*x[N+i],v=l*a+bias*x[2*N+i],w=l+fabsf(bias);
        C+=v;C1+=w;C2+=l*l;
        if(j<e){L+=v;L1+=w;L2+=l*l;}
        if(j<b){U+=u*a;U1+=u;U2+=u*u;}
    }
    const float r0=.69314718056f;
    float w=b<0?0.f:lab;
    float du=fmaxf(0.f,U-r0+.02f),dl=fminf(0.f,L-r0-.02f),dc=fminf(0.f,C-coverage[r]);
    float au=w/(.05f+U2),al=w/(.05f+L2),ac=coverage[r]>0.f?vis/(.05f+C2):0.f;
    if(mode==2){
        float *v=stats+4*r;
        v[0]=U;v[1]=L;v[2]=C;v[3]=.5f*(au*du*du+al*dl*dl+ac*dc*dc);
        return;
    }
    if(mode==0&&au*du==0.f&&al*dl==0.f&&ac*dc==0.f)return;
    for(int j=f;j<t;j++){
        int i=idx[j];float l=lo[j],u=hi[j],bias=off[j],z=mix[i];
        float common=ac*dc+(j<e?al*dl:0.f);
        float ga=l*common+(j<b?u*au*du:0.f),gs=bias*common;
        if(ga!=0.f){atomicAdd(grad+i,(1.f-z)*ga);atomicAdd(grad+N+i,z*ga);}
        if(gs!=0.f)atomicAdd(grad+2*N+i,gs);
        if(mode==1){
            float rows=ac*C1+(j<e?al*L1:0.f);
            float h=l*rows+(j<b?u*au*U1:0.f);
            if(h>0.f){atomicAdd(diag+i,(1.f-z)*h);atomicAdd(diag+N+i,z*h);}
            if(bias!=0.f)atomicAdd(diag+2*N+i,fabsf(bias)*rows);
        }
    }
}
"""
def engine34(d):
    return Device(d,CARD,('collect','pick','lines','solve','select34'))
def invoke34(e,q,x,g,d,mode,lab=8.,coverage=2.):
    n=q['n'];temp=x.new_empty((n,4)) if mode==2 else x[0,:1]
    e('select34',n,q['ptr'],q['ids'],q['picks']['z'],q['lo'],q['offset'],q['hi'],q['mix'],
      x,q['coverage'],g,d,temp,float(lab),float(coverage),mode,n,x.shape[1])
    return temp
def test_device(e):
    tests=micro(e)
    # All ray terms tested separately, including one without a target and repeated identities.
    v=T([.75,.52,.21,.35,.87,.76,.43,.55,.22])
    lo,b,hi=[torch.empty_like(v) for _ in range(3)]
    e('lines',len(v),v,lo,b,hi,len(v))
    ids=T([3,1,2,0,1,2,3,1,0],torch.int32)
    ptr=T([0,4,7,9],torch.int32)
    cut=T([[2,4],[5,6],[-1,-1]],torch.int32)
    mix=T([0.,.46,1.,.21]);target=T([1.,1.5,1.3])
    q=dict(n=3,lo=lo,offset=b,hi=hi,ptr=ptr,picks={'z':cut},ids=ids,mix=mix,coverage=target)
    x=T([[.28,.11,.23,.35],[.54,.51,.49,.75],[1.,1.,1.,1.]])
    for j in (1,3):x[:,j]=0.
    def native(u):
        a=((1-mix)*u[0]+mix*u[1])[ids.long()]
        vt=lo*a+b*u[2,ids.long()];ut=hi*a
        result=u.new_zeros(())
        for i,(f,t) in enumerate([(0,4),(4,7),(7,9)]):
            result+=((vt[f:t].sum()-target[i]).clamp_max(0.)**2)/(.05+lo[f:t].square().sum())
            if i!=2:
                z,end=[(2,4),(5,6)][i]
                result+=4*(ut[f:z].sum()-.69314718056+.02).clamp_min(0.)**2/(.05+hi[f:z].square().sum())
                result+=4*(vt[f:end].sum()-.69314718056-.02).clamp_max(0.)**2/(.05+lo[f:end].square().sum())
        return result
    d=torch.zeros_like(x);g=torch.zeros_like(x)
    invoke34(e,q,x,g,d,1);st=invoke34(e,q,x,x,x,2)
    with torch.enable_grad():
        xx=x.clone().requires_grad_(True);f=native(xx);g2,=torch.autograd.grad(f,xx)
    val=float(abs(f-st[:,3].sum()));err=float((g-g2).abs().max())
    assert val<2.e-5 and err<2.e-5 and d.min()>=0,(val,err)
    tests.update(cost_error=val,derivative_error=err,enumeration={a:float(z) for a,z in test_bounds().items()})
    return tests
def best34(x,g,d,p0,nkeep,keep=None):
    opt,gain=diagonal(x,g,d,p0,1.)
    if keep is None:
        ids=torch.topk(gain,nkeep,sorted=False)[1]
        keep=gain.new_zeros(gain.shape);keep[ids]=1.
    return torch.cat((opt*keep[None],keep.float().reshape(1,-1)),0)
def data_cost(e,bank,x):
    return sum(invoke34(e,z,x,x,x,2)[:,3].double().sum() for z in bank)
def loss34(e,bank,x,p):
    return data_cost(e,bank,x)+.5*((x[:2]-x[2]*p)**2).double().sum()
def impose(e,bank,x,nkeep,n,k,trace,steps=40,forced=None,shrink=0,accelerate=False):
    p=x.new_tensor([[.24],[.86]])
    assert not accelerate or forced is not None
    start=int(x[2].sum());N=x.shape[1]
    assert nkeep<=start<=N
    d=torch.full_like(x,1.e-6)
    y=x;t=time.monotonic();check=max(1,shrink)
    prev=None;winner=None;best=1.e100
    if forced is not None:
        assert int(forced.sum())==nkeep
        x=y=x*forced.float()[None]
    for j in range(steps):
        g=torch.zeros_like(x)
        for u in bank:invoke34(e,u,y,g,d,int(j==0))
        K=nkeep+round((start-nkeep)*max(0.,1.-(j+1)/check))
        v=best34(y,g,d,p,K,forced)
        changed=None
        if j+1 in {1,8,16,shrink,shrink+1,32,steps}:
            assert int(v[2].sum())==K
            changed=int(((v[2]>0)&(x[2]==0)).sum())
            loss=float(loss34(e,bank,v,p))/N;assert math.isfinite(loss)
            if K==nkeep:
                if not accelerate and prev is not None:assert loss<=prev+1.e-6,(prev,loss)
                prev=loss
                if loss<best:best=loss;winner=v
            trace.append(dict(scan=n,arm=k,step=j+1,kept=K,activated=changed,loss=loss,seconds=time.monotonic()-t))
        y=v+(j/(j+3.))*(v-x) if accelerate else v
        x=v
    assert winner is not None
    return winner,best
def seed34(a):
    x=a.new_zeros(3,len(a));x[0]=.24;x[1]=.86;x[2]=1.
    return x
def select34(e,n,w,H,goal,mask,fraction,rule,trace):
    N=len(H[0]);K=round(N*fraction);assert K*4 in (N,3*N)
    h,b=w['z'].shape[-2:];assert h*b*3==N and h%2==b%2==0
    G=(H[0],H[1],H[2]/math.sqrt(fraction),H[3],H[4]);f0=reference_cam(w,G)
    q=assemble(e,n,w,G,goal,mask,(1,-3,3))
    mix_mats(w,G,f0,q)
    for r in q:r['mix']=r['mix'].contiguous()
    x=seed34(G[0])
    yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(b,device=x.device),indexing='ij')
    lattice=((yy&1)*2+(xx&1))[None]
    tiled=(lattice==torch.arange(3,device=x.device)[:,None,None]).flatten()
    fixed={'regular':tiled if K*4==N else ~tiled}
    assert int(fixed['regular'].sum())==K
    def top(t):
        assert t.shape==(N,) and torch.isfinite(t).all()
        v=torch.zeros_like(t,dtype=torch.bool);v[t.topk(K,sorted=False)[1]]=True
        return v
    rng=torch.Generator(device=x.device).manual_seed(34070+n)
    fixed['random']=top(torch.rand(N,device=x.device,generator=rng))
    if set(rule)&{'opacity','mass'}:
        full,_=impose(e,q,x,N,n,'reference',trace,steps=48,forced=x[2],accelerate=True)
        fixed['opacity']=top(full[:2].mean(0));weight=torch.zeros_like(x[2])
        model=make(G,f0,full[:2],G[3])
        for cam,_ in cameras(w):
            _,v,_=adjoint(cam,query(cam,model))
            weight+=v[:,0]
        fixed['mass']=top(weight)
    if 'joint' in rule:
        joint,_=impose(e,q,x,K,n,'joint',trace,steps=48,shrink=32)
        fixed['joint']=joint[2].bool()
    if 'exchange' in rule:
        init=x*fixed['regular'].float()
        joint,_=impose(e,q,init,K,n,'exchange',trace,steps=48)
        fixed['exchange']=joint[2].bool()
    for key in rule:assert int(fixed[key].sum())==K
    return G,f0,q,fixed
def verify_gate(e,n,k,G,a,q,x):
    # Read the actual compact field, not just the zero-filled surrogate.
    i,s=q['view'],q['s'];cam=q['cam'];v=render(cam,*query(cam,G))
    pick=lambda h:(h[s//2::s,s//2::s] if s>0 else h).flatten()
    z=pick(depth32(v))*1000.;alpha=pick(v['alpha'])
    stats=invoke34(e,q,x,x,x,2)
    target=q['goal'];ok=target>0.
    valid=(q['picks']['z'][:,0]>=0)&ok
    cert=valid&(stats[:,0]<math.log(2)-.0001)&(stats[:,1]>math.log(2)+.0001)
    passed=ok&(abs(z-target)<2.5002)
    hit=alpha>=.5;covered=stats[:,2]>math.log(2)+.0001
    return dict(scan=n,arm=k,view=i,scale=s,n=len(z),keep=int(x[2].sum()),observed=int(ok.sum()),
        certificate=int(cert.sum()),correct=int(passed.sum()),violation=int((cert&~passed).sum()),
        covered=int(covered.sum()),leak=int((covered&~hit).sum()),hit=int(hit.sum()),alpha=float(alpha.mean()))
