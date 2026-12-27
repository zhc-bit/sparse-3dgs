"""116A. One upper-bound step on a real-measured distribution of first termination events."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R116A'
WIDE='bc6fb52d02887144f2684f48240fa66f56213f0b95a737f63a4f5b254129dddd'
KERNEL=r"""
extern "C" __global__ void onset(const int *ptr,const int *ids,const float *g,const float *dep,
 const float *a,int *which,float *z,int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float t=1.f;which[i]=-1;z[i]=0;
 for(int j=ptr[i];j<ptr[i+1];++j){
   float v=a[ids[j]]*g[j];if(v<1.f/255.f)continue;
   t*=1.f-v;
   if(t<=.5f){which[i]=j;z[i]=dep[j];break;}
 }
}
"""

def ref(n,label):
    r,l=('R54C',FINE) if label=='Fine' else ('R66B',WIDE)
    d=J/f'results/{r}/scan{n}';v=read(d/'sealed.json',read(d.parent/'dev-sealed.json',l)[str(n)])
    R.match(d/label/'verified.json',v['cells'][label]);proof=R.verify(d/label)
    a=load(R.match(d/(label+'-state.npz'),v['tables'][label+'-state.npz']))
    assert B.sig(a)==proof['request']['data']
    return T(a['z']),T(a['target']),T(a['mask']).bool(),T(load(d/label/'median.npz')['z'])
from r58_exchange import G,extra
from itertools import permutations
H=A.H
def matches(w,trip,d):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.;z=T(w['center'])+.001*d
    m=k.measure39(0,w,K,im,z)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    obs=extra(G.stack_33(w,small),dict(d=m['cycle'],valid=m['cycle_valid']))
    state=dict(z=k.arr(z),delta=k.arr(d))
    a,y,b,counts=k.refine39(0,w,state,obs,[])
    return z,obs,a,y,b
def measure(w,s,y,m,e):
    g=F.build(w,s);base=F.reference_cam(w,g)
    bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
    x0=torch.stack([g[0].new_full((len(g[0]),),p) for p in (.24,.86)])
    rows=[];timing=A.N.sync()
    def fit(goal):
        for q in bank:
            sub=O.coords(504,672,q['s'])[2]
            val=sub(goal[q['view']]).flatten().contiguous()
            assert val.numel()==q['n'];q['goal']=val
            e('pick',q['n'],q['ptr'],q['factor'],q['depth'],val,q['picks']['z'],torch.empty_like(val),2.5,q['n'])
        tr=[];axes,stats=F.fit_w(0,e,bank,x0,'Risk4',tr);images=[]
        for q in bank:
            if q['s']!=1:continue
            assert q['view']==len(images)
            x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
            z=x.new_empty(q['n']);idx=q['ptr'].new_empty(q['n'])
            e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,idx,z,q['n'])
            images.append(z.view(504,672))
        return torch.stack(images),stats
    ori=torch.where(m,y,0.);z0,st=fit(ori)
    return z0
def operators(w,u,mask):
    z=T(u['z']);tex=T(w['rgb']).permute(0,3,1,2)/255.
    graph=[(a,q) for a,q,_ in RF.coeff32(tex,z,1,False)]
    data=torch.full((3,*z.shape),.09,dtype=z.dtype,device=z.device);data[0]=.004+mask.float()
    args=(data,graph,1.5,False,2.5)
    diag=RF.diag33(*args)
    def op(b,steps=128):
        rhs=torch.zeros_like(data);rhs[0]=b
        t=[];x,r=RF.pcg(rhs,diag,lambda q:RF.system(q,*args),steps,t)
        assert r<.004 and torch.isfinite(x).all()
        return x[0],r,t[-1][0]
    return op

def field112(e,w,p,y,m):
    g=F.build(w,p);base=F.reference_cam(w,g)
    bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
    x0=torch.stack([g[0].new_full((len(g[0]),),q) for q in (.24,.86)])
    axes,stats=F.fit_w(0,e,bank,x0,'Risk4',[])
    return g[0],bank,axes
def fire112(e,bank,axes,idx):
    hits=[];ids=[]
    for q in bank:
        if q['s']!=1:continue
        assert q['view']==len(hits)
        x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
        z=x.new_empty(q['n']);u=q['ptr'].new_empty(q['n'])
        e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,u,z,q['n'])
        v=torch.where(u>=0,q['ids'][u.clamp_min(0).long()],-1)
        assert ((v<0)==(z==0)).all()
        hits.append(z);ids.append(v)
    return torch.cat(hits)[idx],torch.cat(ids)[idx]

KERNEL+=r"""
extern "C" __global__ void margin116(const int *ptr,const int *id,const float *g,const float *z,const float *y,
 const float *a,const float *j,float *b,float *h,int n,int m) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n||y[i]<=0.f)return;
 float T=1.f;
 for(int k=ptr[i];k<ptr[i+1];k++){
   int u=id[k];float v=g[k]*a[u];if(v<1.f/255.f)continue;
   float p=T*v,t=T*(1.f-v);if(t<.0001f)break;
   float r=y[i]-z[k],J=j[u],w=p*expf(-.08f*r*r);
   atomicAdd(b+u,w*J*r);atomicAdd(h+u,w*J*J);
   atomicAdd(b+m+u,p*J*fminf(5.f,fmaxf(-5.f,r)));atomicAdd(h+m+u,p*J*J);
   T=t;
 }
}
"""
NAMES=['Fine','Marginal','Direct','Robust','Expect','Dose','Shuffle']
def positions116(e,w,z,s,o,y,m):
    g,bank,axes=field112(e,w,s,y,m)
    idx=torch.arange(s.numel(),device='cuda')
    hit,own=fire112(e,bank,axes,idx)
    rays=G.uvgrid(*s.shape[1:]);K,E=T(w['K']),T(w['E'])
    direction=torch.stack([rays@torch.linalg.inv(K[i]).T@E[i,:3,:3] for i in range(3)]).reshape(-1,3)
    cam=idx//s[0].numel();wid=s[0].numel()
    mask=m.flatten().bool()&(own>=0)
    u=idx[mask];d=own[mask].long();ref=y.flatten()[mask]
    j=(direction[d]*E[cam[u],2,:3]).sum(1)
    cross=cam[u]!=cam[d];rr=ref-hit[mask]
    diag=dict(heard=len(d),moved=int((u!=d).sum()),cross=int(cross.sum()),distinct=int(d.unique().numel()),rmm=float(rr.abs().mean()))
    b=s.new_zeros(2,*s.shape);h=torch.zeros_like(b)
    for q in bank:
        if q['s']!=1:continue
        i=q['view'];J=direction.mv(E[i,2,:3]).contiguous()
        alpha=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
        assert torch.equal(q['goal'],torch.where(m[i],y[i],0.).flatten())
        e('margin116',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],q['goal'],alpha,J,b,h,q['n'],s.numel())
    del bank,axes
    assert torch.isfinite(b).all() and (h>=0.).all()
    def acc(v):return torch.zeros_like(s).flatten().index_add_(0,d,v).view_as(s)
    wgt=torch.exp(-.08*rr.square())
    fixed=acc(j*rr.clamp(-5.,5.))/(1.+acc(j.square()))
    robust=acc(j*rr*wgt)/(1.+acc(j.square()*wgt))
    margin,expect=(b/(1.+h)).unbind(0)
    old=(s-z)*1000.
    def position(delta):return z+.001*(old+delta).clamp(-12.,12.)
    actual=position(margin)
    step=(actual-s)*1000.;fall=step*(b[0]-.5*step*(1.+h[0]))
    diag['fall']=float(fall.double().sum())
    diag['worst']=float(fall.min())
    assert fall.min()>-.002 and diag['fall']>0.,diag
    amount=lambda p:(p-s).abs().double().sum((1,2),keepdim=True)
    goal=amount(actual);ratio=goal/amount(position(fixed))
    for _ in range(10):
        dose=position(fixed*ratio.float());ms=amount(dose);err=float((ms/goal-1.).abs().max())
        if err<.0001:break
        ratio=ratio*goal/ms
    assert err<.001,err
    diag['doseError']=err
    shuf=position(margin.flatten(1).roll(wid//2,1).reshape_as(s))
    return [s,actual,position(fixed),position(robust),position(expect),dose,shuf],diag
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1090000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:31752].sort().values
    save(root/'index.npz',id=k.arr(idx))
    
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            items,audit=positions116(e,w,z,s,o,y,m)
            hits=[];positions=[]
            for name,p in zip(NAMES,items):
                hit=measure(w,p,y,m,e)
                if name=='Fine':assert float((hit!=T(src['hit'])).float().mean())<.005
                hits.append(hit.flatten()[idx]);positions.append(p.flatten()[idx]*1000.)
                audit[name]=float((p-s).abs().mean()*1000.)
                print('MARGINAL116',n,tag,name,audit[name],flush=True)
            result=k.arr(torch.stack(hits));solver=k.arr(torch.stack(positions))
            assert result.shape==solver.shape==(7,31752) and np.isfinite(result).all()
            save(root/(tag+'.npz'),hit=result,solver=solver)
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(result),**audit))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<49000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/112duCold.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+475000000+2480000000+210000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('116a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset','margin116'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
