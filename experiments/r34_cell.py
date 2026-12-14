"""34D2. Replace one of four neighboring source samples at fixed local cardinality.
For the chosen order interval and prior, compute exact score differences for every
single exchange. Simultaneous proposals must pass whole-field objective replay.
"""
from .r34_budget import *
import itertools
CELL=CARD+r"""
__device__ float objective34(float U,float L,float C,float wU,float wL,float wC,float goal){
    float du=fmaxf(0.f,U-.69314718056f+.02f);
    float dl=fminf(0.f,L-.69314718056f-.02f);
    float dc=fminf(0.f,C-goal);
    return .5f*(wU*du*du+wL*dl*dl+wC*dc*dc);
}
extern "C" __global__ void swap34(
 const int *ptr,const int *idx,const int *ab,const float *lo,const float *off,const float *hi,
 const float *mix,const int *marker,const float *coverage,float *out,
 float sign,float lab,int n){
 int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=n)return;
 int f=ptr[r],t=ptr[r+1],b=ab[2*r],e=ab[2*r+1];
 float u=0.f,l=0.f,c=0.f,U2=0.f,L2=0.f,C2=0.f;
 for(int j=f;j<t;j++){
    int i=idx[j];float a=.24f*(1.f-mix[i])+.86f*mix[i],v=lo[j]*a+off[j],g=lo[j]*lo[j];
    C2+=g;if(j<e)L2+=g;if(j<b)U2+=hi[j]*hi[j];
    if((marker[i]==i)!=(sign>0.f))continue;
    c+=v;if(j<e)l+=v;if(j<b)u+=hi[j]*a;
 }
 float goal=coverage[r],wu=(b>=0?lab:0.f)/(.05f+U2),wl=(b>=0?lab:0.f)/(.05f+L2);
 float wc=goal>0.f?2.f/(.05f+C2):0.f;
 if(wu==0.f&&wc==0.f)return;
 for(int j=f;j<t;j++){
    int i=idx[j],m=marker[i];float a=.24f*(1.f-mix[i])+.86f*mix[i];
    float ch=(m==i?-sign:sign);
    float dc=ch*(lo[j]*a+off[j]),dl=j<e?dc:0.f,du=j<b?ch*hi[j]*a:0.f;
    float U=u,L=l,C=c;
    if(m!=i){
        // Begin with the field where the incumbent has been toggled. If this ray
        // misses that incumbent only the candidate's footprint contributes.
        for(int h=f;h<t;h++){
           if(idx[h]!=m)continue;
           float z=.24f*(1.f-mix[m])+.86f*mix[m];
           float p=sign*(lo[h]*z+off[h]);
           C-=p;if(h<e)L-=p;if(h<b)U-=sign*hi[h]*z;
           break;
        }
    }
    float v=objective34(U+du,L+dl,C+dc,wu,wl,wc,goal)-objective34(U,L,C,wu,wl,wc,goal);
    if(v!=0.f)atomicAdd(out+i,v);
 }
}
"""
def engine_cell(d):
    return Device(d,CELL,('collect','pick','lines','solve','select34','swap34'))
def project_cell(ids,choice,sign):
    mark=ids.gather(1,choice[:,None]).expand_as(ids)
    inc=torch.empty(ids.numel(),dtype=torch.int32,device=ids.device)
    inc[ids]=mark.int()
    kept=torch.zeros_like(inc,dtype=torch.bool)
    kept[mark[:,0]]=True
    return inc,kept if sign==1 else ~kept
def delta(e,bank,idx,u,sign,lab):
    inc,keep=project_cell(idx,u,sign)
    d=inc.new_zeros(len(inc),dtype=torch.float32)
    for q in bank:
        e('swap34',q['n'],q['ptr'],q['ids'],q['picks']['z'],q['lo'],q['offset'],q['hi'],
          q['mix'],inc,q['coverage'],d,float(sign),float(lab),q['n'])
    v=d[idx];change=v+v.gather(1,u[:,None])
    change.scatter_(1,u[:,None],0.)
    assert torch.isfinite(change).all()
    return change,keep
def score_cell(e,bank,x,keep,lab):
    g=x*keep[None]
    return float(sum(invoke34(e,z,g,g,g,2,lab=lab)[:,3].double().sum() for z in bank))
def check_cell(e):
    tests=test_device(e)
    v=T([.85,.52,.27,.23,.78,.49,.98,.55,.12,.5,.92,.1,.88,.56,.01])
    lo,b,hi=[torch.empty_like(v) for _ in range(3)]
    e('lines',len(v),v,lo,b,hi,len(v))
    idx=T([[0,1,4,5],[2,3,6,7],[8,9,10,11]],torch.long)
    ids=T([0,1,2,5,8,3,10,4,6,8,7,3,4,1,0],torch.int32)
    ptr=T([0,5,9,11,15],torch.int32)
    cut=T([[1,4],[7,8],[-1,-1],[13,14]],torch.int32)
    mix=T([0.,.46,1.,.21,.05,.98,.2,.6,.4,.9,.6,0.]);target=T([1.,1.5,1.3,.98])
    bank=[dict(n=4,lo=lo,offset=b,hi=hi,ptr=ptr,picks={'z':cut},ids=ids,mix=mix,coverage=target)]
    x=seed34(mix);peak=0.;cases=0
    for sign in (-1,1):
        for lab in (0.,8.):
            for u in [T([0,1,1],torch.long),T([3,2,3],torch.long),T([2,0,0],torch.long)]:
                val,keep=delta(e,bank,idx,u,sign,lab);base=score_cell(e,bank,x,keep,lab)
                for i,j in itertools.product(range(3),range(4)):
                    y=u.clone();y[i]=j
                    b1=score_cell(e,bank,x,project_cell(idx,y,sign)[1],lab)
                    peak=max(peak,abs(float(val[i,j])-(b1-base)));cases+=1
    assert peak<6.e-5,(peak,cases)
    tests.update(change_error=peak,swaps=cases)
    return tests

def improve(e,bank,x,idx,start,sign,n,key,lab,stats,steps=4):
    g=torch.Generator(device=x.device).manual_seed(34441+n)
    u=start.clone();t=time.monotonic();N=len(idx)
    keep=project_cell(idx,u,sign)[1];J=score_cell(e,bank,x,keep,lab)
    for j in range(steps):
        cost,current=delta(e,bank,idx,u,sign,lab)
        assert torch.equal(keep,current)
        c,choice=cost.min(1);eligible=(c< -1.e-5)
        r=torch.rand(N,device=x.device,generator=g)
        y0=J;hz=u
        for rate in [1.,.5,.25,.125]:
            use=eligible&(r<rate);v=torch.where(use,choice,u)
            ids=project_cell(idx,v,sign)[1]
            q=score_cell(e,bank,x,ids,lab)
            pred=float(c[use].double().sum())
            accept=q<y0
            stats.append(dict(scan=n,arm=key,round=j+1,fraction=rate,before=y0,after=q,
                delta=q-y0,estimate=pred,proposed=int(eligible.sum()),changed=int(use.sum()),accepted=int(accept),
                cumulative=int((v!=start).sum()),seconds=time.monotonic()-t))
            print('CELL',n,key,j+1,rate,int(use.sum()),round(pred,2),round(q-y0,2),accept,round(time.monotonic()-t,2),flush=True)
            if accept:
                J=q;u=v;keep=ids
                break
        if torch.equal(u,hz):break
    return keep
def select_cell(e,n,w,H,goal,mask,fraction,rule,trace,work):
    G,F,Q,fixed=select34(e,n,w,H,goal,mask,fraction,['regular'],trace)
    x=seed34(G[0]);N=x.shape[1];K=round(N*fraction);sign=1 if 4*K==N else -1
    h,b=w['z'].shape[-2:]
    idx=torch.arange(N,device=x.device).reshape(3,h//2,2,b//2,2).permute(0,1,3,2,4).reshape(-1,4)
    u=torch.arange(3,device=x.device).repeat_interleave(h*b//4)
    assert torch.equal(project_cell(idx,u,sign)[1],fixed['regular'])
    rng=torch.Generator(device=x.device).manual_seed(34470+n)
    fixed['uniform']=project_cell(idx,torch.randint(4,(len(u),),device=x.device,generator=rng),sign)[1]
    if 'localmass' in rule:
        full,_=impose(e,Q,x,N,n,'reference',trace,steps=48,forced=x[2],accelerate=True)
        model=make(G,F,full[:2],G[3]);value=torch.zeros_like(x[2])
        for cam,_ in cameras(w):
            _,v,_=adjoint(cam,query(cam,model));value+=v[:,0]
        fixed['localmass']=project_cell(idx,(sign*value[idx]).argmax(1),sign)[1]
    stats=[]
    for k,lab in (('cover',0.),('ordered',8.)):
        if k in rule:
            fixed[k]=improve(e,Q,x,idx,u,sign,n,k,lab,stats)
            table(work/'exchange.csv',stats)
    for k in rule:
        assert int(fixed[k].sum())==K and (fixed[k][idx].sum(1)==4*K//N).all()
    return G,F,Q,fixed