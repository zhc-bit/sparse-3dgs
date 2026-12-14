"""R35A. Analytic two-slot replacement on measured ray chains, then physical replay.
The additive approximation is a control, never a certificate for a batch of changes.
"""
from .r35_state import *
from .r33_order import incidence
from . import r35_proof as ref35

EXTRA=r"""
__device__ float cost35(float z,float y){
    return fminf(1.f,fabsf(z-y)*.2f);
}
extern "C" __global__ void switch35(
 const int *ptr,const int *slot,const float *a,const float *z,const float *goal,
 const int *twin,float *suffix,float *detail,float *scores,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float y=goal[i];if(y<=0.f)return;
 int p=ptr[i],end=ptr[i+1];
 float b=1.f;
 for(int j=end-1;j>=p;j--){
    suffix[j]=b;
    if(!(slot[j]&1))b+=a[j]*(cost35(z[j],y)-b);
 }
 float T=1.f;
 for(int j=p;j<end;j++){
    int k=slot[j],s=k&1,h=twin[j];float c=cost35(z[j],y);
    float gain=(s?1.f:-1.f)*T*a[j];
    float solo=gain*(c-suffix[j]),v=solo;
    // The correction belongs only to the later event.
    if(h>=p&&h<j)v=s?solo/(1.f-a[h]):solo*(1.f-a[h]);
    detail[j]=v;
    float *acc=scores+(k>>1)*6;
    atomicAdd(acc,v);atomicAdd(acc+1,solo);atomicAdd(acc+2,gain*(c-1.f));
    atomicAdd(acc+3,fabsf(v));atomicAdd(acc+4,fabsf(gain));
    if(h>=p&&h<j)atomicAdd(acc+5,1.f);
    if(!s)T*=1.f-a[j];
 }
}
extern "C" __global__ void replay35(
 const int *ptr,const int *slot,const float *a,const float *z,const float *goal,
 const int *choose,float *rows,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float y=goal[i];if(y<=0.f)return;
 float T=1.f,S=0.f,risk=0.f,med=0.f,alpha=0.f;int stopped=0;
 for(int j=ptr[i];j<ptr[i+1];j++){
    int id=slot[j];
    if(choose[id>>1]!=(id&1)||a[j]==0.f)continue;
    float U=T*(1.f-a[j]);
    if(!stopped&&U<.0001f){stopped=1;risk=S+T;alpha=1.f-T;}
    if(!stopped&&T>.5f)med=z[j];
    S+=T*a[j]*cost35(z[j],y);T=U;
 }
 float *o=rows+4*i;
 o[0]=S+T;o[1]=stopped?risk:S+T;o[2]=stopped?alpha:1.f-T;
 o[3]=(o[2]>=.5f&&fabsf(med-y)<=5.f)?1.f:0.f;
}
"""

def both35(slot,ptr,N):
    m=len(slot)
    rows=torch.repeat_interleave(torch.arange(len(ptr)-1,device=ptr.device,dtype=torch.int32),
                                ptr.diff().long(),output_size=m)
    key,permutation=(rows.long()*N+(slot>>1)).sort()
    twice=key[1:]==key[:-1]
    assert not (twice[1:]&twice[:-1]).any()
    u=permutation[:-1][twice];v=permutation[1:][twice]
    assert ((slot[u]^slot[v])==1).all()
    twin=torch.full_like(slot,-1);twin[u]=v.int();twin[v]=u.int()
    return twin,len(u)

def test35(q,detail,seed):
    ptr,slot,a,z,y=q;length=ptr.diff()
    idx=torch.where((y>0)&(length>0)&(length<=384))[0].cpu().numpy()
    assert len(idx)>=64
    pick=np.random.default_rng(seed).choice(idx,size=64,replace=False)
    ptr=ptr.cpu().numpy();ranges=[np.arange(ptr[i],ptr[i+1]) for i in pick]
    ids=torch.as_tensor(np.concatenate(ranges),device=y.device)
    S,A,Z,D=[v[ids].cpu().numpy().tolist() for v in (slot,a,z,detail)]
    Y=y.cpu().numpy()
    err=wrong=opposite=count=bidir=0;start=0
    for i,ran in zip(pick,ranges):
        end=start+len(ran);expected={};vals=[]
        for j in range(start,end):
            k=S[j]//2
            vals.append((S[j],A[j],min(1.,abs(Z[j]-float(Y[i]))/5.)))
            expected[k]=expected.get(k,0.)+D[j]
        base=ref35.integrate(vals,{},False)
        analytic=ref35.changes([(h,min(.86,x),c) for h,x,c in vals])[1]
        for k,dt in expected.items():
            actual=ref35.integrate(vals,{k:1},False)-base
            err=max(err,abs(dt-actual));wrong+=abs(dt-actual)>2.e-5;count+=1
            solo=analytic[k][1]
            opposite+=actual*solo<0 and min(abs(actual),abs(solo))>1.e-7
        bidir+=len(vals)-len(expected);start=end
    return dict(sample=len(pick),count=count,bidir=bidir,err=err,wrong=wrong,opposite=int(opposite))

def prepare35(e,n,w,A,B,coef,c0,goal):
    ma,mb=[make(x,reference_cam(w,x),coef,c0) for x in (A,B)]
    N=len(c0);h,b=w['z'].shape[-2:];bank=[];reports=[]
    scores=c0.new_zeros(N,6)
    for i,(k,r) in enumerate(zip(w['K'],w['E'])):
        tic=time.monotonic()
        cam=calibration(k,r,h,b)
        pair=tuple(torch.stack([x,y],1).flatten(0,1).contiguous()
                   for x,y in zip(query(cam,ma),query(cam,mb)))
        p,stats=incidence(e,k,r,h,b,pair,1)
        ptr,slot=p['ptr'],p['ids']
        a=p['g']*pair[4].flatten()[slot.long()]
        assert a.max()<=.86 and a.min()>=0
        a=torch.where(a>=1./255.,a,0.)
        q=(ptr,slot,a,p['z'],goal[i].flatten().contiguous());bank.append(q)
        twin,joins=both35(slot,ptr,N)
        suffix=torch.empty_like(a);detail=torch.zeros_like(a)
        e('switch35',h*b,*q,twin,suffix,detail,scores,h*b)
        control=test35(q,detail,350000+n*3+i)
        stats.update(**control,scan=n,cam=i,paired=joins,seconds=time.monotonic()-tic)
        reports.append(stats)
        print('FORMULA',n,i,len(slot),joins,control,flush=True)
        assert control['err']<=2.e-5 and not control['wrong']
        del suffix,detail,twin,p,pair
    assert torch.isfinite(scores).all()
    return bank,scores,reports

def replay35(e,bank,flag):
    choice=flag.int().contiguous();out=[]
    for q in bank:
        y=q[-1]
        x=y.new_zeros(len(y),4)
        e('replay35',len(y),*q,choice,x,len(y));out.append(x)
    x=torch.cat(out)
    err=float((x[:,0]-x[:,1]).abs().max())
    assert err<=ref35.TOL+2.e-5,err
    return x,dict(full=float(x[:,0].double().sum()),risk=float(x[:,1].double().sum()),
                 hits=int(x[:,3].sum()),bounded=err)

def compact35(e,w,H,coef,C,goal,rows):
    # Discard all inactive slots. Rebuild at the true compact size. Only the
    # physical rasterizer is used to accept/reject the median success count.
    M=make(H,reference_cam(w,H),coef,C);h,b=w['z'].shape[-2:]
    loss=0.;hits=changed=over=0;maxerr=0.;ls=0.;W=h*b
    for i,(k,r) in enumerate(zip(w['K'],w['E'])):
        state=query(calibration(k,r,h,b),M)
        p,z=incidence(e,k,r,h,b,state,1)
        tgt=goal[i].flatten().contiguous();a=state[4].flatten().contiguous()
        p.update(n=W,goal=tgt,factor=p['g'],depth=p['z'])
        v=direct34(e,p,2,a,a,1.,False)
        actual=(tgt>0)&(p['aa']>=.5)&((p['za']-tgt).abs()<=5.)
        obs=rows[i*W:i*W+W]
        err=(v[:,0]-obs[:,1]).abs()
        ls+=float(err.double().sum());maxerr=max(maxerr,float(err.max()))
        over+=int((err>2.e-5).sum())
        loss+=float(v[:,0].double().sum());hits+=int(actual.sum())
        changed+=int((actual!=(obs[:,3]>0)).sum())
        del p,state
    return dict(compact=loss,correct=hits,changed=changed,sumerr=ls,maxerr=maxerr,over=over)

def self_z(w,H):
    return 1.e3*torch.cat([x@T(e)[2,:3]+T(e)[2,3] for x,e in zip(H[0].chunk(3),w['E'])])

def rank35(x,ok,count):
    ids=torch.where(ok)[0];order=torch.argsort(x[ids],stable=True)
    flag=torch.zeros_like(ok);flag[ids[order[:count]]]=True
    assert int(flag.sum())==count
    return flag

ARMS35=['Parent','All','Half','Random','Center','Front','Solo','Ungated','Pair']
@torch.no_grad()
def run35(n,tag,alt,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved35(n,tag,lock,ARMS35):
        assert receipt35(n,tag)[1]['alternative']==alt
        return
    d=out35(n,tag);files={}
    w,Y,mask,A,B,coef,counts=endpoints(n,alt)
    c0=T(w['rgb']).reshape(-1,3)/255.
    e=Device(d,PROGRAM_W+EXTRA,('collect','direct34','switch35','replay35'))
    goal=torch.where(mask,Y,0.).contiguous()
    moved=torch.stack([(x!=y).any(1) for x,y in zip(A[:3],B[:3])]).any(0)
    motion=(A[0]-B[0]).norm(dim=1)*1000.
    N=len(moved);eligible=int(moved.sum());valid=int(mask.sum())
    print('ENDPOINT',n,alt,N,eligible,valid,float(motion.mean()),flush=True)
    bank,scores,tests=prepare35(e,n,w,A,B,coef,c0,goal)
    table(d/'formula.csv',tests)
    proposed=scores[:,0];nointer=scores[:,1]
    solo_only=(proposed*nointer<0)&(proposed.abs()>1.e-7)&(nointer.abs()>1.e-7)
    cnt=int((moved&(proposed< -1.e-7)).sum())
    seed=35000+n
    random=T(np.random.default_rng(seed).random(N).astype(np.float32))
    tgt=goal.flatten();diff=(self_z(w,B)-tgt).abs()-(self_z(w,A)-tgt).abs()
    baseline=torch.where(tgt>0,diff,(random-.5)*1.e-6)
    allrows=[];variants={};cache={};p0=None
    def inspect(key,flag):
        nonlocal p0
        t=time.monotonic();hash0=digest([flag])
        if hash0 not in cache:
            x,v=replay35(e,bank,flag)
            v.update(compact35(e,w,hybrid35(A,B,flag),coef,c0,goal,x))
            cache[hash0]=v
        v=cache[hash0]
        if key=='Parent':p0=v
        delta=v['compact']-p0['compact'];pred=float(proposed[flag].double().sum())
        row=dict(scan=n,alternative=alt,arm=key,total=N,candidate=eligible,valid=valid,negative=cnt,
            flips=int((moved&solo_only).sum()),selected=int(flag.sum()),prediction=pred,
            additive=float(nointer[flag].double().sum()),delta=delta,
            improvement=v['correct']-p0['correct'],opposite=int(delta*pred<0. and min(abs(delta),abs(pred))>1.e-6),
            passguard=int(v['correct']>=p0['correct'] and delta<0.),seconds=time.monotonic()-t,
            action=hash0,**v)
        allrows.append(row);table(d/'batch.csv',allrows);variants[key]=flag
        print('BATCH',n,key,row['selected'],round(pred,5),round(delta,5),row['improvement'],v['changed'],v['over'],flush=True)
        return row
    winner=inspect('Parent',torch.zeros_like(moved))
    for div,name in zip((1,2,4,8),('Ungated','Top2','Top4','Top8')):
        trial=inspect(name,rank35(proposed,moved,cnt//div))
        if trial['passguard'] and trial['compact']<winner['compact']:winner=trial
    size=winner['selected']
    inspect('Pair',variants[winner['arm']]);inspect('All',moved)
    inspect('Half',rank35(random,moved,eligible//2))
    for key,vv in [('Random',random),('Center',baseline),('Front',scores[:,2]),('Solo',scores[:,1])]:
        inspect(key,rank35(vv,moved,size))
    report=dict(scan=n,alternative=alt,candidates=eligible,negative=cnt,winner=winner['arm'],selected=size,
        movements=float(motion.mean()),moved1=int((motion>1.).sum()),
        invisible=int((moved&(scores[:,4]==0)).sum()),unresolved=int((moved&(proposed.abs()<=1.e-7)).sum()),
        shared=int((moved&(scores[:,5]>0)).sum()),opposite=int((moved&solo_only).sum()),
        edits=int((variants['Solo']!=variants['Pair']).sum()),isolated=int((scores[:,5]==0).sum()))
    print('POLICY',report,flush=True);table(d/'policy.csv',[report])
    archive(d,files,'masks',**{k:f.cpu().numpy() for k,f in variants.items()})
    archive(d,files,'ranks',scores=scores.cpu().numpy(),eligible=moved.cpu().numpy(),
        self_z=baseline.cpu().numpy(),motion=motion.cpu().numpy(),random=random.cpu().numpy())
    finish35(n,tag,d,files,__file__,tic,type='actions',lock=lock,arms=ARMS35,alternative=alt,
        tests=tests,policy=report,seed=seed,first=digest(A[:3]),second=digest(B[:3]),
        proof=io.sha(Path(ref35.__file__)),counts=counts)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--alternative',choices=('Band','Mid'),required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    lock=freeze35(parents34(DEV)+['34WF','34Gr' if a.alternative=='Band' else '34PA'],DEV)
    for n in a.scan:run35(n,a.out,a.alternative,lock)
