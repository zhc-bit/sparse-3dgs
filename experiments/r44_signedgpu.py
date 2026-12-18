"""R44A paired visibility. Thresholding in fixed-point optical depth keeps
integer attribution independent of atomicAdd scheduling and summation order.
The true renderer remains the authority for all edit protection decisions.
"""
import numpy as np
import torch
from . import r33_order as O, r44_signed as S
from . import r44_real as R
from .r44_real import sh,L,rec,P
KERNEL=O.KERNEL+r"""
extern "C" __global__ void signed44(
 const int *ptr,const int *ids,const float *weight,const float *att,
 const int *owner,const int *order,int *cost,int *counts,int *report,
 int rays,int n,int size,int threshold){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rays)return;
 int lo=ptr[i],hi=ptr[i+1];long long base=0,add=0,drop=0;
 for(int t=lo;t<hi;t++){
   int k=ids[t];float a=weight[t]*att[k];
   int c=a<1.f/255.f?0:__double2int_rn(-log1p(-(double)a)*16777216.);
   cost[t]=c;
   if(k<n){base+=c;if(owner[k]>=0)drop+=c;}else add+=c;
 }
 int *s=report+8*i;
 int before=(base>=threshold),after=(base+add-drop>=threshold),extra=(base+add>=threshold);
 s[0]=before;s[1]=after;s[2]=extra;
 // If even independent extreme bounds cannot change the hit, return.
 if(base-drop>=threshold||base+add<threshold)return;
 s[7]=1;
 for(int a=lo;a<hi;a++){
   int j=owner[ids[a]];if(j<0||!cost[a])continue;
   bool first=true;
   for(int t=lo;t<a;t++)if(cost[t]&&owner[ids[t]]==j){first=false;break;}
   if(!first)continue;
   int plus=0,minus=0,also=0;
   long long dj=0,wj=0;
   for(int t=a;t<hi;t++){
     int k=ids[t];
     if(owner[k]==j){
        if(k<n)dj-=cost[t];else {dj+=cost[t];wj+=cost[t];}
     }
   }
   if(!dj&&!wj)continue;
   for(int m=0;m<16;m++){
     long long f=base,e=base;
     const int *p=order+m*size;int mark=p[j];
     for(int t=lo;t<hi;t++){
        int id=ids[t],other=owner[id];
        if(other<0||!cost[t]||p[other]>=mark)continue;
        if(id<n)f-=cost[t];else{f+=cost[t];e+=cost[t];}
     }
     plus+=(f<threshold&&f+dj>=threshold);
     minus+=(f>=threshold&&f+dj<threshold);
     also+=(e<threshold&&e+wj>=threshold);
   }
   if(plus){atomicAdd(counts+size+j,plus);s[3]+=plus;}
   if(minus){atomicAdd(counts+2*size+j,minus);s[4]+=minus;}
   if(also){atomicAdd(counts+j,also);s[5]+=also;}
 }
 s[6]=(s[3]-s[4]!=16*(after-before)||s[5]!=16*(extra-before));
}
extern "C" __global__ void subset44(
 const int *ptr,const int *ids,const int *owner,const int *cost,
 const int *chosen,int *out,int rays,int n,int size,int bands,int threshold){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rays)return;
 for(int b=0;b<bands;b++){
   long long z=0;const int *take=chosen+b*size;
   for(int t=ptr[i];t<ptr[i+1];t++){
     int k=ids[t],p=owner[k];
     if(p<0||((k<n)!=(take[p]!=0)))z+=cost[t];
   }
   out[b*rays+i]=(z>=threshold);
 }
}
extern "C" __global__ void conflict44(
 const int *ptr,const int *ids,const int *owner,const int *bad,
 int *touched,int rays){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=rays||!bad[i])return;
 for(int u=ptr[i];u<ptr[i+1];u++){
    int a=owner[ids[u]];if(a>=0)atomicExch(touched+a,1);
 }
}
"""
def engine(path):
    assert S.UNIT==1<<24 and S.R==16
    return O.Device(path,KERNEL,('collect','signed44','subset44','conflict44'))
def I(x):return torch.as_tensor(x,device='cuda',dtype=torch.int32).contiguous()
def make(n,parents,scene):
    return I(S.owners(n,parents)),I(S.orders(scene,len(parents)))
@torch.no_grad()
def evaluate(driver,r,att,n,owner,rank):
    p=len(r['ptr'])-1;L=rank.shape[1]
    assert rank.shape==(16,L) and owner.shape==(n+2*L,)
    assert 0<p<2**26 and 0<L<2**26 and n>0 and rank.is_contiguous()
    assert owner.shape==att.shape and float(att.max())<=float(np.float32(.86)) and float(att.min())>=0
    assert r['ids'].numel()==r['g'].numel() and r['ids'].numel()>0
    assert int(r['ids'].min())>=0 and int(r['ids'].max())<len(att)
    assert r['ids'].dtype==owner.dtype==rank.dtype==r['ptr'].dtype==torch.int32
    assert r['g'].dtype==att.dtype==torch.float32
    assert r['ptr'][0]==0 and int(r['ptr'][-1])==len(r['ids'])
    cost=torch.empty_like(r['ids']);evidence=owner.new_zeros((3,L));report=owner.new_zeros((p,8))
    driver('signed44',p,r['ptr'],r['ids'],r['g'],att,owner,rank,cost,evidence,report,p,n,L,S.THRESH)
    totals=report.sum(0,dtype=torch.int64)
    assert not int(totals[6]),totals
    chk=evidence.sum(1,dtype=torch.int64)
    assert torch.equal(chk,totals[[5,3,4]])
    assert int(chk[1]-chk[2])==16*int(totals[1]-totals[0]) and int(chk[0])==16*int(totals[2]-totals[0])
    return evidence,report,cost

def subset(driver,r,owner,n,cost,chosen):
    p=len(r['ptr'])-1;L=(len(owner)-n)//2
    assert chosen.ndim==2 and chosen.shape[1]==L and len(chosen)*p<2**30
    assert cost.shape==r['ids'].shape and chosen.dtype==torch.int32 and len(chosen)>0
    assert int(chosen.min())>=0 and int(chosen.max())<=1
    out=chosen.new_empty(len(chosen),p)
    driver('subset44',p,r['ptr'],r['ids'],owner,cost,chosen,out,p,n,L,len(chosen),S.THRESH)
    return out.bool()
def conflicts(driver,r,owner,mask,L):
    # Over-approximate, including suppressed events and support up to alpha=.86.
    p=len(r['ptr'])-1
    assert mask.numel()==p and mask.dtype==torch.bool and owner.dtype==torch.int32
    assert owner.shape[0]>int(r['ids'].max()) and int(owner.max())<L
    out=owner.new_zeros(L)
    driver('conflict44',p,r['ptr'],r['ids'],owner,mask.flatten().to(torch.int32).contiguous(),out,p)
    return out.bool()

def children(S0,index,mode='Area'):
    item=L.split(S0.s,index,np.arange(len(index)),mode)
    value=sh.tensors({k:v.copy() for k,v in item.content.items()})
    return item,value

def combined(S0,v,Y):
    _,a=R.forward(S0.obj,v);_,b=R.forward(Y,v)
    return tuple(torch.cat((p,q),0).contiguous() for p,q in zip(a,b))
def pairs(driver,S0,v,Y):
    g=combined(S0,v,Y)
    r,diag=O.incidence(driver,v.k,v.e,v.height,v.width,g,1)
    assert diag['changed']<=max(1,diag['n']*.001) and diag['mean_c']<.0001,diag
    return r,g[-1].flatten(),diag
def cropmask(ids,size):
    a=np.zeros((len(ids),size),'i4')
    for b,idx in enumerate(ids):
        rr=np.asarray(idx)
        if not len(rr):continue
        assert rr.dtype.kind in 'iu' and rr.min()>=0 and rr.max()<size and len(np.unique(rr))==len(rr)
        a[b,rr]=1
    return I(a)
def replay(driver,r,owner,n,cost,ids):
    chosen=cropmask(ids,(len(owner)-n)//2)
    return subset(driver,r,owner,n,cost,chosen)
def compare_hits(pred,truth):
    z=pred.flatten();t=truth.flatten()
    assert z.dtype==t.dtype==torch.bool and z.shape==t.shape
    return dict(pred=int(z.sum()),target=int(t.sum()),disagree=int((z!=t).sum()),
       spurious=int((z&~t).sum()),missed=int((~z&t).sum()))

def arithmetic(driver):
    rows=[]
    for i,(parents,a) in enumerate(S.examples()):
        L=len(parents);n=a.shape[1]-2*L
        x,y=S.oracle(a,parents,S.orders(i+24,L))
        owner,rank=make(n,parents,24+i)
        # Dense and sparse orderings. Children are deliberately nonconsecutive.
        rng=np.random.default_rng(44103+i)
        for b in range(2):
            seq=[rng.permutation(np.flatnonzero(u) if b else np.arange(len(u))) for u in a]
            pre=np.r_[0,np.cumsum(list(map(len,seq)))]
            take=np.concatenate(seq)
            hits=a[np.repeat(np.arange(len(a)),np.diff(pre)),take]
            r=dict(ptr=I(pre),ids=I(take),g=torch.as_tensor(hits,device='cuda').contiguous())
            # Encode the per-event opacity using a shared legal peak and variable footprint.
            att=torch.full((a.shape[1],),.86,device='cuda')
            r['g']=r['g']/.86
            # Include only tests whose effective rounded alpha is used in both references.
            eff=a/np.float32(.86)*np.float32(.86)
            x0,y0=S.oracle(eff,parents,S.orders(i+24,L))
            z,t,c=evaluate(driver,r,att,n,owner,rank)
            np.testing.assert_array_equal(sh.numpy(z),x0);np.testing.assert_array_equal(sh.numpy(t),y0)
            check=np.arange(0,L,2);rest=np.arange(1,L,2)
            got=replay(driver,r,owner,n,c,[[],np.arange(L),check,rest])
            for j,idx in enumerate([[],np.arange(L),check,rest]):
                keep=np.ones(n+2*L,bool);keep[n:]=False
                for k in idx:keep[parents[k]]=False;keep[n+2*k:n+2*k+2]=True
                np.testing.assert_array_equal(sh.numpy(got[j]),S.optical(eff[:,keep]).sum(1)>=S.THRESH)
            bad=np.arange(len(a))%3==1
            expected=np.zeros(L,bool);owners=sh.numpy(owner)
            for u in np.where(bad)[0]:
                for k in seq[u]:
                    j=int(owners[k])
                    if j>=0:expected[j]=True
            out=conflicts(driver,r,owner,torch.as_tensor(bad,device='cuda'),L)
            np.testing.assert_array_equal(sh.numpy(out),expected)
            rows.append(dict(scene=i,format=b,N=len(a),p=L,events=len(take),
                quantized=int(np.sum(y0[:,:3]!=y[:,:3])),changed=int(np.sum(x0!=x))))
    assert len(rows)==16
    return rows
