"""R35C3. Conditional optical invariants for a bank of mutually exclusive proposals.
For each ray, enumerate each individual once, summing its maximum possible charge.
Exactness of the worst prefix is conditional on a fixed list and independent choices.
"""
from .r35_query import *
from . import r33_bound as old
from . import r35_coupon as ref
from .r35_state import get35
import hashlib
TOL35=.01
RULES=['Near','Far','Sum','Exclusive']
PROGRAM35=KERNEL+old.BOUND+r"""
extern "C" __global__ void levy35(
 const int *ptr,const int *ids,const float *g,const float *a,
 const int *twin,float *head,float *charge,float *weight,float *rows,int n,int N,int L,float B){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int p=ptr[i],end=ptr[i+1];float t=1.f,ceiling=-1.f;
 float h[4]={0.f,0.f,0.f,0.f};float c[4]={0.f,0.f,0.f,0.f};
 int count=0;
 for(int j=p;j<end;j++){
    int id=ids[j];float v=g[j]*a[id];if(v<1.f/255.f)v=0.f;
    if(id<N){
       float u=t*(1.f-v);
       if(t>.5f&&u<=.5f)ceiling=logf(2.f*t);
       t=u;
       continue;
    }
    count++;
    float x=t>.5f?-log1pf(-v):0.f,y=t*v;
    head[j]=x;charge[j]=y;
    int k=(id-N)&1;h[k]+=x;c[k]+=y;h[2]+=x;c[2]+=y;
    int m=twin[j];
    if(m>j)continue;
    h[3]+=m>=p?fmaxf(x,head[m]):x;
    c[3]+=m>=p?fmaxf(y,charge[m]):y;
 }
 if(!count)return;
 if(ceiling<0.f)ceiling=logf(2.f*t);
 float amax=fmaxf(0.f,ceiling-.0005f),bmax=B-1.e-6f;
 float *row=rows+i*14;
 row[0]=amax;row[1]=count;
 for(int l=0;l<4;l++){
    row[2+3*l]=h[l];row[3+3*l]=c[l];
    row[4+3*l]=fminf(h[l]>amax?amax/h[l]:1.f,c[l]>bmax?bmax/c[l]:1.f);
 }
 for(int j=p;j<end;j++){
    int id=ids[j];if(id<N)continue;
    int a=(id-N)&1,b=(id-N)>>1;
    for(int l=0;l<4;l++){
       if(l<2&&l!=a)continue;
       float k=fminf(head[j]>0.f&&h[l]>amax?amax/h[l]:1.f,
                     charge[j]>0.f&&c[l]>bmax?bmax/c[l]:1.f);
       if(k<1.f)atomicMin((int*)(weight+l*L+b),__float_as_int(k));
    }
 }
}
"""

def twin35(slot,ptr,N,L):
    pos=torch.where(slot>=N)[0]
    who=(slot[pos]-N)>>1
    r=torch.searchsorted(ptr[1:].contiguous(),pos.int(),right=True)
    assert (ptr[r]<=pos).all() and (ptr[r+1]>pos).all()
    key,order=(r.long()*L+who).sort()
    twice=key[1:]==key[:-1]
    assert not (twice[1:]&twice[:-1]).any()
    j=pos[order[:-1][twice]];k=pos[order[1:][twice]]
    assert (((slot[j]-N)^(slot[k]-N))==1).all()
    twin=torch.full_like(slot,-1);twin[j]=k.int();twin[k]=j.int()
    return twin,len(j)

def bound35(engine,G,L,F,k,e,h,b,weights,limit=TOL35):
    N=len(G[0]);size=len(L[0]);assert len(F[0])==size
    added=tuple(torch.stack([x,y],1).flatten(0,1).contiguous() for x,y in zip(L,F))
    Q=fuse([G,added])
    assert Q[4].max()<=.86 and Q[3].min()>=0. and Q[3].max()<=1.
    p,m=incidence(engine,k,e,h,b,Q,1)
    assert m['changed']<.001*h*b and m['mean_c']<.0001
    ids=p['ids'];twins,count=twin35(ids,p['ptr'],N,size)
    head=torch.empty_like(p['g']);charge=torch.empty_like(head)
    stats=weights.new_zeros(h*b,14)
    engine('levy35',h*b,p['ptr'],ids,p['g'],Q[4].flatten().contiguous(),twins,head,charge,
            weights,stats,h*b,N,size,float(limit))
    assert weights.shape==(4,size) and (weights>=0.).all() and (weights<=1.).all()
    assert torch.isfinite(stats).all()
    live=stats[:,1]>0
    selected=stats[live];out=[]
    for i,arm in enumerate(RULES):
        thickness=selected[:,2+3*i];light=selected[:,3+3*i]
        out.append(dict(arm=arm,rays=h*b,any=int(live.sum()),twins=count,cost=float(light.double().sum()),
           budget=float(thickness.double().sum()),blocked=int((selected[:,4+3*i]<1).sum()),
           exceed_z=int((thickness>selected[:,0]).sum()),exceed_c=int((light>limit-1.e-6).sum()),
           rescued=int(((selected[:,10]<1)&(selected[:,4+3*i]>=1.)).sum())))
    return out

def scale35(L,weights):
    assert len(L[0])==len(weights)
    return (*L[:4],(L[4]*weights[:,None]).contiguous())

def source35(eng,G0,L,F,w,keep_old=True):
    weights=L[0].new_ones(4,len(L[0]));audit=[]
    flags=torch.zeros((2,len(L[0])),dtype=torch.int32,device='cuda')
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        a=bound35(eng,G0,L,F,k,e,H,W,weights)
        audit.extend(dict(view=int(w['ids'][i]),**v) for v in a)
        if keep_old:
            for j,v in enumerate([L,F]):
                old.grant(eng,calibration(k,e,H,W),fuse([G0,v]),len(G0[0]),TOL35,
                          flags[j],L[0].new_zeros(len(L[0])))
    assert (weights[2]<=weights[3]+1.e-5).all()
    return {**dict(zip(RULES,weights)),'OldNear':(flags[0]==0).float(),'OldFar':(flags[1]==0).float()},audit

def safety35(Q,base,k,e):
    z,c,alpha=observe35(Q,k,e);a0=compare35(base,(z,c,alpha))
    err=(base[0]-z).abs()
    a0.update(depth=int((err>.01).sum()),bits=int((err!=0.).sum()),alpha=float((base[2]-alpha).abs().max()))
    return a0,err

def revoke35(eng,G,L,bases,w):
    keep=torch.ones(len(L[0]),device='cuda',dtype=torch.bool);N=len(G[0])
    for trial in range(5):
        A=fuse([G,take35(L,keep)])
        reject=torch.zeros_like(keep)
        for i,(k,e) in enumerate(zip(w['K'],w['E'])):
            info,err=safety35(A,bases[i],k,e)
            if not info['depth']:continue
            p,stats=incidence(eng,k,e,H,W,A,1)
            idx=torch.where(p['ids']>=N)[0]
            rows=torch.searchsorted(p['ptr'][1:].contiguous(),idx.int(),right=True)
            hits=(err.flatten()[rows]>.01)
            atoms=p['ids'][idx[hits]].long()-N
            reject[torch.where(keep)[0][atoms]]=True
        if not reject.any():break
        if trial==4:keep.zero_()
        else:keep&=~reject
    return keep.float(),trial

def protect35(w,G,L,F,eng):
    info,trace=source35(eng,G,L,F,w)
    bases=[observe35(G,k,e) for k,e in zip(w['K'],w['E'])]
    info['LocalNear'],u=revoke35(eng,G,L,bases,w)
    info['LocalFar'],v=revoke35(eng,G,F,bases,w)
    return info,trace,bases,[u,v]

@torch.no_grad()
def protect_stage(n,tag,src,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    keys=RULES+['OldNear','OldFar','LocalNear','LocalFar']
    if saved35(n,tag,lock,keys):return
    d=out35(n,tag);files={};summary=[];ledger=[];audit=[];tst=ref.prove()
    print('ENUM',tst,flush=True)
    e0=Device(d,PROGRAM35,('collect','budgets','levy35'))
    q=receipt35(n,src)[1]
    assert q['type']=='queries' and q['lock']==freeze35(CONFIG,DEV)
    for v in SOURCES:
        w,_,G,t,_=fold35(n,v);blob=get35(n,src,f'query{v}')
        L,F=[tuple(T(blob[x+str(i)]) for i in range(5)) for x in ('near','far')]
        meta=q['fold'][str(v)]
        assert digest(L)==meta['near'] and digest(F)==meta['far'] and digest(G)==meta['base']
        data,tr,bases,loops=protect35(w,G,L,F,e0)
        anchor=dict(scan=n,omitted=v)
        ledger.extend(dict(**anchor,**p) for p in tr)
        assert list(data)==keys
        archive(d,files,'cap'+str(v),**{k:cpu35(a) for k,a in data.items()})
        for key,weight in data.items():
            summary.append(dict(**anchor,arm=key,off=int((weight==0).sum()),weak=int((weight<1).sum()),
                   total=len(weight),mass=float(weight.double().sum()),loops=loops[int(key=='LocalFar')] if key.startswith('Local') else 0))
            options=[('near',L),('far',F)]
            if key.endswith('Near'):options=options[:1]
            elif key.endswith('Far'):options=options[1:]
            for role,layer in options:
                A=fuse([G,scale35(layer,weight)])
                for j,(k,e) in enumerate(zip(w['K'],w['E'])):
                    info,err=safety35(A,bases[j],k,e)
                    audit.append(dict(**anchor,arm=key,role=role,view=int(w['ids'][j]),**info))
        for f0,r in [('summary',summary),('loads',ledger),('safety',audit)]:table(d/(f0+'.csv'),r)
        print('PROTECTED',n,v,len(L[0]),[int((x<1).sum()) for x in data.values()],sum(x['depth'] for x in audit),
                  round(time.monotonic()-tic,2),flush=True)
    strict=[x for x in audit if x['arm'] in RULES]
    errors=sum(int(x['depth']>0 or x['peak_rgb']>TOL35+2.e-4/.14+1.e-5 or x['alpha']>TOL35+2.e-4/.14+1.e-5) for x in strict)
    finish35(n,tag,d,files,__file__,tic,lock=lock,arms=keys,type='protected',violations=errors,src=src,
           test=tst,coupon=io.sha(Path(ref.__file__)),limit=TOL35)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    a=p.parse_args();lock=freeze35([a.source],DEV)
    for n in a.scan:protect_stage(n,a.out,a.source,lock)
