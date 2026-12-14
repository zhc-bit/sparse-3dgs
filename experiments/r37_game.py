"""R37A. Counterfactual ray games on the immutable three-view 2DGS representation.
Scoring uses no held camera, masks, scan or target. The only priors are
source image intrinsics, camera centres and the predicted depth charts.
"""
from .r37_state import *
import math
NREP=16
FIELDS=['Visible','Miss','Solo','Share','Pivot','Coalition','Support','Votes0']
RULES=['Random','Short','Visible','Miss','Solo','Share','Pivot']
GAME=KERNEL+r"""
extern "C" __global__ void game(
 const int *ptr, const int *ids, const float *g,const float *att,
 const int *order,float *val,float *out,int p,int N,int L,int R){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=p)return;
 int a=ptr[row],b=ptr[row+1],l=0;float T=1.f;
 double charge=0.,largest=0.;
 for(int j=a;j<b;++j){
   int k=ids[j];float v=g[j]*att[k];if(v<1.f/255.f)continue;
   if(k<N){T*=1.f-v;continue;}
   double x=-log1p(-(double)v);l++;charge+=x;largest=fmax(largest,x);
   atomicAdd(val+(k-N),T*v);
 }
 float *t=out+row*6;
 t[0]=T>.5f;t[1]=l;
 if(!l||T<=.5f)return;
 double gap=log(2.*(double)T);
 bool live=charge>=gap,cooperative=largest<gap;
 t[2]=live;t[3]=live&&cooperative;t[4]=gap;t[5]=charge;
 for(int j=a;j<b;++j){
   int k=ids[j];if(k<N)continue;
   float v=g[j]*att[k];if(v<1.f/255.f)continue;
   double x=-log1p(-(double)v);int i=k-N;
   atomicAdd(val+L+i,(float)x);
   if(x>=gap)atomicAdd(val+2*L+i,1.f);
   if(!live)continue;
   atomicAdd(val+3*L+i,(float)(x/charge));
   atomicAdd(val+6*L+i,1.f);
   for(int m=0;m<R;m++){
      int rank=order[m*L+i];double before=0.;
      for(int d=a;d<b;d++){
         int k2=ids[d];if(k2<N||order[m*L+k2-N]>=rank)continue;
         float v2=g[d]*att[k2];if(v2>=1.f/255.f)before-=log1p(-(double)v2);
         if(before>=gap)break;
      }
      if(before<gap&&before+x>=gap){
         atomicAdd(val+4*L+i,1.f);
         if(cooperative)atomicAdd(val+5*L+i,1.f);
         if(!m)atomicAdd(val+7*L+i,1.f);
      }
   }
 }
}
"""
def unit37(v):return v/np.linalg.norm(v)
def paths37(w):
    C=np.stack([cpu35(origin36(e)) for e in w['E']])
    scale=np.linalg.norm(C[:,None]-C[None],axis=2).max()
    for i,(k,e,c,z) in enumerate(zip(w['K'],w['E'],C,w['z'])):
        R=e[:3,:3].astype(float);target=c+R[2]*np.median(z)
        for rate in [.25,.6,1.]:
            for j in range(8):
                angle=j*np.pi/4
                pos=c+rate*scale*(R[0]*np.cos(angle)+R[1]*np.sin(angle))
                f=unit37(target-pos);x=unit37(np.cross(R[1],f));y=np.cross(f,x)
                ext=e.astype(float).copy();ext[:3,:3]=np.stack((x,y,f))
                ext[:3,3]=-ext[:3,:3]@pos
                assert np.linalg.norm(ext[:3,:3]@target+ext[:3,3]-[0,0,np.linalg.norm(target-pos)])<1.e-6
                assert abs(np.linalg.det(ext[:3,:3])-1.)<1.e-6
                yield dict(view=int(SOURCES[i]),translation=rate,angle=j),k,ext
def permutations37(n,L):
    rng=np.random.default_rng(370000+n)
    return torch.from_numpy(np.stack([rng.permutation(L).astype('i4') for _ in range(NREP)])).cuda()
def reduce37(dev,r,att,N,L,order):
    p=len(r['ptr'])-1
    a=att.new_zeros((len(FIELDS),L));t=att.new_zeros((p,6))
    dev('game',p,r['ptr'],r['ids'],r['g'],att,order,a,t,p,N,L,NREP)
    a=a.double();a[4:6]/=NREP
    active=t[:,2].bool();m=int(active.sum())
    assert float(a[4].sum())==m==float(a[7].sum())
    assert float(a[5].sum())==int(t[:,3].sum())
    assert abs(float(a[3].sum())-m)<max(.01,m*.00001)
    assert torch.isfinite(a).all()
    return a,t
def test37(dev):
    # An independent scalar game including joint-only rays, no feasible action,
    # a very weak alpha below the participation cutoff and alternative winning orders.
    v=[[.20,.25,.25,0.],[.15,.9*.86,.08,.7],[.3,.1,.1,0.],[.71,.32,.51,.6],[.49,.002,.006,.14]]
    ids=torch.tensor(list(range(4))*len(v),dtype=torch.int32,device='cuda')
    ptr=torch.arange(0,len(v)*4+1,4,dtype=torch.int32,device='cuda')
    g=T(v).reshape(-1);order=permutations37(1,3)
    got,u=reduce37(dev,dict(ids=ids,ptr=ptr,g=g),g.new_ones(4),1,3,order)
    a=np.zeros((len(FIELDS),3))
    for j,z in enumerate(v):
        T0=1.-z[0];w=np.array(z[1:]);w[w<1./255]=0
        a[0]+=T0*w
        if T0<=.5:continue
        cost=-np.log(1.-w);gap=math.log(2.*T0)
        a[1]+=cost;a[2]+=cost>=gap
        if cost.sum()<gap:continue
        a[3]+=cost/cost.sum();a[6]+=(w>0)
        for m,q in enumerate(cpu35(order)):
            h=T0
            for k in q.argsort():
                h*=1.-w[k]
                if h<=.5:
                    a[4,k]+=1./NREP;a[5,k]+=(cost.max()<gap)/NREP;a[7,k]+=(m==0)
                    break
    assert int(u[:,2].sum())==3 and int(u[:,3].sum())==1
    err=float(abs(cpu35(got)-a).max());assert err<1.e-5,err
    return err
def choose37(n,payload,count):
    L=len(payload['id']);rng=np.random.default_rng(370100+n);tie=rng.permutation(L)
    assert 0<count<=L
    out={}
    for k in RULES:
        if k=='Random':score=np.zeros(L)
        elif k=='Short':score=-payload['length'].astype(float)
        else:score=payload[k]
        pos=np.lexsort((tie,-score))[:count]
        out[k]=np.sort(pos)
    return out

@torch.no_grad()
def estimate37(n,ns,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved37(n,tag,lock,RULES):return
    d=out37(n,tag);files={};w,M,L,ann=candidates37(n,ns)
    dev=Device(d,GAME,('collect','game'))
    err=test37(dev)
    count=len(L[0]);order=permutations37(n,count)
    scores=order.new_zeros((len(FIELDS),count),dtype=torch.float64)
    rows=[];Ks=[];Es=[];checks=0
    start=time.monotonic()
    for i,(info,k,e) in enumerate(paths37(w)):
        cam=calibration(k,e,H,W)
        G=query(cam,M);N=len(G[0]);Q=compose36(G,L)
        r,m=incidence(dev,k,e,H,W,Q,1)
        assert m['changed']<.001*H*W and m['mean_c']<.0001
        a,t=reduce37(dev,r,Q[4].reshape(-1).contiguous(),N,count,order)
        miss=t[:,0].bool()
        fill=t[:,2].bool()
        parent=read36(cam,G)[0].flatten()
        typical=(parent==0)
        direct=typical&(r['aa']>=.5)
        dif=int((direct!=fill).sum());mp=int((typical!=miss).sum())
        assert max(dif,mp)<.001*H*W,(n,i,mp,dif)
        checks+=int(fill.sum())
        row=dict(scan=n,idx=i,**info,**m,miss=int(miss.sum()),empty=int((miss&(t[:,1]>0)).sum()),
            fill=int(fill.sum()),together=int(t[:,3].sum()),dif=dif,base=mp,actual=int(direct.sum()),
            **{k:float(x) for k,x in zip(FIELDS,a.sum(1))})
        rows.append(row);scores+=a;Ks.append(k);Es.append(e)
        del r,a,t
        if (i+1)%8==0:
            table(d/'virtual.csv',rows)
            print('FAN',n,i+1,checks,round(time.monotonic()-tic,2),flush=True)
    assert len(rows)==72 and checks==float(scores[4].sum())
    payload=dict(id=cpu35(ann['id']),length=cpu35(ann['length']),**dict(zip(FIELDS,cpu35(scores))))
    archive(d,files,'score',**payload)
    archive(d,files,'poses',K=np.stack(Ks),E=np.stack(Es))
    density=[];overlap=[]
    for limit in [20,40]:
        keep=choose37(n,payload,3*H*W//limit)
        for arm,ix in keep.items():
            density.append(dict(scan=n,ratio=limit,arm=arm,picked=len(ix),pool=count,
                **{k:float(payload[k][ix].sum()) for k in FIELDS},
                zeros=int((payload[arm][ix]==0).sum()) if arm in FIELDS else -1,
                length=float(payload['length'][ix].mean()),full=float((payload['Pivot']>0).mean())))
            for b,jx in keep.items():
                overlap.append(dict(scan=n,ratio=limit,arm=arm,other=b,total=len(ix),common=len(np.intersect1d(ix,jx))))
    table(d/'selection.csv',density);table(d/'overlap.csv',overlap)
    finish37(n,tag,d,files,__file__,tic,arms=RULES,lock=lock,type='estimate',pool=count,
        game=dev.sha,ranks=digest((order,)),views=len(rows),votes=checks,repeats=NREP,
        seed=370000+n,check=err,measure=time.monotonic()-start)
if __name__=='__main__':
    a,ns=args37()
    lock=freeze37([pool37(ns),trunk36(ns)],ns)
    for n in a.scan:estimate37(n,ns,a.out,lock)
