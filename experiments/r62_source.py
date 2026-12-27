"""62A Single-field source-correlated crossing. Only source inputs are used."""
from pathlib import Path
import torch,numpy as np,sys,math
from r61_order import k,T,J,sha,O,KERNEL,replay,verify,source,readfield
from r59_extract import run
P=sha(Path(__file__).resolve())
TAGS=['Chart','Scramble','One','Next','FreeChart']
SEQ=r"""
extern "C" __global__ void crossing(const int *ptr,const int *ids,const float *g,const float *x,
 const int *group,const int *old,int *result,float *diff,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int h=-1,s=-1,u=-1,next=-1;
 double z[3]={0.,0.,0.},r[3]={0.,0.,0.};
 double t=1.,err=0.;
 for(int j=ptr[i];j<ptr[i+1];++j){
   int a=ids[j];float v=x[a]*g[j];if(v<1.f/255.f)continue;
   int b=a/n,c=group[a];
   if(v>z[b])z[b]=v;
   if(v>r[c])r[c]=v;
   t*=1.-(double)v;
   double chart=(1.-z[0])*(1.-z[1])*(1.-z[2]);
   double other=(1.-r[0])*(1.-r[1])*(1.-r[2]);
   if(t-chart>err)err=t-chart;
   if(t-other>err)err=t-other;
   if(h<0 && chart<=.5)h=j;
   if(s<0 && other<=.5)s=j;
   if(u<0 && v>=.5f)u=j;
   if(next<0 && old[i]>=0 && j>old[i])next=j;
 }
 result[i]=h;result[n+i]=s;result[2*n+i]=u;result[3*n+i]=next;diff[i]=err;
}
"""
def device():
    d=J/'cache'/('62source-'+P[:12]);d.mkdir(parents=True,exist_ok=True)
    return k.Device(d,O.KERNEL+KERNEL+SEQ,('collect','onset','crossing'))
def check(q,x,order,old,out):
    n=q['n'];ptr=q['ptr'].cpu().numpy()
    subset=torch.linspace(0,n-1,73,device=x.device).long()
    a=q['ids'].long()
    v=(q['factor']*x[a]).cpu().numpy();src=(a//n).cpu().numpy();perm=order[a].cpu().numpy()
    od=old.cpu().numpy();reference=out.cpu().numpy()
    for row in subset.tolist():
        ii=[j for j in range(ptr[row],ptr[row+1]) if v[j]>=np.float32(1./255.)]
        obs=[]
        for table in (src,perm):
            m=[0.,0.,0.];found=-1
            for j in ii:
                r=table[j];m[r]=max(m[r],float(v[j]))
                if math.prod(1.-t for t in m)<=.5:found=j;break
            obs.append(found)
        obs.append(next((j for j in ii if v[j]>=.5),-1))
        obs.append(next((j for j in ii if od[row]>=0 and j>od[row]),-1))
        assert obs==reference[:,row].tolist()
def build(w,u,b,trip,n,data,med):
    e=device();geo,base,_=readfield(n)
    assert torch.equal(base,T(med['z']))
    M=504*672
    rng=torch.Generator(device=base.device).manual_seed(620100+n)
    order=(torch.randperm(3*M,generator=rng,device=base.device)//M).int().contiguous()
    assert torch.bincount(order.long()).tolist()==[M]*3
    grid={t:[] for t in TAGS};diag={t:[] for t in TAGS}
    for i in range(3):
        q=source(w,geo,e,i);x,j,z=replay(e,q,geo)
        assert verify(z,base[i]).all() and q['n']==M and len(x)==3*M
        assert q['ids'].min()>=0 and q['ids'].max()<3*M
        picks=j.new_empty((4,M));err=z.new_empty(M)
        e('crossing',M,q['ptr'],q['ids'],q['factor'],x,order,j,picks,err,M)
        worst=float(err.max())
        assert worst<=1.e-12
        check(q,x,order,j,picks)
        orig=base[i].flatten();hit=j>=0
        for t,l in zip(TAGS,list(picks)+[picks[0]]):
            valid=(l>=0)&hit
            early=valid&(l<j)
            # Any apparent lead over FP32 must be a numerical tie. In
            # that event always use the old hit to avoid a forward change.
            for r in torch.where(early)[0].tolist():
                left=int(q['ptr'][r]);right=int(l[r])+1
                v=q['factor'][left:right]*x[q['ids'][left:right].long()]
                trans=(1.-v[v>=1./255.].double()).prod()
                assert abs(float(trans)-.5)<max(1,len(v))*1.3e-7
            y=q['depth'][l.clamp_min(0).long()]
            gap=y.double()-orig.double()*1000.
            use=valid&~early&(j!=l)&((y-orig*1000.).abs()>=.0002)
            if t!='FreeChart':use=use&(gap>0.)&(gap<=2.5)
            v=torch.where(use,(y.double()/1000.).float(),orig)
            change=(v.double()-orig.double())*1000.
            if t!='FreeChart':assert change.min()>=0. and change.max()<=2.5001
            assert torch.equal(v>.01,hit)
            row=dict(camera=i,valid=int(hit.sum()),failed=int((hit&~valid).sum()),same=int((hit&(j==l)).sum()),
               early=int(early.sum()),eligible=int(use.sum()),moved=int((v!=orig).sum()),near=int((v<orig).sum()),
               long=int((change.abs()>2.5001).sum()),avg=float(change.mean()),mae=float(change.abs().mean()),prefix=worst)
            diag[t].append(row);grid[t].append(v.view(504,672))
            print('SOURCE',n,i,t,row['failed'],row['same'],row['early'],row['moved'],row['mae'],worst,flush=True)
    return ({t:k.arr(torch.stack(v)) for t,v in grid.items()},diag)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    run('R62A',P,TAGS,build,'62limitA',1850000000,'Correlated first-hit union within source charts. Original detection and positive same-band acceptance. No label or auxiliary fit.')
