"""61A. Reconstruct the event sequence at original source pixels.
All readouts use already sealed optical axes and ray tables. No geometry labels."""
from pathlib import Path
import torch,numpy as np,sys,gc,math
from r53_build import A,B,J,R,k,T,sha,read,load
from r58_exchange import FINE
from experiments import r39_field as F,r33_order as O
P=sha(Path(__file__).resolve())
HIGH='9d36d8a9cd64cfb448333276c178aa88e27964b354b11a80c7d12b7d295cf351'
OUT=J/'reports/61Order'/P[:12]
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
def device():
    d=J/'cache'/('61order-'+P[:12]);d.mkdir(parents=True,exist_ok=True)
    return k.Device(d,O.KERNEL+KERNEL,('collect','onset'))
def readfield(n,label='Fine'):
    root,lock={'Fine':('R54C',FINE),'High':('R60B',HIGH)}[label]
    path=J/'results'/root;d=path/f'scan{n}';cell=d/label
    rec=read(d/'sealed.json',read(path/'dev-sealed.json',lock)[str(n)])
    R.match(cell/'verified.json',rec['cells'][label]);v=R.verify(cell)
    geo=load(cell/'geometry.npz')
    assert geo['axis'].shape==(1016064,2) and geo['reference'].shape==(1016064,)
    return geo,T(load(cell/'median.npz')['z']),v
def source(w,geo,engine,i):
    gain=T(geo['axis']).T.contiguous()
    H=[T(geo[t]) for t in ('xyz','quat','scale')]+[T(w['rgb']).reshape(-1,3).contiguous()/255.,
       gain[1].view(-1,1).contiguous()]
    x,info=O.incidence(engine,w['K'][i],w['E'][i],504,672,H,1)
    q=dict(ptr=x['ptr'],ids=x['ids'],depth=x['z'],factor=x['g'],view=i,s=1,n=504*672)
    F.mix_mats(w,H,T(geo['reference']),[q])
    return q
def replay(e,q,geo):
    axes=T(geo['axis']);n=q['n']
    x=torch.lerp(axes[:,0].contiguous(),axes[:,1].contiguous(),q['mix']).clamp(0.,.86)
    out=q['ptr'].new_empty(n);dep=x.new_empty(n)
    e('onset',n,q['ptr'],q['ids'],q['factor'],q['depth'],x,out,dep,n)
    return x,out,dep
def verify(dep,stored):
    good=stored.flatten()>.01
    return ((dep>0)==good)&(~good|((dep-1000.*stored.flatten()).abs()<.0002))
def inspect(n,e):
    _,w,h=B.inputs(n);a,u,v=readfield(n);b,f,r=readfield(n,'High')
    assert v['positions']==r['positions'] and v['request']['data']==r['request']['data']
    assert all(np.array_equal(a[k0],b[k0]) for k0 in ['xyz','scale','quat','reference'])
    dst=OUT/f'scan{n}';req=dict(scan=n,code=P,fine=FINE,high=HIGH,front=h)
    if (dst/'verified.json').is_file():R.verify(dst,req);return
    R.put(dst/'request.json',req)
    rows=[];checks=[]
    for i in range(3):
        q=source(w,a,e,i)
        _,j,y=replay(e,q,a);_,l,z=replay(e,q,b)
        aa=verify(y,u[i]);bb=verify(z,f[i])
        shared=(j>=0)&(l>=0)&aa&bb
        idx=torch.sign(l-j);sgn=torch.sign(f[i].flatten()-u[i].flatten()).int()
        err=(z-y).double()
        counts=[]
        for x in (-1,0,1):
            for g in (-1,0,1):
                m=shared&(idx==x)&(sgn==g)
                count=int(m.sum());counts.append(count)
                rows.append(dict(scan=n,view=i,rank=x,depth=g,n=count,n25=int((m&(err.abs()>2.5)).sum()),
                       absolute=float(err[m].abs().sum()),shift=float(err[m].sum())))
        assert sum(counts)==int(shared.sum())
        checks.append(dict(scan=n,view=i,badFine=int((~aa).sum()),badHigh=int((~bb).sum()),joint=int(shared.sum()),events=len(q['ids'])))
        print('ORDER',n,i,checks[-1],counts,flush=True)
        assert (aa&bb).float().mean()>.999
    R.table(dst/'events.csv',rows);R.table(dst/'checks.csv',checks)
    R.seal(dst,req,B.allfiles(dst));R.verify(dst,req)
@torch.no_grad()
def main():
    assert sys.argv[1:]==['audit'] and __debug__
    A.init();k.precise();k.reset39();e=device();allrows=[];checks=[];pins={}
    for n in A.DEV:
        inspect(n,e);p=OUT/f'scan{n}'
        import r52_ms_stats as S
        pins[str(n)]=sha(p/'verified.json');allrows+=S.A.table(p/'events.csv');checks+=S.A.table(p/'checks.csv')
        gc.collect();torch.cuda.empty_cache()
    rows=[]
    for a in (-1,0,1):
        for b in (-1,0,1):
            col=[x for x in allrows if int(x['rank'])==a and int(x['depth'])==b]
            assert len(col)==12
            tot=lambda k0:sum(float(x[k0]) for x in col)
            rows.append(dict(rank=a,depth=b,n=int(tot('n')),n25=int(tot('n25')),mae=tot('absolute')/max(1,tot('n'))))
    dest=OUT/'summary';S.compact(dest/'short','order',list(rows[0]),rows,7)
    S.record(dest,dict(pins=pins,code=P),dict(order=rows,series=allrows,checks=checks))
if __name__=='__main__':main()
