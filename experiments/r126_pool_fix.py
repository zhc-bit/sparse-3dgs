"""126A. Pool ray transmittance budgets over the true image support of each Gaussian."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R126A1'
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
KERNEL+=r"""
extern "C" __global__ void pool126(const int *ptr,const int *ids,const float *g,float *row,float *sum,float *cnt,
 float *home,float *local,int n,int view) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float l=.24f,h=.86f;
 for(int k=0;k<18;k++){
    float a=(l+h)*.5f,tr=1.f;
    for(int j=ptr[i];j<ptr[i+1];j++)tr*=1.f-a*g[j];
    if(tr>.14f)l=a;else h=a;
 }
 float u=fminf(1.f,fmaxf(0.f,(.86f-.5f*(l+h))/.62f));row[i+n*view]=u;
 for(int j=ptr[i];j<ptr[i+1];j++){
    int id=ids[j];float w=g[j]*g[j];atomicAdd(sum+id,u*w);atomicAdd(cnt+id,w);
    if(id/n==view){atomicAdd(home+id,u*w);atomicAdd(local+id,w);}
 }
}
"""
NAMES=['Fine','Pool','Flat','Permute','Home','UniformLow','Pile']
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1100000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:31752].sort().values
    save(root/'index.npz',id=k.arr(idx))

    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            valid=o['cycle_valid'];assert valid.dtype==torch.bool
            g=F.build(w,s);base=F.reference_cam(w,g)
            bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
            row=base.new_zeros(base.shape);sums,cnt,home,hcnt=[torch.zeros_like(row) for _ in range(4)]
            for q in bank:
                if q['s']!=1:continue
                e('pool126',q['n'],q['ptr'],q['ids'],q['factor'],row,sums,cnt,home,hcnt,q['n'],q['view'])
            def resolve(a,b):return torch.where(b>0,a/b.clamp_min(1.e-12),row).clamp(0.,1.).reshape(3,-1)
            p=resolve(sums,cnt);depth=resolve(home,hcnt);tail=row.reshape_as(p)
            assert torch.isfinite(p).all() and (cnt+.001>=hcnt).all()
            mu=p.double().mean(-1,keepdim=True)
            shuffled=torch.stack([q[torch.randperm(len(q),device=q.device,generator=rng)] for q in p])
            flat=mu.float().expand_as(p)
            for c in [flat,shuffled]:
                assert float((c.double().mean(-1,keepdim=True)-mu).abs().max())<1.e-6
            x0=torch.stack([g[0].new_full((len(g[0]),),v) for v in (.24,.86)])
            from experiments import r33_adapt as AF
            readings=[]
            for key,prob in zip(NAMES,[torch.zeros_like(p),p,flat,shuffled,depth,torch.ones_like(p),tail]):
                t=1.-prob;reference=base*(1.125/(.125+t.flatten())).sqrt()
                for q in bank:
                    i=q['view']
                    q['mix']=AF.blend(q['cam'],g[0],reference)
                    target=t[i] if q['s']==1 else (1. if q['s']==3 else 0.)
                    assert (q['mix'].chunk(3)[i]-target).abs().max()<.0001
                tr=[];axes,st=F.fit_w(0,e,bank,x0,'Risk4',tr)
                images=[]
                for q in bank:
                    if q['s']!=1:continue
                    assert q['view']==len(images)
                    x=torch.lerp(axes[0],axes[1],q['mix']).clamp(0.,.86)
                    h0=x.new_empty(q['n']);ids=q['ptr'].new_empty(q['n'])
                    e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,ids,h0,q['n'])
                    images.append(h0.view(504,672))
                hit=torch.stack(images)
                if key=='Fine':assert float((hit!=T(src['hit'])).float().mean())<.005
                readings.append(hit.flatten()[idx])
                print('SOLVE126',n,tag,key,float(t.mean()),st['chosen_op'],flush=True)
            result=k.arr(torch.stack(readings));assert result.shape==(7,31752)
            save(root/(tag+'.npz'),hit=result)
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(result),measured=int(valid.sum()),reach=float(p.mean()),depth=float(depth.mean()),tail=float(tail.mean())))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<12400000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['all']
    path=J/'logs/124limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+2480000000+85000000+560000000+95000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('126a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset','pool126'))
    k.verify34(e)
    ns=list(A.DEV)
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
