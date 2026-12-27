"""119A. Factorial attribution by source view, sampling lattice and query for frozen R115 endpoints."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R119A'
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
    u,v,g,_=k.refine39(0,w,state,m,[])
    return [(u,v,g),(a,y,b)]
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
    def evaluate(pos):
        g=F.build(w,pos);base=F.reference_cam(w,g)
        bank=F.collect34w(e,0,w,g,y,m);F.mix_mats(w,g,base,bank)
        x0=torch.stack([g[0].new_full((len(g[0]),),p) for p in (.24,.86)])
        from experiments import r33_adapt as AF
        kk=T(trip[0]);k0=T(w['K'])
        ratio=((kk[:,0,0]*kk[:,1,1])/(k0[:,0,0]*k0[:,1,1])).sqrt()
        r2=(base.reshape(3,-1)*ratio[:,None]).flatten()
        for q in bank:
            q['mixes']=[q['mix'],AF.blend(q['cam'],g[0],r2)]
            if q['s']==1:
                assert q['mixes'][0].chunk(3)[q['view']].min()>.999
                assert q['mixes'][1].chunk(3)[q['view']].max()<.5
                assert torch.equal(q['goal'],ori[q['view']].flatten())
        def fit(model,level):
            v=x0.clone()
            if level is not None:v.fill_(level)
            for q in bank:
                a,b=q['mixes']
                if q['s']==1:
                    q['mix']=torch.cat([(b if model & (1 if j==q['view'] else 2) else a).chunk(3)[j] for j in range(3)])
                else:q['mix']=b if model&4 else a
            tr=[];axes,stats=F.fit_w(0,e,bank,v,'Risk4',tr)
            print('ORIGIN119',n,tag,key,model,level,stats['chosen_op'],flush=True)
            return axes
        def fire(axes,model):
            images=[]
            for q in bank:
                if q['s']!=1:continue
                assert q['view']==len(images)
                x=torch.lerp(axes[0],axes[1],q['mixes'][model]).clamp(0.,.86)
                z=x.new_empty(q['n']);ids=q['ptr'].new_empty(q['n'])
                e('onset',q['n'],q['ptr'],q['ids'],q['factor'],q['depth'],x,ids,z,q['n'])
                images.append(z.view(504,672))
            return torch.stack(images)
        readings=[]
        for model in range(8):
            axes=fit(model,None)
            for readout in (0,1):
                z=fire(axes,readout)
                if key=='Fine' and model==0 and readout==0:assert float((z!=T(src['hit'])).float().mean())<.005
                readings.append(z.flatten()[idx])
        return torch.stack(readings)
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            pairs=matches(w,trip,d);assert torch.equal(pairs[1][0],T(src['solver']))
            out=[]
            for key,(s,y,m) in zip(['Base','Fine'],pairs):
                ori=torch.where(m,y,0.);out.append(evaluate(s))
            result=torch.cat(out,dim=0)
            assert result.shape==(32,31752)
            save(root/(tag+'.npz'),hit=k.arr(result))
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(k.arr(result))))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<54000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/116duCold.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+210000000+120000000+560000000+175000000+235000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('119a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
