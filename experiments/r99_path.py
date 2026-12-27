"""99A. Stage interventions on sealed shared deformation, not for model selection."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R99A'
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
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R96A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(990000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:63504].sort().values
    save(root/'index.npz',id=k.arr(idx))
    tex=T(w['rgb']).permute(0,3,1,2)/255.
    def source(tag):
        q=load(path/(tag+'.npz'));z,obs,s,y,m=matches(w,trip,T(q['step']))
        assert torch.equal(s,T(q['solver']))
        return z,obs['cycle_valid'],obs['cycle'],s,y,m,list(RF.coeff32(tex,z,1,False)),T(q['hit'])
    f=source('Fine')
    from r53_diffuse import solve
    for tag in ['Joint','Equal','Shifted','Diagonal']:
        t=source(tag);states=[];surfaces=[];data=[f,t];time=A.N.sync()
        for arm in range(32):
            z=data[arm&1][0];valid=data[(arm>>1)&1][1];i=(arm>>2)&1
            def shift(b):
                return data[b][2] if b==(arm&1) else data[b][2]+1000.*(data[b][0]-z)
            inc=torch.where(data[i][1],shift(i),shift(1-i))
            inc=torch.where(valid,inc,0.)
            graph=data[(arm>>3)&1][6];goal=data[(arm>>4)&1]
            step,_=solve(w,dict(z=k.arr(z),delta=k.arr((z-T(w['center']))*1000.)),inc,valid,graph)
            s=z+.001*step
            if arm in (0,31):assert torch.equal(s,goal[3])
            a=measure(w,s,goal[4],goal[5],e)
            rate=0.
            if arm in (0,31):
                rate=float((a!=goal[7]).float().mean());assert rate<.005,rate
            states.append(a.flatten()[idx]);surfaces.append(s.flatten()[idx])
            rows.append(dict(scan=n,arm=arm,tag=tag,repeat=rate,points=int(valid.sum())))
            print('TERM',n,tag,arm,rate,A.N.sync()-time,flush=True)
        save(root/(tag+'.npz'),z=k.arr(torch.stack(states)),solver=k.arr(torch.stack(surfaces)))
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/95duA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+840000000+1250000000+430000000+370000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('99a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
