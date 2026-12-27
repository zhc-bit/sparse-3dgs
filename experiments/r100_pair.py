"""100A. Separate interrogation and propagation origins in ordered source triplets."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R100A'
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
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1000000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:63504].sort().values
    save(root/'index.npz',id=k.arr(idx))
    z0,o0,_,_,_=matches(w,trip,torch.zeros_like(T(w['center'])))
    for perm in permutations(range(3)):
        key=''.join(map(str,perm));pair=[]
        for letter in 'UC':
            tag=letter+key;q=load(path/(tag+'.npz'));d=T(q['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(q['solver']))
            pair.append((tag,d,z,o,s,T(q['hit'])))
        for it,(tag,d,z,o,s,old) in enumerate(pair):
            state=dict(z=k.arr(z),delta=k.arr(d));b=o['cycle_valid'];base=o['cycle']
            def transfer(u,a):
                r=a['cycle']+1000.*(u-z)
                ok=a['cycle_valid']&(r.abs()<=12.)
                return ok,r
            ok,v=transfer(z0,o0);add=ok&~b
            other,x=transfer(*pair[1-it][2:4])
            swap=v.clone()
            for j in range(3):
                q=v[j][add[j]]
                swap[j][add[j]]=q[torch.randperm(len(q),device='cuda',generator=rng)]
            opts=[('Repeat',b,base),('Paired',b|ok,torch.where(add,v,base)),('First',b|ok,torch.where(ok,v,base)),
                  ('Alone',ok,torch.where(ok,v,0.)),('Position',b|ok,torch.where(add,((s-z)*1000.).clamp(-12.,12.),base)),
                  ('Shuffled',b|ok,torch.where(add,swap,base)),('Partner',b|other,torch.where(other&~b,x,base))]
            hits=[];surfaces=[]
            for label,mask,value in opts:
                obs=dict(cycle_valid=mask,cycle=value)
                a,y,m,_=k.refine39(0,w,state,obs,[])
                result=measure(w,a,y,m,e)
                rate=float((result!=old).float().mean())
                if label=='Repeat':assert torch.equal(s,a) and rate<.005,rate
                hits.append(result.flatten()[idx]);surfaces.append(a.flatten()[idx])
                rows.append(dict(scan=n,tag=tag,label=label,add=int(add.sum()),used=int(mask.sum()),rate=rate))
                print('PAIR',n,tag,label,int(add.sum()),rate,flush=True)
            save(root/(tag+'.npz'),z=k.arr(torch.stack(hits)),solver=k.arr(torch.stack(surfaces)))
    assert len(rows)==84 and sum(p.stat().st_size for p in root.glob('*'))<53000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/99duA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+1880000000+620000000+250000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('100a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
