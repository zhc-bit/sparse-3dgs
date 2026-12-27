"""98A. Reconcile raw photometric increments in the position system only."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R98A'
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
def operators(w,u,mask):
    z=T(u['z']);tex=T(w['rgb']).permute(0,3,1,2)/255.
    graph=[(a,q) for a,q,_ in RF.coeff32(tex,z,1,False)]
    data=torch.full((3,*z.shape),.09,dtype=z.dtype,device=z.device);data[0]=.004+mask.float()
    args=(data,graph,1.5,False,2.5)
    diag=RF.diag33(*args)
    def op(b,steps=128):
        rhs=torch.zeros_like(data);rhs[0]=b
        t=[];x,r=RF.pcg(rhs,diag,lambda q:RF.system(q,*args),steps,t)
        assert r<.004 and torch.isfinite(x).all()
        return x[0],r,t[-1][0]
    return op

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
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    refz,y,m,median=ref(n,'Fine')
    root=ROOT/f'scan{n}';path=J/f'results/R95A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,fine=FINE,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    delta=T(load(path/'baseline.npz')['shift']);free=~m
    g=J/f'results/R65A/scan{n}';a=load(g/'block.npz');assert B.sig(a)==R.verify(g)['hashes']
    valid=T(a['valid']).bool();p=operators(w,u,valid)(valid.float(),256)[0].clamp(0.,1.)
    weight=p*free;op=operators(w,u,valid.float()+weight)
    z0=measure(w,refz,y,m,e);save(root/'baseline.npz',z=k.arr(z0),free=k.arr(free))
    assert not (valid&free).any()
    for draw in range(25):
        payload={}
        if draw==0:
            arms=[('Graph',delta),('Direct',delta),('Repeat',0.*delta),('Reverse',-delta)]
        else:
            gen=torch.Generator(device='cuda').manual_seed(980000+n*100+draw)
            sh=delta.clone()
            for i in range(3):
                block=delta[i][free[i]]
                sh[i][free[i]]=block[torch.randperm(len(block),device='cuda',generator=gen)]
            arms=[('Perm',sh),('PermDirect',sh)]
        for tag,b in arms:
            step=weight*b
            if 'Direct' not in tag and tag!='Repeat':step=op(step)[0]
            s=refz+.001*step
            result=measure(w,s,y,m,e)
            if draw==0:save(root/(tag+'.npz'),z=k.arr(s))
            idx=(result!=z0).flatten().nonzero().flatten()
            payload[tag+'Id']=np.diff(idx.int().cpu().numpy(),prepend=np.int32(0))
            payload[tag+'Val']=k.arr(result.flatten()[idx])
            rows.append(dict(scan=n,tag=tag,draw=draw,num=len(idx),hash=k.rawsha(k.arr(result)),step=float(step.abs().double().mean())))
            print('RISK',n,draw,tag,len(idx),flush=True)
        np.savez_compressed(root/f'grid{draw}.npz',**payload)
        assert sum(p.stat().st_size for p in root.glob('*'))<300000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/93duUnique.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    import json
    journal=J/'reports/cold-stopped95.jsonl'
    prior=sum(json.loads(r)['saving'] for r in journal.read_text().splitlines()[:90])
    assert prior>=2200000000
    assert int(path.read_text().split()[0])-2200000000+220000000+300000000+430000000+840000000+1250000000+560000000+110000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('98a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
