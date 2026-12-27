"""107A. Test asymmetric reciprocal search only beyond the support of the fine chart."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R107A'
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

from experiments.r34_photo import uvgrid,sample,grid_33,position,cost,choose,gather,transfer
def wide(n,w,K,im,z,i,j,steps,width):
    h,b=z.shape[-2:];uv=uvgrid(h,b)
    A=sample(im[i],(uv@torch.linalg.inv(T(w['K'][i])).T@K[i].T)[...,:2])
    channels=T([.299,.587,.114])
    lum=A@channels;right=im[j]@channels
    fold=((uv[...,0]+uv[...,1]).long()%2).float();fold=torch.stack([fold,1.-fold])
    P=grid_33(w,K,z,i,j);x=torch.linspace(-48,48,steps,device='cuda')
    rows=[];zero=steps//2
    for dt in x.split(6):
        co,t=position(P,z[i]+.001*dt[:,None,None])
        good=(co>=1).all(-1)&(co<T([im.shape[2]-2,im.shape[1]-2])).all(-1)&(t>.15)
        B=sample(right,co)
        rows.append(cost(lum,B,good,fold,width))
    a,b0=torch.cat(rows,dim=1).unbind()
    d0,idx,y0=choose(a,x);d1,jdx,y1=choose(b0,x)
    C=.5*(a+b0);d,k,v=choose(C,x)
    alt=torch.where((x[:,None,None]-x[k]).abs()>=2.,C,3.).amin(0)
    gain=C[zero]-v;cross=(b0[zero]-gather(b0,idx));chk=gather(b0,idx)
    q,t=transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
    visible=(q>=1.).all(-1)&(q<T([b-2,h-2])).all(-1)&(t>.15)
    gap=(t-sample(z[j],q))*1000.
    ok=visible&(v<1.20)
    valid=ok&(abs(d)<47.9)&(v<.32)&(alt-v>.04)&(gap.abs()<15.)
    folded=valid&(abs(d0-d1)<=1.)&(chk<.38)
    return dict(d=d,one=d0,other=d1,score=v,uniqueness=alt-v,gain=gain,held=cross,held_score=chk,
            gap=gap,ok=ok,valid=valid,folded=folded,q=q,t=t)

NAMES=['Fine','Bridge','Wide','One','Direct','Clip','OnlyS','OnlyT','Shuffle']
def far(trip,w,z,m):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    h={};bridge={}
    for i,j in permutations(range(3),2):
        h[i,j]=wide(0,w,K,im,z,i,j,193,7)
        short=G.sweep(0,w,K,im,z,j,i,49,7)
        bridge[i,j]=dict(h[i,j])
        G.cycle(z,{(i,j):bridge[i,j],(j,i):short},i,j)
    for i,j in h:G.cycle(z,h,i,j)
    def pick(t,f):
        ok=t[f+'_valid']&~m&(t[f].abs()>12.)
        return ok,torch.where(ok,t[f],0.)
    u,v=G.stack_33(w,bridge),G.stack_33(w,h)
    return [pick(u,'cycle'),pick(v,'cycle'),pick(v,'split')]
def positions(w,z,s,y,m,a,d):
    assert not (m&a).any()
    solve=operators(w,dict(z=k.arr(s)),m|a)
    inc=torch.where(a,(z-s)*1000.+d,0.)
    move,err,it=solve(inc)
    new=torch.where(m,s,s+.001*move.clamp(-60.,60.))
    goal=torch.where(a,1000.*z+d,y)
    assert torch.equal(s[m],new[m]) and torch.equal(y[m],goal[m]) and torch.isfinite(new).all() and new.min()>.01
    return (new,goal,m|a),err,it
def fields(trip,w,z,s,y,m,rng):
    (a,d),(b,g),(c,h)=far(trip,w,z,m)
    swap=d.clone()
    for i in range(3):
        t=d[i][a[i]]
        swap[i][a[i]]=t[torch.randperm(len(t),device='cuda',generator=rng)]
    same=(s,y,m);items=[same];audit={}
    def case(name,ok,x):
        out,err,it=positions(w,z,s,y,m,ok,x)
        audit.update({name:int(ok.sum()),name+'_err':float(err),name+'_it':int(it)})
        return out
    base=case('Bridge',a,d);items.append(base)
    items.append(case('Wide',b,g));items.append(case('One',c,h))
    items.append((torch.where(a,base[1]*.001,s),base[1],base[2]))
    items.append(case('Clip',a,d.clamp(-12.,12.)))
    items.append((base[0],y,m));items.append((s,base[1],base[2]))
    items.append(case('Shuffle',a,swap))
    assert len(items)==len(NAMES)
    return items,a,audit
def one(n,e):
    trip,w,h=B.inputs(n)
    root=ROOT/f'scan{n}';path=J/f'results/R97A/scan{n}'
    pin=read(path.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',pin);R.verify(path)
    req=dict(program=P,n=n,front=h,source=pin)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    rng=torch.Generator(device='cuda').manual_seed(1070000+n)
    idx=torch.randperm(1016064,device='cuda',generator=rng)[:31752].sort().values
    save(root/'index.npz',id=k.arr(idx))
    for perm in permutations(range(3)):
        for letter in 'UC':
            tag=letter+''.join(map(str,perm));src=load(path/(tag+'.npz'));d=T(src['step'])
            z,o,s,y,m=matches(w,trip,d);assert torch.equal(s,T(src['solver']))
            items,selected,audit=fields(trip,w,z,s,y,m,rng)
            pts=selected.flatten().nonzero().flatten()
            local=lambda q:q.flatten()[pts]
            vals=[local(z)*1000.,local(s)*1000.,local(items[1][1]),local(items[1][0])*1000.]
            hits=[]
            for name,(p,t,v) in zip(NAMES,items):
                hit=measure(w,p,t,v,e)
                if name=='Fine':assert float((hit!=T(src['hit'])).float().mean())<.005
                hits.append(hit.flatten()[idx])
                if name in ('Fine','Bridge','Direct'):vals.append(local(hit))
                print('BRIDGE107',n,tag,name,len(pts),int(v.sum()),flush=True)
            result=k.arr(torch.stack(hits))
            assert result.shape==(9,31752) and np.isfinite(result).all()
            save(root/(tag+'.npz'),hit=result,pts=k.arr(pts.int()),near=k.arr(torch.stack(vals)))
            rows.append(dict(scan=n,tag=tag,hash=k.rawsha(result),**audit))
    assert len(rows)==12 and sum(p.stat().st_size for p in root.glob('*'))<51000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/102duCache.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+180000000+120000000+130000000+175000000+220000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('107a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
