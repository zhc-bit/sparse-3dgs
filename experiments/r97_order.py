"""97A. Same K5 exposures in every permutation of the three camera update cycle."""
from unittest.mock import patch
from experiments import r34_risk as W,r33_refit as RF
from r53_build import parent
from pathlib import Path
import sys,gc,torch,numpy as np
from experiments import r39_field as F,r33_order as O
from r53_build import A,B,J,R,k,T,sha,read,load,save
from r58_exchange import FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R97A'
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
TAGS=['Fine','Full']+[k+''.join(map(str,o)) for o in permutations(range(3)) for k in ('C','U')]
import math
F23=H.F23
def train(order,m,ctx,start,end,horizon,tag,offset=None,origin=None):
    state,pars,geo,paint,opt=ctx
    rows=[];trace=[]
    def actual():
        d,c,r=state()
        if offset is not None:d=(d+offset).clamp(*m.bound)
        return d,c,r
    with torch.no_grad():
        d,col,_=actual();rows.extend(m.test(start,tag,d if origin is None else d-origin,col))
    for i in range(start,end):
        j=order[i%3];opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*i/horizon))*.5)
        for p in opt.param_groups:p['lr']=rate
        delta,col,pen=actual();d=delta if origin is None else delta-origin
        out=F23.render(m.camera[j],*m.bundle(d,col,j,False));ok=m.visible[False,j]
        loss=F23.loss_image(out['rgb'],m.rgb[j],ok)
        lost=((m.reference[False,j]-out['alpha']).relu()*ok).sum()/ok.sum()
        total=loss+pen+.05*lost
        total.backward()
        g=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        if i==0:assert float(g)>0
        opt.step()
        if i<start+3 or (i+1)%15==0 or i+1==end:
            trace.append(dict(step=i+1,view=j,lr=rate,photo=float(loss),penalty=float(pen),alpha_loss=float(lost),
                grad=float(g),move=float(delta.abs().mean()),sat=float((geo.detach().tanh().abs()>.98).float().mean())))
        if (i+1)%45==0 or i+1==end:
            with torch.no_grad():
                d,col,_=actual()
                rows.extend(m.test(i+1,tag,d if origin is None else d-origin,col))
    with torch.no_grad():
        d,col,_=actual()
        assert torch.isfinite(col).all() and torch.isfinite(d).all() and float(d.abs().max())<=24.0001
        return d.detach().clone(),rows,trace
def matches(w,trip,d):
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.;z=T(w['center'])+.001*d
    m=k.measure39(0,w,K,im,z)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    obs=extra(G.stack_33(w,small),dict(d=m['cycle'],valid=m['cycle_valid']))
    state=dict(z=k.arr(z),delta=k.arr(d))
    a,y,b,counts=k.refine39(0,w,state,obs,[])
    return a,y,b,int(obs['cycle_valid'].sum())
def motion(n,w,u,c,dest):
    yield 'Fine',T(u['delta'])
    yield 'Full',T(c['delta'])
    for order in permutations(range(3)):
        key=''.join(map(str,order))
        with torch.enable_grad():
            m=H.model(w);ctx=H.controller(m)
            dx,rows,trace=train(order,m,ctx,0,180,180,'C'+key)
        assert len(rows)==30 and len(trace)==15
        R.table(dest/('fit'+key+'.csv'),rows);R.table(dest/('trace'+key+'.csv'),trace)
        print('FIT',n,key,float(dx.abs().mean()),flush=True)
        yield 'C'+key,dx
        yield 'U'+key,.7*dx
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
    refz,refy,refm,median=ref(n,'Fine')
    root=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,arms=TAGS)
    if (root/'verified.json').exists():R.verify(root,req);return
    R.put(root/'request.json',req);rows=[]
    for tag,x in motion(n,w,u,c,root):
        tick=A.N.sync()
        s,y,m,accepted=matches(w,trip,x)
        if tag=='Fine':assert torch.equal(s,refz) and torch.equal(y,refy) and torch.equal(m,refm)
        z=measure(w,s,y,m,e)
        if tag=='Fine':
            bad=((z>0)!=(median>.01))|((z>0)&((z-1000.*median).abs()>.0002))
            assert float(bad.float().mean())<.005
        pack=dict(step=k.arr(x),solver=k.arr(s),hit=k.arr(z))
        save(root/(tag+'.npz'),**pack)
        assert B.sig(pack)==B.sig(load(root/(tag+'.npz')))
        rows.append(dict(scan=n,tag=tag,accepted=accepted,move=float(x.abs().double().mean()),valid=int(m.sum()),seconds=A.N.sync()-tick))
        print('MEASURE',n,tag,accepted,rows[-1]['seconds'],flush=True)
    assert len(rows)==len(TAGS) and sum(p.stat().st_size for p in root.glob('*'))<192000000
    R.table(root/'detail.csv',rows);R.seal(root,req,B.allfiles(root));R.verify(root,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/93duUnique.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+220000000+300000000+430000000+840000000+560000000<=1024000000000
    A.init();k.precise();k.reset39()
    d=J/'cache'/('97a-'+P[:12]+name);d.mkdir(parents=True,exist_ok=True)
    e=k.Device(d,k.PROGRAM_W+KERNEL,('collect','pick','lines','solve','direct34','onset'))
    k.verify34(e)
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,e);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
