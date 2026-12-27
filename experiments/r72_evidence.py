"""72A. Graph-propagated real displacement probability mass and its
two-moment certificate, in K5 physical mm. No scoring inputs."""
from pathlib import Path
import sys,gc,numpy as np,torch
from experiments import r33_refit as F
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
ROOT=J/'results/R72A'
def operators(w,u,mask):
    z=T(u['z']);tex=T(w['rgb']).permute(0,3,1,2)/255.
    graph=[(a,q) for a,q,_ in F.coeff32(tex,z,1,False)]
    data=torch.full((3,*z.shape),.09,dtype=z.dtype,device=z.device);data[0]=.004+mask.float()
    args=(data,graph,1.5,False,2.5)
    diag=F.diag33(*args)
    def op(b,steps=128):
        rhs=torch.zeros_like(data);rhs[0]=b
        t=[];x,r=F.pcg(rhs,diag,lambda q:F.system(q,*args),steps,t)
        assert r<.004 and torch.isfinite(x).all()
        return x[0],r,t[-1][0]
    return op
def one(n):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,step_mm=.01,band_mm=2.5)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req);z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    b=load(src/'stereo-U70/measurement.npz')
    obs=baseline(n,w,K,im,u,z,b)['Fine'];m=obs['cycle_valid'];op=operators(w,u,m);d=obs['cycle']*m
    fp=J/f'results/R54C/scan{n}';sig=read(fp/'sealed.json',read(fp.parent/'dev-sealed.json',FINE)[str(n)])
    state=load(R.match(fp/'Fine-state.npz',sig['tables']['Fine-state.npz']))
    x,r,t=op(d);assert torch.equal(z+.001*x.clamp(-12.,12.),T(state['z']))
    assert float(x.abs().max())<=12.0001
    unknown=~T(state['mask']).bool()
    tic=A.N.sync();p,r1,_=op(m.float(),256);v,r2,_=op(d.square(),256);speed=A.N.sync()-tic
    prior,r3,_=op(torch.full_like(d,.004),256)
    var=v-2.*x.square()+p*x.square()
    lower=(p-var.clamp_min(0.)/6.25).clamp(0.,1.)
    ids=torch.floor((d.double()+12.)*100.).long().clamp(0,2399)
    support=torch.unique(ids[m]).tolist();total=torch.zeros_like(x,dtype=torch.float64)
    lo=total.clone();hi=total.clone();rows=[];clock=A.N.sync()
    print('PROB',n,len(support),speed,float((p+prior-1.).abs().max()),float(var.min()),flush=True)
    for k0,i in enumerate(support):
        active=(ids==i)&m;weight,err,steps=op(active.float(),256)
        low=i*.01-12.;mid=low+.005
        assert float(d[active].min())>=low-.00001 and float(d[active].max())<=low+.01001
        delta=(x.double()-mid).abs()
        total+=weight;lo+=torch.where(delta<=2.4949999,weight,0.);hi+=torch.where(delta<=2.5050001,weight,0.)
        rows.append(dict(bin=i,n=int(active.sum()),res=err,steps=steps,neg=float(weight.min())))
        if k0%96==0:print('CDF',n,k0,len(support),A.N.sync()-clock,flush=True)
    table=dict(x=x,p=p,v=v,lower=lower,lo=lo.float(),hi=hi.float(),unknown=unknown)
    bank={t:b.cpu().numpy() for t,b in table.items()};save(folder/'weight.npz',**bank)
    R.table(folder/'steps.csv',rows)
    stats=dict(scan=n,k=len(support),s=speed,ref_s=A.N.sync()-clock,mass=float(abs(total-p).max()),
           residual=max(r1,r2,r3,r),total=float(abs(p+prior-1.).max()),negative=min(row['neg'] for row in rows),
           n=int(unknown.sum()),viol=float((lower-hi).max()),var_min=float(var.min()),
           viol1=int((lower-hi>.001).sum()),prior=float(p[unknown].mean()),bound=float(lower[unknown].mean()),
           strict=float(lo[unknown].mean()),broad=float(hi[unknown].mean()),selected=int(((lower>.5)&unknown).sum()),
           certain=int(((lo>.5)&unknown).sum()),uncertain=int(((hi>.5)&(lo<=.5)&unknown).sum()))
    R.table(folder/'stats.csv',[stats]);R.seal(folder,req,B.allfiles(folder),hashes=B.sig(bank),stats=stats)
    R.verify(folder,req);print('PROOF',stats,flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/72limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+250000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
