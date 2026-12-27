"""75A. Verify propagated first-hit loss under dense quadrature.
No scoring inputs and no optical fitting."""
from pathlib import Path
import sys,gc,numpy as np,torch
from experiments import r33_refit as F
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
ROOT=J/'results/R75A'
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
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,step_mm=.025,band_mm=5.)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req);z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    b=load(src/'stereo-U70/measurement.npz')
    obs=baseline(n,w,K,im,u,z,b)['Fine'];m=obs['cycle_valid'];op=operators(w,u,m);d=obs['cycle']*m
    fp=J/f'results/R54C/scan{n}';sig=read(fp/'sealed.json',read(fp.parent/'dev-sealed.json',FINE)[str(n)])
    state=load(R.match(fp/'Fine-state.npz',sig['tables']['Fine-state.npz']))
    x,r,t=op(d);assert torch.equal(z+.001*x.clamp(-12.,12.),T(state['z']))
    assert float(x.abs().max())<=12.0001
    unknown=~T(state['mask']).bool()
    tic=A.N.sync();p=op(m.float(),256)[0].clamp(0.,1.)
    kernel=lambda t:(1.-t.abs()*.2).clamp_min(0.)
    def evaluate(i):
        return op(m.float()*kernel(i/40.-17.-d),256)
    vals=[evaluate(i)[0].clamp_min(0.).minimum(p) for i in range(0,1361,20)]
    dt=A.N.sync()-tic;gen=torch.Generator(device=x.device).manual_seed(750100+n)
    active=unknown&(p>.01);sel=torch.where(active.flatten())[0]
    sel=sel[torch.randperm(len(sel),device=x.device,generator=gen)[:4096]]
    mean=(x/p.clamp_min(1.e-6)).clamp(-12.,12.)
    rows=[];sample=[];clock=A.N.sync()
    for i in range(1361):
        u0=min(i//20,67);frac=i/20.-u0
        approx=torch.lerp(vals[u0],vals[u0+1],frac)
        if not i%20:out=vals[i//20];err=0.;steps=0
        else:out,err,steps=evaluate(i)
        at=i/40.-17.;a=(approx-out).abs()
        pack=torch.stack([a,(p*kernel(at-mean)-out).abs(),(p*kernel(at-x)-out).abs()])
        avg=(pack.double()*active).sum((1,2,3))/active.sum()
        rows.append(dict(i=i,axis=at,res=err,iterations=steps,linear=float(avg[0]),point=float(avg[1]),prior=float(avg[2]),
            hi=float(a.max()),excess=float((a-.05*p).max()),neg=float(out.min()),over=float((out-p).max())))
        sample.append(out.flatten()[sel])
        if i%100==0:print('KERNEL',n,i,dt,A.N.sync()-clock,flush=True)
    bank=dict(index=sel.cpu().numpy(),x=k.arr(x.flatten()[sel]),p=k.arr(p.flatten()[sel]),loss=k.arr(torch.stack(sample)))
    save(folder/'curve.npz',**bank);R.table(folder/'probe.csv',rows)
    summary=dict(scan=n,active=int(active.sum()),coarse_s=dt,dense_s=A.N.sync()-clock)
    for key in ('linear','point','prior'):summary[key]=sum(row[key] for row in rows)*.025
    for key in ('res','hi','excess','over'):summary[key]=max(row[key] for row in rows)
    summary['neg']=min(row['neg'] for row in rows)
    R.table(folder/'stats.csv',[summary]);R.seal(folder,req,B.allfiles(folder),hashes=B.sig(bank),stats=summary)
    R.verify(folder,req);print('CHECK',summary,flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/75limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+120000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
