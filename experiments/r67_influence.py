"""67A. Diagonal and column energy of the inverse of the Fine chart system.
Source-only design diagnostic. Estimate with two independent Rademacher banks.
No clipping in the operator or its verification solves."""
from pathlib import Path
import sys,gc,numpy as np,torch
from experiments import r33_refit as F
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
ROOT=J/'results/R67A'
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
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,origin=670100+n,count=4096)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req);z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    b=load(src/'stereo-U70/measurement.npz')
    old=baseline(n,w,K,im,u,z,b)['Fine']
    m=old['cycle_valid'];op=operators(w,u,m)
    base,r,t=op(old['cycle']*m);fp=J/f'results/R54C/scan{n}';sig=read(fp/'sealed.json',read(fp.parent/'dev-sealed.json',FINE)[str(n)])
    assert torch.equal(z+.001*base.clamp(-12.,12.),T(load(R.match(fp/'Fine-state.npz',sig['tables']['Fine-state.npz']))['z']))
    rand=torch.Generator(device=z.device).manual_seed(670100+n)
    ids=torch.randperm(z.numel(),generator=rand,device=z.device)[:64]
    exact=[];clock=A.N.sync()
    for j in ids.tolist():
        v=torch.zeros_like(z).contiguous();v.view(-1)[j]=1.
        x,r,t=op(v,256)
        a=float(x.flatten()[j]);d=float(x.double().square().sum())
        assert a>0. and d>0.
        exact.append(dict(scan=n,idx=j,measured=int(m.flatten()[j]),diagonal=a,energy=d,risk=d/(1.+a),error=r,steps=t))
    records=[];pack={}
    for half in range(2):
        file=folder/f'bank{half}.npz';log=folder/f'convergence{half}.csv'
        if file.exists() and log.exists():
            info=read(folder/f'partial{half}.json')
            assert sha(file)==info['file'] and sha(log)==info['log'] and info['req']==req
            vals=load(file);pack.update(vals);continue
        rng=torch.Generator(device=z.device).manual_seed(670200+n+half*1000)
        diag=torch.zeros_like(z).double();energy=diag.clone();trace=[]
        for ix in range(2048):
            v=torch.randint(2,z.shape,generator=rng,device=z.device,dtype=torch.int32).float()*2.-1.
            x,r,t=op(v)
            diag+=v.double()*x.double();energy+=x.double().square()
            trace.append(dict(scan=n,bank=half,probe=ix,residual=r,steps=t))
            if (ix+1)%128==0:print('GREEN',n,half,ix+1,A.N.sync()-clock,r,t,flush=True)
        vals={'diag'+str(half):k.arr((diag/2048.).float()),'energy'+str(half):k.arr((energy/2048.).float())}
        save(file,**vals);R.table(log,trace);pack.update(vals)
        R.put(folder/f'partial{half}.json',dict(file=sha(file),log=sha(log),req=req))
    diag=.5*(pack['diag0']+pack['diag1']);energy=.5*(pack['energy0']+pack['energy1'])
    for row in exact:
        j=row['idx'];a=float(diag.flat[j]);d=float(energy.flat[j])
        row.update(approx=a,norm=d,estimate=d/(1.+max(0.,a)))
    a,d=[np.array([r[t] for r in exact]) for t in ('risk','estimate')]
    info=dict(scan=n,corr=float(np.corrcoef(a.argsort().argsort(),d.argsort().argsort())[0,1]),mape=float(np.mean(abs(d/a-1.))),
         negative=int((diag<0).sum()),p95=float(np.percentile(abs(d/a-1.),95)),seconds=A.N.sync()-clock)
    R.table(folder/'exact.csv',exact);R.put(folder/'accuracy.json',info)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(pack));R.verify(folder,req)
    print('VALIDATION',info,flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/67limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+450000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
