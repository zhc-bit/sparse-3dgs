"""65A. Block-deletion estimates of how far a real constraint changes S.
No evaluation input. Preserve original PCG including its finite stopping error."""
from pathlib import Path
import torch,numpy as np,sys,gc
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r53_diffuse import solve
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
ROOT=J/'results/R65A'
LOCK=['fcf9dd3fb6ef1bbfc27632c9d95b7192b643cd9610943efe8ec77dbc1d7816de','ce49f35dbf3e16b8503017e68a4ea68dc6e45adca6a51e2533b3b24297d96c62']
def cell_ids(z):
    cams,h,b=z.shape
    ids=torch.arange(z.numel(),device=z.device).reshape(z.shape)
    return (ids//(h*b))*336+((ids//b)%h)*16//h*21+(ids%b)*21//b
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    path=J/'results/R64A';pin=read(path/(name+'.json'),LOCK[int(name=='odd')])[str(n)]
    f=path/f'scan{n}';R.match(f/'verified.json',pin);mom=load(f/'moments.npz')
    assert B.sig(mom)==R.verify(f)['hashes']
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,origin=pin)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    old=baseline(n,w,K,im,u,z,b)['Fine']
    m=old['cycle_valid'];obs=old['cycle'];p=T(mom['count'])/729.
    full,tr=solve(w,u,obs,m);fp=J/f'results/R54C/scan{n}';s=read(fp/'sealed.json',read(fp.parent/'dev-sealed.json',FINE)[str(n)])
    assert torch.equal(z+.001*full,T(load(R.match(fp/'Fine-state.npz',s['tables']['Fine-state.npz']))['z']))
    cells=cell_ids(z);assert int(cells.min())==0 and int(cells.max())==1007
    ids=cells//336;written=torch.zeros_like(m);pred=full.clone();cross=0.
    summary=[];clock=A.N.sync()
    for ix in range(1008):
        camera=ix//336;inside=cells==ix;own=inside&m;rest=inside&~m;num=int(own.sum())
        if num:counter,history=solve(w,u,obs,m&~inside)
        else:counter=full;history=tr
        assert not (written&inside).any();written|=inside
        pred[inside]=counter[inside]
        change=(counter-full).double().abs()
        total=lambda region:float(torch.where(region,change,0.).sum())
        measured=total(own);absent=total(rest)
        outside=total(~inside&(ids==camera));other=total(ids!=camera)
        off=float(torch.where(ids!=camera,change,0.).max());cross=max(cross,off)
        assert abs(measured+absent+outside+other-float(change.sum()))<1.e-6
        summary.append(dict(n=n,cell=ix,camera=camera,size=int(inside.sum()),read=num,support=float(p[own].mean()) if num else None,
            discrepancy=float((counter-obs).abs()[own].mean()) if num else None,measured=measured,absent=absent,
            outside=outside,other=other,max_other=off,steps=history[-1]['iteration'],residual=history[-1]['residual']))
        if ix%48==0:print('DELETE_BLOCK',n,ix,A.N.sync()-clock,cross,flush=True)
    assert written.all() and sum(a['read'] for a in summary)==int(m.sum())
    bank=dict(counter=k.arr(pred),nominal=k.arr(full),obs=k.arr(obs),valid=m.cpu().numpy())
    save(folder/'block.npz',**bank);R.table(folder/'cells.csv',summary)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(bank),seconds=A.N.sync()-clock,other=cross,
           active=sum(int(a['read']>0) for a in summary));R.verify(folder,req)
    print('DONE',n,cross,flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/65limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+250000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
