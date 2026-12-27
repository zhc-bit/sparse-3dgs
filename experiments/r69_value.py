"""69A. Predict whether new real measurements improve original held-out K5 constraints.
Predictors only. Oracle depths and evaluation are strictly external."""
from pathlib import Path
import torch,numpy as np,gc,sys
from scipy.ndimage import distance_transform_edt
from torch.nn.functional import avg_pool2d
from r53_build import A,B,J,k,T,sha,read,load,save,R,parent,PIN
from r53_diffuse import solve
from r58_exchange import baseline,FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R69A'
LOCK=['c57a0c98aa07b193a001b01fd34379dcc0c668d0c8186c4208dc2d123f6c4d86','980ac4e067681a8e5d5fd8d74d8c932ffd9f0532e771de9def0c69fc4445d57b']
def source(n):
    group=int(list(A.DEV).index(n)%2);path=J/'results/R66A';folder=path/f'scan{n}'
    seal=read(path/(['even.json','odd.json'][group]),LOCK[group])[str(n)]
    R.match(folder/'verified.json',seal);sig=R.verify(folder);a=load(folder/'readout.npz')
    assert B.sig(a)==sig['hashes']
    return {t:T(x) for t,x in a.items()},seal
def cell_ids(z):
    cams,h,b=z.shape
    ids=torch.arange(z.numel(),device=z.device).reshape(z.shape)
    return (ids//(h*b))*336+((ids//b)%h)*16//h*21+(ids%b)*21//b
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h);a,pin=source(n)
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,origin=pin,folds=4)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    old=baseline(n,w,K,im,u,z,b)['Fine'];m=old['cycle_valid'];obs=old['cycle']
    pool=(a['singles']>0)&~m;step=torch.where(pool,a['Singles'],obs)
    cells=cell_ids(z);ids=torch.arange(z.numel(),device=z.device).reshape(z.shape)
    fold=(ids%z.shape[-1])%2+2*((ids//z.shape[-1])%2)
    full=solve(w,u,obs,m)[0];local=full.clone();wide=solve(w,u,step,m|pool)[0];rest=wide.clone()
    before=torch.zeros_like(full);after=torch.zeros_like(full)
    clock=A.N.sync();num=0;history=[]
    for ix in range(1008):
        own=cells==ix;add=pool&own;readings=m&own
        if add.any():
            proposal=solve(w,u,step,m|add)[0];num+=1
            local[own]=proposal[own];rest[own]=solve(w,u,step,m|(pool&~own))[0][own]
            for f in range(4):
                out=readings&(fold==f)
                if not out.any():continue
                ref=solve(w,u,obs,m&~out)[0]
                test=solve(w,u,step,(m&~out)|add)[0]
                before[out]=(ref-obs)[out].abs().clamp_max(20.)
                after[out]=(test-obs)[out].abs().clamp_max(20.)
            cv=float((before[readings]-after[readings]).mean()) if readings.any() else 0.
            history.append(dict(cell=ix,old=int(readings.sum()),new=int(add.sum()),cv=cv,
                 gap=float((full-step)[add].abs().mean()),change=float((full-proposal)[own].abs().mean())))
        if ix%40==0:print('CV',n,ix,num,A.N.sync()-clock,flush=True)
    bank=dict(full=k.arr(full),local=k.arr(local),wide=k.arr(wide),rest=k.arr(rest),before=k.arr(before),after=k.arr(after),
              old=m.cpu().numpy(),new=pool.cpu().numpy())
    save(folder/'probes.npz',**bank);R.table(folder/'cells.csv',history)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(bank),seconds=A.N.sync()-clock,active=num);R.verify(folder,req)
    print('DONE',n,num,flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/69limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+300000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
