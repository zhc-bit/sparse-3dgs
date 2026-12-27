"""67B. Measure actual gain of half-budget support placement against 1024
equal-sized random draws per scan. All selectors sealed before score access."""
from pathlib import Path
import torch,numpy as np,gc,sys
from scipy.ndimage import distance_transform_edt
from torch.nn.functional import avg_pool2d
from r53_build import A,B,J,k,T,sha,read,load,save,R,parent,PIN
from r53_diffuse import solve
from r58_exchange import baseline,FINE
P=sha(Path(__file__).resolve());ROOT=J/'results/R67B'
LOCK=['c57a0c98aa07b193a001b01fd34379dcc0c668d0c8186c4208dc2d123f6c4d86','980ac4e067681a8e5d5fd8d74d8c932ffd9f0532e771de9def0c69fc4445d57b']
def source(n):
    group=int(list(A.DEV).index(n)%2);path=J/'results/R66A';folder=path/f'scan{n}'
    seal=read(path/(['even.json','odd.json'][group]),LOCK[group])[str(n)]
    R.match(folder/'verified.json',seal);sig=R.verify(folder);a=load(folder/'readout.npz')
    assert B.sig(a)==sig['hashes']
    return {t:T(x) for t,x in a.items()},seal
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h);a,pin=source(n)
    d=ROOT/f'scan{n}';g=J/f'results/R67A/scan{n}';proof=read(g.parent/(name+'.json'))[str(n)]
    R.match(g/'verified.json',proof);q=R.verify(g);banks={}
    for k0 in range(2):banks.update(load(g/f'bank{k0}.npz'))
    assert q['hashes']==B.sig(banks)
    req=dict(code=P,n=n,pin=pin,graph=proof,origin=FINE,front=h)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    old=baseline(n,w,K,im,u,z,b)['Fine'];m=old['cycle_valid'];obs=old['cycle']
    diag=(T(banks['diag0'])+T(banks['diag1']))*.5
    energy=(T(banks['energy0'])+T(banks['energy1']))*.5
    trace=energy/(1.+diag.clamp_min(0.))
    dist=T(np.stack([distance_transform_edt(~s) for s in m.cpu().numpy()]))
    dens=avg_pool2d(m.float()[:,None],7,1,3,count_include_pad=False)[:,0]
    pool=(a['singles']>0)&~m;step=torch.where(pool,a['Singles'],obs)
    assert torch.equal(step[m],obs[m])
    controls=dict(Green=trace,Distance=dist,Sparse=-dens,Count=a['singles'],Reverse=-trace)
    idx=[];keep={t:torch.zeros_like(m).contiguous() for t in controls}
    rng=torch.Generator(device=z.device).manual_seed(670400+n)
    for i in range(3):
        pos=torch.where(pool[i].flatten())[0];idx.append(pos)
        perm=pos[torch.randperm(len(pos),generator=rng,device=z.device)]
        for t,x in controls.items():
            ranked=perm[torch.argsort(x[i].flatten()[perm],descending=True,stable=True)]
            keep[t][i].view(-1)[ranked[:len(pos)//2]]=True
    for t,o in keep.items():
        assert torch.equal(o.sum((1,2)),pool.sum((1,2))//2) and not (o&~pool).any()
    keep.update(Fine=torch.zeros_like(m),Wide=pool)
    select=d/'assigned.npz'
    if not select.exists():save(select,**{t:x.cpu().numpy() for t,x in keep.items()})
    assert all(torch.equal(o,T(load(select)[t]).bool()) for t,o in keep.items())
    R.put(d/'design.json',dict(req=req,file=sha(select),generator=670300+n,draws=1024,measurements=k.rawsha(k.arr(step))))
    from r49_direct import profiles
    y,_,_,checks=profiles(n,w);y=T(y,torch.float64)
    p=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    regions=dict(all=y>0,reliable=T(p['reliable']).bool(),weak=T(p['weak']).bool(),absent=~m,eligible=pool)
    regions={t:o&(y>0) for t,o in regions.items()}
    pos0,hist=solve(w,u,obs,m);ref=(1000.*(z+.001*pos0).double()-y).abs()
    def score(t,extra,seed):
        raw,tr=solve(w,u,step,m|extra)
        er=(1000.*(z+.001*raw).double()-y).abs()
        res=dict(scan=n,tag=t,draw=seed,added=int(extra.sum()),mass=float(torch.where(extra,trace,0.).sum()),
                 residual=tr[-1]['residual'],steps=tr[-1]['iteration'])
        select=er<=1.;before=ref<=1.
        inc=ref.clamp_max(20.)-er.clamp_max(20.)
        for tag,ok in regions.items():
            avg=lambda x:float(torch.where(ok,x,0.).double().sum()/ok.sum())
            res[tag]=avg(inc);res[tag+'1']=100.*avg(select.double()-before.double())
        res['impact']=float((raw-pos0).double().abs().mean())
        return res
    rows=[];clock=A.N.sync()
    for t,x in keep.items():
        row=score(t,x,-1);rows.append(row);print('SELECT',n,t,row['all'],row['reliable'],row['weak'],row['impact'],flush=True)
    gen=torch.Generator(device=z.device).manual_seed(670300+n)
    for it in range(1024):
        extra=torch.zeros_like(m).contiguous()
        for i,pos in enumerate(idx):
            ix=torch.randperm(len(pos),device=z.device,generator=gen)[:len(pos)//2]
            extra[i].view(-1)[pos[ix]]=True
        row=score('Random',extra,it);rows.append(row)
        if (it+1)%64==0:print('DRAW',n,it+1,A.N.sync()-clock,row['all'],flush=True)
    R.put(d/'references.json',checks);R.table(d/'draws.csv',rows)
    R.seal(d,req,B.allfiles(d),seconds=A.N.sync()-clock,assignment=sha(select))
    R.verify(d,req);print('COMPLETE',n,len(rows),flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/67limitB.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+450000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
