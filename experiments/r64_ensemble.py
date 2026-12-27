"""64B. Mean of the actual K5 PCG solutions and additive variance components.
Propagate all 729 joint states. Independent support intervention; no labels.
"""
from pathlib import Path
import torch,numpy as np,sys,gc
from itertools import product,combinations
import r64_moments as H
from r64_moments import A,B,J,R,k,T,sha,read,parent,load,save,PIN,stereo,baseline
from r53_diffuse import solve
from r58_exchange import FINE
P=sha(Path(__file__).resolve())
ROOT=J/'results/R64B'
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    folder=ROOT/f'scan{n}';parentdir=H.ROOT/f'scan{n}'
    origin=read(H.ROOT/(name+'.json'))[str(n)];R.match(parentdir/'verified.json',origin)
    mom=load(parentdir/'moments.npz');assert B.sig(mom)==R.verify(parentdir)['hashes']
    req=dict(program=P,n=n,source=h,moments=origin,code=H.P)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    base=stereo(w,K,im,z,b);old=baseline(n,w,K,im,u,z,b)['Fine']
    g={};clock=A.N.sync()
    for i,j in combinations(range(3),2):g.update(H.evaluate(w,K,im,z,i,j,base))
    ref=old['cycle_valid'];count=torch.zeros_like(z);sumd=count.double()
    records=[];stats={}
    for t in ['All','Nominal']:
        stats[t]=(torch.zeros((3,9,*z.shape),device=z.device,dtype=torch.float64),torch.zeros_like(z).double())
    for ix,idx in enumerate(product(range(9),repeat=3)):
        ds=[];ms=[]
        for i in range(3):
            l,r=[[x[idx[i],idx[j]] for x in g[i,j]] for j in range(3) if i!=j]
            d0,m0=H.combine(l[:2],r[:2]);d1,m1=H.combine(l[2:],r[2:])
            ds.append(torch.where(m0,d0,d1));ms.append(m0|m1)
        d=torch.stack(ds);m=torch.stack(ms);count+=m.float();sumd+=d.double()
        if ix==0:assert torch.equal(d,old['cycle']) and torch.equal(m,ref)
        for tag,mask in [('All',m),('Nominal',m&ref)]:
            inc,tr=solve(w,u,d,mask)
            if ix==0:
                path=J/f'results/R54C/scan{n}';s=read(path/'sealed.json',read(path.parent/'dev-sealed.json',FINE)[str(n)])
                assert torch.equal(z+.001*inc,T(load(R.match(path/'Fine-state.npz',s['tables']['Fine-state.npz']))['z']))
                origin_inc=inc
            change=inc.double()-origin_inc.double();by,sq=stats[tag]
            for i in range(3):by[i,idx[i]]+=change
            sq+=change.square()
            records.append(dict(scan=n,tag=tag,state=ix,a=idx[0],b=idx[1],c=idx[2],count=int(mask.sum()),
                  mae=float(change.abs().mean()),rms=float(change.square().mean().sqrt()),residual=tr[-1]['residual'],steps=tr[-1]['iteration']))
        if ix%27==0:print('PROPAGATE',n,ix,A.N.sync()-clock,records[-1],flush=True)
    assert torch.equal(count,T(mom['count']))
    assert torch.allclose((sumd/count.clamp_min(1)).float(),T(mom['mean']),atol=1.e-6,rtol=0.)
    vals={};quality={}
    for t,(by,sq) in stats.items():
        means=by/81.;mean=means[0].mean(0)
        total=(sq/729.-mean.square()).clamp_min(0.)
        first=(means-mean).square().mean(1)
        remainder=total-first.sum(0)
        assert float(remainder.min())> -1.e-8
        same=torch.stack([first[i,i] for i in range(3)]);other=first.sum(0)-same
        for key,a in zip(['move','var','same','other','interaction'],[mean,total,same,other,remainder.clamp_min(0.)]):
            vals[t+key]=k.arr(a.float())
        quality[t]=dict(variance=float(total.mean()),interaction=float(remainder.mean()),own=float(same.mean()),others=float(other.mean()))
    save(folder/'estimates.npz',**vals);R.table(folder/'solutions.csv',records)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(vals),quality=quality,seconds=A.N.sync()-clock)
    R.verify(folder,req);print('VARIANCE',n,quality,flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd'] and H.P=='c2f3009889caa7e868e06d6fa777235ab34c6160dd8ba25f730e493002a90321'
    path=J/'logs/64limitB.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+400000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])
