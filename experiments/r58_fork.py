"""58C. Post-Fine unresolved rays only. Compare location versus averaging
of two source-to-partner votes. Neither reverse edge may have passed."""
import sys,torch,numpy as np
from pathlib import Path
from itertools import permutations
from r58_exchange import G,stereo,baseline,refine
from r53_diffuse import build,k,T,sha
P=sha(Path(__file__).resolve());TAGS=['Fork','Single','Matched']
def collect(n,trip,w,u,b):
    K,_,images,_=trip;K=T(K);im=T(np.stack(images))/255.;z=T(u['z'])
    stereo(w,K,im,z,b);base=baseline(n,w,K,im,u,z,b)
    bank={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in bank:G.cycle(z,bank,i,j)
    check=G.stack_33(w,bank)
    assert all(torch.equal(check[t],base['Small'][t]) for t in base['Small'])
    d=base['Fine']['cycle'];m=base['Fine']['cycle_valid']
    sets={t:[] for t in TAGS};meta=[]
    rng=torch.Generator(device=z.device).manual_seed(580300+n)
    for i in range(3):
        a,c=[bank[i,j] for j in range(3) if j!=i]
        left=a['folded'];right=c['folded']
        pool=~m[i]&(left|right)&~a['cycle']&~c['cycle']
        gap=(a['d']-c['d']).abs()
        valid=pool&left&right&(gap<=1.75)
        single=torch.where(left&(~right|(a['score']<=c['score'])),a['d'],c['d'])
        both=(a['d']+c['d'])*.5
        ids=pool.flatten().nonzero().flatten()
        count=int(valid.sum());take=torch.zeros_like(pool)
        take.view(-1)[ids[torch.randperm(len(ids),generator=rng,device=z.device)[:count]]]=True
        assert int(take.sum())==count and not (take&~pool).any()
        meta.append(dict(view=i,added=count,pool=len(ids),overlap=int((take&valid).sum()),
                        discrepancy=float(gap[valid].sum())/max(1,count)))
        for t,v,mask in zip(TAGS,[both,single,single],[valid,valid,take]):
            sets[t].append((torch.where(mask,v,d[i]),mask|m[i]))
    values={}
    for t in TAGS:
        x,y=map(torch.stack,zip(*sets[t]))
        assert not (m&~y).any() and torch.equal(x[m],d[m]) and float(x.abs().max())<=12.
        values[t]=dict(cycle=x,cycle_valid=y)
    assert torch.equal(values['Single']['cycle_valid'],values['Fork']['cycle_valid'])
    return values,meta,base
def maker(n,trip,w,src,u,v,b):
    data,notes,_=collect(n,trip,w,u,b)
    out,h=refine(n,w,u,b,data);h.update(new=notes,seed=580300+n)
    print('FORK',n,notes,flush=True)
    return out,h
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R58C',P,TAGS,maker,'Keep 7 and 5 accepted reads. On rays with two cycles missing, require both folded forward estimates and agreement. Compare same rays best and matched count best.','58limitC',2100000000)
