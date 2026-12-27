"""63A Assign a frozen optical displacement distribution using source-view residuals."""
from pathlib import Path
import torch,numpy as np,sys
from r62_portable import J,k,R,T,sha,read,load,run
P=sha(Path(__file__).resolve())
NEXT='736a3033a73d85d110b131663a59532a712e3ab1c4c5643494b5e6f748da7fdf'
from experiments import r34_photo as G
from itertools import permutations
TAGS=['RefitRank','TRank','CenterRank','Inverted','LocalRank']
def measure(w,K,im,base,width):
    bank={(i,j):G.sweep(0,w,K,im,base,i,j,49,width) for i,j in permutations(range(3),2)}
    for i,j in bank:G.cycle(base,bank,i,j)
    obs=G.stack_33(w,bank)
    return obs['cycle'].double(),obs['cycle_valid']
def method(w,u,b,trip,n,data,med):
    task=J/'results/R62A';root=task/f'scan{n}';cell=root/'Next'
    doc=read(root/'sealed.json',read(task/'dev-sealed.json',NEXT)[str(n)])
    R.match(cell/'verified.json',doc['cells']['Next']);v=R.verify(cell)
    assert np.array_equal(load(cell/'median.npz')['z'],med['z'])
    z=load(cell/'extraction.npz')['z']
    assert k.rawsha(z)==v['request']['extraction']
    low=T(med['z']);full=T(z);diff=full.double()-low.double()
    assert torch.equal(full>.01,low>.01) and diff.min()>=0. and diff.max()<=.0025001
    rng=torch.Generator(device=low.device).manual_seed(630100+n)
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    center=T(data['z']).double()*1000.-low.double()*1000.
    mt=T(data['mask']).bool()
    cached=torch.where(mt,T(data['target']).double()-low.double()*1000.,center)
    base=torch.where(low>.01,low,T(data['z']))
    a,r=measure(w,K,im,base,7);b0,s=measure(w,K,im,base,5)
    fresh=torch.where(r,a,torch.where(s,b0,cached))
    out={t:[] for t in TAGS};audit={t:[] for t in TAGS}
    ht,wd=low.shape[-2:];yx=torch.arange(ht*wd,device=low.device).reshape(ht,wd)
    cellid=((yx//wd)*16//ht)*21+((yx%wd)*21//wd)
    for i in range(3):
        z0=low[i];hit=z0>.01;d=diff[i][hit]*1000.
        tie=torch.randperm(len(d),generator=rng,device=low.device)
        groups=cellid[hit];h=fresh[i][hit]
        assert torch.isfinite(h).all() and float(d.sum())>0.
        for tag,pred in zip(TAGS,[fresh,cached,center,-fresh,fresh]):
            y=pred[i][hit];assert torch.isfinite(y).all()
            order=tie[torch.argsort(y[tie],stable=True)]
            src=torch.argsort(d)
            if tag=='LocalRank':
                order=order[torch.argsort(groups[order],stable=True)]
                src=src[torch.argsort(groups[src],stable=True)]
                assert torch.equal(groups[src],groups[order])
            g=torch.empty_like(d);g[order]=d[src]
            assert torch.equal(g.sort().values,d.sort().values)
            gain=float(((d-y).square()-(g-y).square()).mean())
            assert gain>=-1.e-9
            z=z0.clone();z[hit]=(z0[hit].double()+.001*g).float()
            assert torch.equal(z>.01,hit)
            real=(z[hit].double()-z0[hit].double())*1000.
            err=float((real-g).abs().max());l1=float(real.sum()/d.sum()-1.)
            assert err<.0003 and abs(l1)<.001
            audit[tag].append(dict(view=i,count=len(d),win7=int((r[i]&hit).sum()),win5=int((~r[i]&s[i]&hit).sum()),
                winT=int((~r[i]&~s[i]&mt[i]&hit).sum()),winS=int((~r[i]&~s[i]&~mt[i]&hit).sum()),
                hit=int((g>0).sum()),err=err,l1=l1,objective=gain,against_refit=float(((d-h).square()-(g-h).square()).mean())))
            out[tag].append(z)
        print('ASSIGN',n,i,audit[TAGS[0]][-1],flush=True)
    return {t:k.arr(torch.stack(out[t])) for t in TAGS},audit
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    run('R63A',P,TAGS,method,'63limitA',1850000000,'Fresh 7 then 5 source sweep at median, T and S fallback. Per camera fixed empirical Next displacement distribution, sorted by signed observation. Seed 630100+scan.')
