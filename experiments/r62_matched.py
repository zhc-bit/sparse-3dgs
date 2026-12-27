"""62B Equal-displacement controls. No scene labels, no tuning of event rank."""
from pathlib import Path
import torch,numpy as np,sys
from r62_portable import J,k,R,T,sha,read,load,run
P=sha(Path(__file__).resolve())
NEXT='736a3033a73d85d110b131663a59532a712e3ab1c4c5643494b5e6f748da7fdf'
TAGS=['MeanAll','ShuffleAll','MeanActive','ShuffleActive','Signed']
def method(w,u,b,trip,n,data,med):
    task=J/'results/R62A';root=task/f'scan{n}';cell=root/'Next'
    doc=read(root/'sealed.json',read(task/'dev-sealed.json',NEXT)[str(n)])
    R.match(cell/'verified.json',doc['cells']['Next']);v=R.verify(cell)
    assert np.array_equal(load(cell/'median.npz')['z'],med['z'])
    z=load(cell/'extraction.npz')['z']
    assert k.rawsha(z)==v['request']['extraction']
    low=T(med['z']);full=T(z);diff=full.double()-low.double()
    assert torch.equal(full>.01,low>.01) and diff.min()>=0. and diff.max()<=.0025001
    rng=torch.Generator(device=low.device).manual_seed(620200+n)
    out={t:[] for t in TAGS};audit={t:[] for t in TAGS}
    for i in range(3):
        base=low[i];step=diff[i]
        active=step>0.;hit=base>.01
        assert not (active&~hit).any()
        for label in TAGS:
            region=hit if label.endswith('All') else active
            d=step[region];assert d.numel()>0
            if label.startswith('Mean'):
                g=d.mean().expand_as(d)
            elif label.startswith('Shuffle'):
                g=d[torch.randperm(d.numel(),generator=rng,device=low.device)]
                assert torch.equal(d.sort().values,g.sort().values)
            else:
                g=d*(torch.randint(2,d.shape,generator=rng,device=low.device)*2-1)
                assert torch.equal(g.abs(),d)
            assert (d.sum()-g.abs().sum()).abs()<1.e-8
            y=base.clone();y[region]=(base[region].double()+g).float()
            assert torch.equal(hit,y>.01)
            if label in ['MeanActive','ShuffleActive','Signed']:
                assert torch.equal(y!=base,active)
            real=y.double()-base.double()
            error=float((real[region]-g).abs().max())*1000.
            assert error<.0003
            total=float(real.abs().sum()/d.sum()-1.)
            assert abs(total)<.001
            record=dict(view=i,active=int(active.sum()),new=int((y!=base).sum()),max_error=error,
                relative=total,l1=float(real.abs().mean())*1000.,signed=float(real.mean())*1000.,
                negative=int((real<0.).sum()),rms=float(real.square().mean().sqrt())*1000.,
                target_rms=float(step.square().mean().sqrt())*1000.)
            print('BALANCE',n,i,label,total,error,record['new'],record['l1'],flush=True)
            audit[label].append(record);out[label].append(y)
    return {t:k.arr(torch.stack(out[t])) for t in TAGS},audit
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    run('R62B',P,TAGS,method,'62limitB',1850000000,'Diagnostic. Match the source per-camera movement budget of Next, preserving either all rays or its support. Separate signed control.')
