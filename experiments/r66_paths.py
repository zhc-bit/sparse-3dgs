"""66B. Track new calibrated source support through S and T. Source-only 2x2."""
from pathlib import Path
import torch,numpy as np,sys
from r53_diffuse import build,A,B,J,k,T,sha,read,load,R
from r58_exchange import FINE,baseline
from r54_phase import refine
P=sha(Path(__file__).resolve());TAGS=['WideST','WideS','WideT']
LOCK=['c57a0c98aa07b193a001b01fd34379dcc0c668d0c8186c4208dc2d123f6c4d86','980ac4e067681a8e5d5fd8d74d8c932ffd9f0532e771de9def0c69fc4445d57b']
def source(n):
    group=int(list(A.DEV).index(n)%2);path=J/'results/R66A';folder=path/f'scan{n}'
    seal=read(path/(['even.json','odd.json'][group]),LOCK[group])[str(n)]
    R.match(folder/'verified.json',seal);sig=R.verify(folder);a=load(folder/'readout.npz')
    assert B.sig(a)==sig['hashes']
    return {t:T(x) for t,x in a.items()},seal
def maker(n,trip,w,src,u,v,b):
    bank,pin=source(n);z=T(u['z']);im=T(np.stack(trip[2]))/255.;K=T(trip[0])
    base=baseline(n,w,K,im,u,z,b)['Fine'];old=base['cycle'];ref=base['cycle_valid']
    add=(bank['singles']>0)&~ref
    step=torch.where(add,bank['Singles'],old)
    assert torch.equal(step[ref],old[ref]) and torch.all(step.abs()<=12.00001)
    both=dict(cycle=step,cycle_valid=add|ref)
    lookup,trace=refine(n,w,u,b,dict(Fine=base,Full=both))
    path=J/'results/R54C';cell=path/f'scan{n}'
    check=read(cell/'sealed.json',read(path/'dev-sealed.json',FINE)[str(n)])
    a=lookup['Fine'][0];q=lookup['Full'][0]
    assert B.sig(a)==B.sig(load(R.match(cell/'Fine-state.npz',check['tables']['Fine-state.npz'])))
    assert np.array_equal(a['target'][k.arr(ref).astype(bool)],q['target'][k.arr(ref).astype(bool)])
    assert not (T(a['mask']).bool()&~T(q['mask']).bool()).any()
    arms=[q,dict(a,z=q['z']),dict(q,z=a['z'])]
    states={}
    for tag,st in zip(TAGS,arms):
        hashes=B.sig(st)
        for f in ('z','target','mask'):
            which=q if tag=='WideST' or ((tag=='WideS')==(f=='z')) else a
            assert hashes[f]==B.sig(which)[f]
        info=dict(added=int(add.sum()),old=int(ref.sum()),newT=int((T(q['mask']).bool()&~T(a['mask']).bool()).sum()),
            move_mm=float((T(st['z']).double()-T(a['z']).double()).abs().mean()*1000.))
        states[tag]=(st,info)
    trace.update(phase=pin,anchor=FINE,origin=B.sig(a))
    return states,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R66B',P,TAGS,maker,'Coverage diagnostic. Replay sealed R66A Wide at missing readings only, factor S and T. No selection.','66limitB',2200000000)
