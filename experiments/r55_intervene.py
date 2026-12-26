"""R55C: natural intervention. Only insert half of the novel position
observations per source camera. T is invariant. Do not load any outcomes.
"""
import sys,torch
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import PIN,A
from r54_small import compare,aperture,refine
P=sha(Path(__file__).resolve());TAGS=['Reach','Local','Random','Product']
FROZEN='bdf7cfd68dbf67221f591de2317f63430ad818b0e4ddb8604549aaee9b3800d0'
ROOT='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
INFL='d571e13316146e4ca41083d82c396fd545bc218e2ebcc6a06892ce767fc5fba7'
def choose(n,trip,w,src,u,v,b):
    root=J/'reports/55Influence'/INFL[:12];p=root/f'pred{n}'
    lock=read(root/'predictions-sealed.json',FROZEN)
    R.match(p/'verified.json',lock[str(n)])
    q=R.verify(p)['request'];assert q['code']==INFL and q['root']==ROOT and q['base']==PIN
    cuts=load(p/'predictions.npz')
    s=J/'results/R54C';g=s/f'scan{n}'
    proof=read(g/'sealed.json',read(s/'dev-sealed.json',ROOT)[str(n)])
    file='Fine-state.npz';orig=load(R.match(g/file,proof['tables'][file]))
    new=compare(n,*aperture(trip,w,u,b))[0]['Fine']
    vals,trace=refine(n,w,u,b,dict(Fine=new));assert B.sig(vals['Fine'][0])==B.sig(orig)
    z=T(u['z']);m=T(b['valid']).bool();novel=new['cycle_valid']&~m;shift=new['cycle']
    assert torch.equal(T(cuts['z']),z) and torch.equal(shift[m],T(b['d'])[m])
    out={};hits={};hashes=set()
    for t in TAGS:
        key='Fine'+t.lower()+'cut';take=T(cuts[key]).bool()
        assert not (take&~novel).any() and torch.equal(take.sum((1,2)),novel.sum((1,2))//2)
        mask=m|take;dd=torch.where(mask,shift,0.)
        ans,history=solve(w,u,dd,mask)
        data=dict(orig,z=k.arr(z+.001*ans))
        assert all(data[l] is orig[l] for l in ('mask','target'))
        h=k.rawsha(k.arr(take));hashes.add(h)
        hits[t]=dict(by_camera=take.sum((1,2)).tolist(),key=key,selection=h,trace=history,used=B.sig(data))
        out[t]=(data,dict(all_new=int(novel.sum()),chosen=int(take.sum()),iterations=len(history),
                          dx=float((1000.*(T(orig['z'])-T(data['z']))).abs().mean())))
    assert len(hashes)==4
    return out,dict(proof=trace,draws=hits,influence=FROZEN)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R55C',P,TAGS,choose,'Prespecified half-mask natural interventions on position only. Fixed Fine supervision. Diagnostic only.','55limitC',2780000000)
