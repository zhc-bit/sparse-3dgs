"""70A. Preserve S and all T. Cross-view geometric verification of folded
raw-image observations for the missing first-hit objective only."""
from pathlib import Path
from itertools import permutations
import sys,torch,numpy as np
from r53_diffuse import build,sha,J,R,read,load,B,T,k,A
from r58_exchange import FINE,extra,G,stereo
from r54_phase import refine
P=sha(Path(__file__).resolve())
TAGS=['SurfaceCheck','SelfTarget','OpenFold']
def read_at(bank,s,verify):
    out=[]
    for i in range(3):
        pair=[]
        for j in range(3):
            if i==j:continue
            a=bank[i,j]
            keep=a['folded']
            if verify:keep=keep&((G.sample(s[j],a['q'])-a['t']).abs()*1000.<1.5)
            pair.append((keep,a['d']))
        (x,a),(y,b)=pair
        num=x.float()+y.float()
        ok=(x|y)&~(x&y&((a-b).abs()>1.75))
        value=(x*a+y*b)/num.clamp_min(1.)
        out.append((torch.where(ok,value,0.),ok))
    return tuple(map(torch.stack,zip(*out)))
def prepare(n,trip,w,u,b):
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    tac=A.N.sync();main=stereo(w,K,im,z,b)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    fine=extra(G.stack_33(w,small),b)
    lookup,trace=refine(n,w,u,b,dict(Fine=fine));state=lookup['Fine'][0]
    dt=A.N.sync()-tac
    path=J/'results/R54C';cell=path/f'scan{n}'
    check=read(cell/'sealed.json',read(path/'dev-sealed.json',FINE)[str(n)])
    assert B.sig(state)==B.sig(load(R.match(cell/'Fine-state.npz',check['tables']['Fine-state.npz'])))
    s=T(state['z']);old=T(state['mask']).bool();y=T(state['target'])
    assert not (fine['cycle_valid']&~old).any()
    def group(verify):
        x,m=read_at(main,s,verify);q,v=read_at(small,s,verify)
        return 1000.*z+torch.where(m,x,q),(m|v)&~old
    tic=A.N.sync();depth,add=group(True);extra_s=A.N.sync()-tic
    anydepth,anyadd=group(False)
    trace.update(fine=FINE,source=B.sig(state),base_s=dt,verification_s=extra_s)
    arms=[(depth,add),(s*1000.,add),(anydepth,anyadd)]
    states={}
    for tag,(new,m) in zip(TAGS,arms):
        aim=torch.where(m,new,y);active=m|old
        assert torch.equal(aim[old],y[old]) and not (m&old).any()
        assert torch.isfinite(aim).all() and (aim[m]>10.).all() and m.any()
        cand=dict(state,target=k.arr(aim),mask=k.arr(active))
        info=dict(orig=int(old.sum()),added=int(m.sum()),overlap=int((m&add).sum()),
            shift=float((new-s*1000.).abs()[m].mean()),cost_s=extra_s)
        states[tag]=(cand,info)
    assert all(np.array_equal(r[0]['z'],state['z']) for r in states.values())
    assert np.array_equal(states[TAGS[0]][0]['mask'],states[TAGS[1]][0]['mask'])
    return states,trace
def maker(n,trip,w,src,u,v,b):
    return prepare(n,trip,w,u,b)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R70A',P,TAGS,maker,'Real forward observation checked by an alternate S surface. New T only. Fixed original geometry and anchors.','70limitA',2000000000)
