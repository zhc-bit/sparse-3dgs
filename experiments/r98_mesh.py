"""98B. Freeze actual position refinements and compare full reconstructions."""
from r53_diffuse import build
from pathlib import Path
import sys,torch
from r53_build import A,B,J,R,k,T,sha,read,load
from r58_exchange import FINE
P=sha(Path(__file__).resolve());TAGS=['Graph','Direct','Reverse']
def model(n,trip,w,src,u,pre,b):
    base=J/f'results/R54C/scan{n}'
    proof=read(base/'sealed.json',read(base.parent/'dev-sealed.json',FINE)[str(n)])
    data=load(R.match(base/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    R.match(base/'Fine/verified.json',proof['cells']['Fine'])
    assert B.sig(data)==R.verify(base/'Fine')['request']['data']
    a=J/f'results/R98A/scan{n}'
    pin=read(a.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(a/'verified.json',pin);R.verify(a)
    assert torch.equal(T(load(a/'Repeat.npz')['z']),T(data['z']))
    out={}
    for t in TAGS:
        z=load(a/(t+'.npz'))['z']
        out[t]=(dict(data,z=z),dict(change_mm=float((T(z)-T(data['z'])).abs().mean()*1000)))
    return out,dict(base=proof['cells']['Fine'],parent=pin)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R98B',P,TAGS,model,'Carry actual frozen 98A positions into unchanged end-to-end optics and meshing. Compare to Direct, Reverse, Fine, U70 and C.','98limitB',1880000000)
