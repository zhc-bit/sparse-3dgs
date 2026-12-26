"""R54F. Which part of a new real-image read matters? Reuse U70 and
Fine and change just the role of the added evidence. Diagnostic only.
"""
import sys
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B
P=sha(Path(__file__).resolve())
S54='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
TAGS=['Position','Target']
def switch(n,trip,w,src,u,v,b):
    f=J/'results/R54C';d=f/f'scan{n}'
    proof=read(d/'sealed.json',read(f/'dev-sealed.json',S54)[str(n)])
    key='Fine-state.npz';new=load(R.match(d/key,proof['tables'][key]))
    R.match(d/'Fine'/'verified.json',proof['cells']['Fine'])
    a=R.verify(d/'Fine');r=R.verify(src/'U70')
    assert a['request']['data']==B.sig(new) and r['request']['data']==B.sig(v)
    assert all(B.sig(new)[k]!=B.sig(v)[k] for k in ('z','target','mask'))
    mix={};meta={}
    for t,s in zip(TAGS,[1,0]):
        z,y=(new,v) if s else (v,new)
        q=dict(z=z['z'],target=y['target'],mask=y['mask'])
        mix[t]=(q,dict(newS=s,newT=1-s))
        h=B.sig(q);m=a if s else r;g=r if s else a
        assert h['z']==m['request']['data']['z']
        for k in ['target','mask']:assert h[k]==g['request']['data'][k]
        meta[t]=dict(state=h,positions=m['positions'],geometry=m['geometry'])
    return mix,meta
def check():
    f=J/'results/R54F';pins=read(f/'dev-sealed.json')
    for n,h in pins.items():
        d=f/f'scan{n}';p=read(d/'sealed.json',h)
        meta=read(R.match(d/'solver.json',p['tables']['solver.json']))
        for t in TAGS:
            R.match(d/t/'verified.json',p['cells'][t]);proof=R.verify(d/t)
            assert all(proof[k]==meta[t][k] for k in ['positions','geometry'])
            assert proof['request']['data']==meta[t]['state']
    print('CROSS',len(pins)*2,'identity_ok',flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R54F',P,TAGS,switch,'No selection. Between U70 and Fine, swap solver and opacity targets. Exact equal geometry tests.', '54limitF',1340000000)
    check()
