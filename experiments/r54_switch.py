"""R54D. Which part of a new real-image read matters? Reuse U70 and
Span and change just the role of the added evidence. Diagnostic only.
"""
import sys
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B
P=sha(Path(__file__).resolve())
S54='5f5ecadda9831f4595d01bf12284caed693f9b2208e91d3aa703c026a30249b9'
TAGS=['Position','Target']
def switch(n,trip,w,src,u,v,b):
    f=J/'results/R54B';d=f/f'scan{n}'
    proof=read(d/'sealed.json',read(f/'dev-sealed.json',S54)[str(n)])
    key='Span-state.npz';new=load(R.match(d/key,proof['tables'][key]))
    R.match(d/'Span'/'verified.json',proof['cells']['Span'])
    a=R.verify(d/'Span');r=R.verify(src/'U70')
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
    f=J/'results/R54D';pins=read(f/'dev-sealed.json')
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
    build('R54D',P,TAGS,switch,'No selection. Between U70 and Span, swap solver and opacity targets. Exact equal geometry tests.', '54limitD',1340000000)
    check()
