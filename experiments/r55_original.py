"""R55B. Complete the missing factorial cells on original unscaled
deformation. Source rays, no held views. Verify identical field geometry
between the two cells that differ only in the supervision switch.
"""
import sys,torch
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B,T,k
from r53_build import PIN,A
from r54_small import compare,aperture,refine
P=sha(Path(__file__).resolve());TAGS=['FullST','FullS','FullT']
def origin(n,src):
    v=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    for folder,key in [('move-C','moves'),('stereo-C','stereo'),('C','cells')]:
        R.match(src/folder/'verified.json',v[key]['C']);R.verify(src/folder)
    a=load(src/'move-C/motion.npz');s=src/'stereo-C'
    y=load(s/'update.npz');d=load(s/'measurement.npz')
    assert R.verify(src/'C')['request']['data']==B.sig(y)
    return a,y,d
def switch(n,trip,w,src,u,v,b):
    a,base,old=origin(n,src)
    assert torch.equal(T(a['delta'])*.7,T(u['delta']))
    pairs=aperture(trip,w,a,old);o,meta=compare(n,*pairs)
    assert torch.equal(o['Fine']['cycle'][pairs[0][1]],pairs[0][0][pairs[0][1]])
    vals,h=refine(n,w,a,old,dict(FullST=o['Fine'],Control=dict(cycle=pairs[0][0],cycle_valid=pairs[0][1])))
    new,meas=vals['FullST']
    assert B.sig(vals['Control'][0])==B.sig(base)
    assert meas['lost']==0 and meas['change']==0.
    out={};h['sample']=meta;h['rule']=P
    for tag,s,t in zip(TAGS,[1,1,0],[1,0,1]):
        z=new if s else base;y=new if t else base
        q=dict(z=z['z'],target=y['target'],mask=y['mask'])
        out[tag]=(q,dict(newS=s,newT=t,add=meas['add'],clash=meas['clash']))
        h[tag+'state']=B.sig(q)
    return out,h
def check():
    f=J/'results/R55B';pins=read(f/'dev-sealed.json')
    for n,h in pins.items():
        d=f/f'scan{n}';p=read(d/'sealed.json',h)
        meta=read(R.match(d/'solver.json',p['tables']['solver.json']))
        real=R.verify(A.ROOT/f'scan{n}/C');proof={}
        for t in TAGS:
            R.match(d/t/'verified.json',p['cells'][t]);proof[t]=R.verify(d/t)
            assert proof[t]['request']['data']==meta[t+'state']
        for m in ['positions','geometry']:
            assert proof['FullT'][m]==real[m] and proof['FullST'][m]==proof['FullS'][m]
    print('FACTORIAL',len(pins)*3,'identity_ok',flush=True)
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R55B',P,TAGS,switch,'Original full C motion. Cross original vs new position and supervision on exact measures aligned to C. No selection.','55limitB',2100000000)
    check()
