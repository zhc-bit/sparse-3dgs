"""73A. Reuse folded matching as additional first-hit targets only.
Original deformation amplitude, baseline and secondary window controls."""
from pathlib import Path
from itertools import permutations
import sys,torch,numpy as np
from r53_diffuse import build,sha,J,R,read,load,B,T,k,A
from r58_exchange import FINE,extra,G,stereo
from r54_phase import refine
P=sha(Path(__file__).resolve())
from r53_build import PIN
TAGS=['NativeFold','FullFold']
def origin(n,src):
    v=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    for folder,key in [('move-C','moves'),('stereo-C','stereo'),('C','cells')]:
        R.match(src/folder/'verified.json',v[key]['C']);R.verify(src/folder)
    a=load(src/'move-C/motion.npz');s=src/'stereo-C'
    y=load(s/'update.npz');d=load(s/'measurement.npz')
    assert R.verify(src/'C')['request']['data']==B.sig(y)
    return a,y,d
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
def maker(n,trip,w,src,u,v,b):
    c,data,old=origin(n,src)
    z=T(c['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    start=A.N.sync();main=stereo(w,K,im,z,old)
    native=dict(cycle=T(old['d']),cycle_valid=T(old['valid']).bool())
    cost=A.N.sync()-start
    start=A.N.sync();x,m=read_at(main,z,False);fast=A.N.sync()-start
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    for i,j in small:G.cycle(z,small,i,j)
    fine=extra(G.stack_33(w,small),old)
    look,tr=refine(n,w,c,old,dict(Native=native,Full=fine))
    a=look['Native'][0];q=look['Full'][0]
    assert B.sig(a)==B.sig(data)
    path=J/'results/R55B';d=path/f'scan{n}'
    check=read(d/'sealed.json',read(path/'dev-sealed.json')[str(n)])
    raw=load(R.match(d/'FullST-state.npz',check['tables']['FullST-state.npz']))
    assert B.sig(q)==B.sig(raw)
    y,r=read_at(small,z,False)
    arms=[(a,x,m),(q,torch.where(m,x,y),r|m)];out={}
    for tag,(base,dz,mask) in zip(TAGS,arms):
        keep=T(base['mask']).bool();add=mask&~keep;ref=T(base['target']);target=1000.*z+dz
        state=dict(base,target=k.arr(torch.where(add,target,ref)),mask=k.arr(add|keep))
        assert B.sig(state)['z']==B.sig(base)['z'] and torch.equal(T(state['target'])[keep],ref[keep])
        assert torch.isfinite(target).all() and add.any()
        meta=dict(orig=int(keep.sum()),added=int(add.sum()),change=float((target-1000.*T(base['z'])).abs()[add].mean()),
             read_s=fast,base_s=cost)
        out[tag]=(state,meta)
    tr['parent']=[B.sig(a),B.sig(q)]
    return out,tr
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R73A',P,TAGS,maker,'K5 unscaled: folded photo candidates at empty T only. Native and additional small-window setup.','73limitA',1230000000)
