"""76A. Complete the paired supervision crossing at U70, and test
position-only supervision as well as raw versus folded measurements."""
from pathlib import Path
from itertools import permutations
import sys,torch,numpy as np
from r53_diffuse import build,sha,J,R,read,load,B,T,k,A
from r58_exchange import FINE,extra,G,stereo
from r54_phase import refine
P=sha(Path(__file__).resolve())
from r53_build import PIN
from r58_exchange import baseline
TAGS=['NativeU','FoldSelf','Loose']
def read_at(bank,field):
    out=[]
    for i in range(3):
        pair=[]
        for j in range(3):
            if i==j:continue
            a=bank[i,j]
            keep=a[field]
            pair.append((keep,a['d']))
        (x,a),(y,b)=pair
        num=x.float()+y.float()
        ok=(x|y)&~(x&y&((a-b).abs()>1.75))
        value=(x*a+y*b)/num.clamp_min(1.)
        out.append((torch.where(ok,value,0.),ok))
    return tuple(map(torch.stack,zip(*out)))
def maker(n,trip,w,src,u,v,b):
    base=J/f'results/R54C/scan{n}';proof=read(base/'sealed.json',read(base.parent/'dev-sealed.json',FINE)[str(n)])
    fine=load(R.match(base/'Fine-state.npz',proof['tables']['Fine-state.npz']))
    s=T(fine['z']);m=T(fine['mask']).bool();y=T(fine['target'])
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    big=stereo(w,K,im,z,b)
    small={(i,j):G.sweep(0,w,K,im,z,i,j,49,5) for i,j in permutations(range(3),2)}
    def group(field):
        x,l=read_at(big,field);b,t=read_at(small,field)
        return z*1000.+torch.where(l,x,b),(l|t)&~m
    f,fd=group('folded');v,vd=group('valid');vd&=~fd;rest=~m&~fd&~vd
    root=J/f'results/R70A/scan{n}';doc=read(root/'sealed.json',read(root.parent/'dev-sealed.json')[str(n)])
    old=load(R.match(root/'OpenFold-state.npz',doc['tables']['OpenFold-state.npz']))
    assert torch.equal(T(old['mask']).bool(),m|fd) and torch.equal(T(old['target']),torch.where(fd,f,y))
    assert torch.equal(s,T(old['z']))
    step,hit=read_at(big,'folded')
    first=load(src/'stereo-U70/update.npz')
    assert B.sig(first)==R.verify(src/'stereo-U70')['hashes']
    out={}
    for tag,(data,val,seen) in zip(TAGS,[(first,1000.*z+step,hit),(fine,1000.*s,fd),(fine,torch.where(fd,f,v),fd|vd)]):
        mark=T(data['mask']).bool();extra=seen&~mark;yy=T(data['target'])
        obj=dict(data,target=k.arr(torch.where(extra,val,yy)),mask=k.arr(mark|extra))
        assert torch.equal(T(obj['target'])[mark],yy[mark]) and B.sig(data)['z']==B.sig(obj)['z']
        out[tag]=(obj,dict(added=int(extra.sum()),old=int(mark.sum()),change=float((val-1000.*T(data['z'])).abs()[extra].mean())))
    return out,dict(parent=B.sig(old),fine=FINE,folded=int(fd.sum()),valid=int(vd.sum()))
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R76A',P,TAGS,maker,'Native U70 and Fold on original observed S or one-way valid measurements.','76limitA',2000000000)
