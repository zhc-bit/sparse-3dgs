"""R54B. Extend the domain of a measurement, leaving all original
accepted cycles bitwise fixed. Exact width-7 replay, two alternate
source-only apertures. A wide-only completion of reads is the control.
"""
import sys,torch,numpy as np
from pathlib import Path
from r53_diffuse import build,k,A,B,T,sha
from r54_phase import refine
P=sha(Path(__file__).resolve());TAGS=['Span','Wide','Fixed']
def aperture(trip,w,u,b):
    K,E,img,_=trip;z=T(u['z']);im=T(np.stack(img))/255.
    def read(a):
        p=k.measure39(0,w,T(K),im,z,49,a)
        return p['cycle'],p['cycle_valid']
    d,m=read(7)
    assert torch.equal(m,T(b['valid']).bool()) and torch.equal(d,T(b['d']))
    return (d,m),read(5),read(11)
def candidates(c,s,w):
    d,m=c;u,a=s;t,b=w
    pair=a&b;conflict=pair&(abs(u-t)>1.75)
    agree=pair&~conflict
    new=(a|b)&~conflict
    both=torch.where(agree,(u+t)*.5,torch.where(a,u,t))
    def assemble(z,v,keep):
        if keep:
            z=torch.where(m,d,z);v=v|m
            assert torch.equal(z[m],d[m]) and not (m&~v).any()
        return dict(cycle=torch.where(v,z,0.),cycle_valid=v)
    data={'Span':assemble(both,new,True),'Wide':assemble(t,b,True),'Fixed':assemble(t,b,False)}
    diag=dict(regular=int(m.sum()),small=int(a.sum()),large=int(b.sum()),novel_pair=int((~m&agree).sum()),
        novel_conflict=int((~m&conflict).sum()),only_small=int((a&~b&~m).sum()),only_large=int((b&~a&~m).sum()))
    return data,diag
def maker(n,trip,w,src,u,v,b):
    t=A.N.sync();obs,meta=candidates(*aperture(trip,w,u,b))
    print('SUPPORT',n,meta,round(A.N.sync()-t,3),flush=True)
    out,proof=refine(n,w,u,b,obs);proof['union']=meta
    return out,proof
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R54B',P,TAGS,maker,'Unchanged U70 read first. Fill only its unsupported rays from 5 and 11 windows, reject their 1.75 mm conflicts vs 11 only vs replacing 7 with 11. Same 49 candidates and cycle checks.','54limitB',2010000000)
