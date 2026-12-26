"""R57C. Identical per-pair source matches. Test whether interpolation
of invalid reverse candidates changes geometry through cycle admission.
"""
from pathlib import Path
import sys,torch,numpy as np
from r57_witness import G,stereo
from r54_phase import refine
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import A,PIN
P=sha(Path(__file__).resolve());TAGS=['Majority','Nearest','ValidMix','Append']
def reverse(z,bank,i,j):
    a,r=bank[i,j],bank[j,i];q=a['q'];target=a['t'];mask=a['folded']
    h,w=target.shape;src=z[j]+.001*r['d']
    # Preserve the precise nearest-neighbour convention of the old test.
    good=G.sample(r['folded'].float(),q,'nearest')>.5
    near=G.sample(src,q,'nearest')
    bil=G.sample(src,q)
    assert torch.equal(a['cycle'],mask&good&((bil-target).abs()*1000.<1.5))
    u,v=q.floor().unbind(-1);x=q[...,0]-u;y=q[...,1]-v
    ix=u.long().clamp(0,w-2)+w*v.long().clamp(0,h-2)
    idx=ix[...,None]+ix.new_tensor([0,1,w,w+1])
    wt=torch.stack([(1.-x)*(1.-y),x*(1.-y),(1.-x)*y,x*y],-1)
    assert ((wt.sum(-1)-1.).abs()<1.e-5).all()
    ready=r['folded'].flatten()[idx]
    # Axial errors are represented directly to avoid cancellation of metre depths.
    err=(src.flatten()[idx]-target[...,None])*1000.
    votes=ready&(err.abs()<1.5)
    mass=(wt*ready).sum(-1);support=(wt*votes).sum(-1)
    mono=(mass>.5)&((wt*ready*err).sum(-1).abs()<1.5*mass)
    tests=dict(Majority=mask&(support>.5),
        Nearest=mask&good&((near-target).abs()*1000.<1.5),ValidMix=mask&mono)
    old=a['cycle'];mix=mask&(mass<.999999)
    info=dict(i=i,j=j,fold=int(mask.sum()),old=int(old.sum()),mix=int(mix.sum()),
        accepted_mixed=int((mix&old).sum()),invalid_weight=float((1.-mass[old]).sum()),
        all_far=int((old&~votes.any(-1)).sum()),bilinear_cross=int((old&good&~tests['Nearest']).sum()),
        near_rejected=int((tests['Nearest']&~old).sum()))
    for tag,m in tests.items():
        info[tag]=dict(keep=int(m.sum()),gain=int((m&~old).sum()),loss=int((old&~m).sum()),
                       add_mixed=int((mix&m&~old).sum()),drop_mixed=int((mix&old&~m).sum()))
    return tests,info
def columns(n,trip,w,u,b):
    K,_,imgs,_=trip;z=T(u['z']);m=T(b['valid']).bool();d=T(b['d'])
    bank=stereo(w,T(K),T(np.stack(imgs))/255.,z,b)
    buf={};log=[]
    for i,j in bank:
        masks,diag=reverse(z,bank,i,j);buf[i,j]=masks;log.append(diag)
    out={}
    for tag in TAGS[:3]:
        new={ij:dict(a,cycle=buf[ij][tag]) for ij,a in bank.items()}
        result=G.stack_33(w,new)
        a=result['cycle_valid'];r=result['cycle']
        assert (r[~a]==0).all()
        out[tag]=dict(cycle=r,cycle_valid=a)
    r=out['Majority']['cycle'];a=out['Majority']['cycle_valid']
    out['Append']=dict(cycle=torch.where(m,d,r),cycle_valid=m|a)
    return out,log
def maker(n,trip,w,src,u,v,b):
    tm=A.N.sync();obs,log=columns(n,trip,w,u,b)
    search=A.N.sync()-tm
    out,trace=refine(n,w,u,b,obs)
    assert out['Append'][1]['lost']==0 and out['Append'][1]['change']==0.
    trace.update(pair=log,parent=sha(src/'stereo-U70/verified.json'),elapsed=search)
    print('REVERSE',n,[(t,i['add'],i['lost']) for t,(_,i) in out.items()],search,flush=True)
    return out,trace
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R57C',P,TAGS,maker,'Same forward candidates and stereo. Compare majority support, nearest, masked interpolation, retain and append.','57limitC',2800000000)
