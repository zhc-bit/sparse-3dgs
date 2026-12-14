"""Conditional color test. Exclude a source in BOTH angular fit and anchor colors.
Frozen geometry, optical parameters and order still depend on every source.
"""
from .r38_state import *
from . import r33_light as lumi
import torch.nn.functional as F
ARMS=['Constant','Center','Linear','Half','Segment','Support']
def two38(bank,P,j):
    rest=[i for i in range(3) if i!=j]
    chosen={k:[v[i] for i in rest] for k,v in bank.items()}
    vs,h,bar,err=prepare_light(chosen,P,'both')
    total=torch.zeros_like(bar)
    for v in vs:
        # Apply W^T to the actual observations. Do not initialize from the missing image.
        op=set_rgb(v['op'],torch.zeros_like(bar))
        _,u,_=adjoint(v['cam'],op,v['y'])
        total-=u*v['weight']
    c0=((total+.005)/(h+.01)[:,None]).clamp(0.,1.)
    assert torch.isfinite(c0).all()
    a,b=vs[0]['v']+vs[2]['v'],vs[1]['v']+vs[3]['v']
    assert torch.allclose(h,a+b,atol=2.e-5)
    rank=((a>.025).long()+(b>.025).long())
    return (vs,h,bar,err),c0,a,b,rank
def colors38(S,c,B,o,static,cam,G,a,b):
    d=direction(cam,G[0]);x,y=S[0][0]['d'],S[0][1]['d']
    t=((d-x)*(y-x)).sum(1)/(y-x).square().sum(1).clamp_min(1.e-12)
    seg=x+t[:,None].clamp(0.,1.)*(y-x)
    R=basis_color(c,B,d-o)
    C=basis_color(c,B,seg-o)
    balanced=(4.*a*b/(a+b).square().clamp_min(1.e-12)).clamp(0.,1.)
    conf=balanced*(a+b)/(a+b+.035)
    cap=1./(1.+(t-t.clamp(0.,1.)).abs())
    return dict(Constant=static,Center=c,Linear=R,Half=(R+c)*.5,Segment=C,
        Support=c+(C-c)*(conf*cap)[:,None]),t
@torch.no_grad()
def front(n,ns,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    if saved38(n,tag,lock,ARMS):return
    d=out38(n,tag);files={};w,M,err=base36(n,ns);P=M['parent']
    bank,hs=views38(n,w)
    rows=[];fit=[];stats=[];hist=[]
    for j,src in enumerate(SOURCES):
        ident=dict(scan=n,skip=src,lock=lock,code=io.sha(Path(__file__)),photos=hs)
        file=d/f'fold-{src}.json'
        if file.exists():
            part=io.read(file);assert part['identity']==ident
        else:
            S,c0,a,b,rank=two38(bank,P,j)
            log=[];records=[];meta=[];srcfit=[]
            static,_,_,step0=radiance(n,'Constant',S,c0,24,None,True,log)
            c,B,o,step1=radiance(n,'Linear',S,c0,24,.035,True,log)
            for row in log:row.update(skip=src)
            for res in ['std','full']:
                for i,(cam,im) in enumerate(bank[res]):
                    G=query(cam,P)
                    C,t=colors38(S,c,B,o,static,cam,G,a,b)
                    if i==j:
                        one=F.one_hot(rank,num_classes=3).float()
                        rr=render(cam,*set_rgb(G,one));z=depth32(rr);al=rr['alpha']
                        bins=rr['rgb'].argmax(-1);bins[al<.5]=3
                        assert (rr['rgb'].sum(-1)-al).abs().max()<2.e-5
                        meta.append(dict(scan=n,skip=src,res=res,mix=float(t.mean()),
                            extra=float(((t<0)|(t>1)).float().mean()),zero=int((rank==0).sum()),
                            single=int((rank==1).sum()),both=int((rank==2).sum()),s0=step0,s1=step1,
                            residual=float((C['Linear']-c).abs().mean())))
                    for k,col in C.items():
                        if i!=j and k not in ('Linear','Constant','Segment','Support'):continue
                        rr=render(cam,*set_rgb(G,col.clamp(0.,1.)));rgb=rr['rgb']
                        r=dict(scan=n,skip=src,res=res,view=SOURCES[i],arm=k,
                            psnr=float(ps38(rgb,im)),clip=float(((col<0)|(col>1)).float().mean()))
                        if i!=j:srcfit.append(r);continue
                        assert torch.equal(z,depth32(rr)) and torch.equal(al,rr['alpha'])
                        e=(rgb.clamp(0.,1.)-im).square().mean(2).double()
                        for code in range(4):
                            m=bins==code;r['n'+str(code)]=int(m.sum());r['sse'+str(code)]=float(e[m].sum())
                        records.append(r)
            part=dict(identity=ident,stats=meta,trace=log,rows=records,fit=srcfit)
            io.put(file,part)
        files[file.name]=io.sha(file);stats+=part['stats'];hist+=part['trace']
        rows+=part['rows'];fit+=part['fit']
        for key,arr in [('folds',rows),('train',fit),('status',stats),('trace',hist)]:table(d/(key+'.csv'),arr)
        print('FOLD38',n,src,*[round(x['psnr'],5) for x in part['rows'] if x['res']=='full'],round(time.monotonic()-start,1),flush=True)
    assert len(rows)==36 and len(stats)==6 and len(fit)==48
    finish38(n,tag,d,files,__file__,start,arms=ARMS,lock=lock,type='conditional',err=err,photos=hs,
        upstream=io.sha(Path(lumi.__file__)),steps=24,protected=len(rows),video=0)
if __name__=='__main__':
    a,ns=args37();lock=freeze38([trunk36(ns)],ns)
    for n in a.scan:front(n,ns,a.out,lock)