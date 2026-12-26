"""51D numerical boundary tests. 3-source production implementations and
a separate FP64 generalized five-direction corroboration, not a five-view system.
"""
import tempfile,sys,os
from itertools import permutations
import torch
from r51_light import *
from experiments import r43_linear as la
DIGEST=sha(Path(__file__).resolve())
tgt=J/'reports/51D-basis'
unit=lambda t:torch.nn.functional.normalize(t,dim=-1)
def synthetic(K0):
    edge=['empty','one','two','tiny','nearly_parallel','coincident','antipodal','all','tiny_total']
    n=6144;draw=lambda *shape:torch.randn(*shape,device='cuda')
    pos=draw(n,3)*.05;pos[:,2]+=1.
    c=draw(K0,3)*.07
    w=torch.rand(n,K0,device='cuda')+.01
    y=torch.rand(n,K0,3,device='cuda')
    prior=torch.rand(n,3,device='cuda')
    for name in edge:
        v=w.clone();cam=c.clone()
        if name=='empty':v.zero_()
        if name=='one':v[:,1:]=0.
        if name=='two':v[:,2:]=0.
        if name=='tiny':v[:,-1]*=1.e-11
        if name=='tiny_total':v*=1.e-15
        if name=='nearly_parallel':cam[:]=cam[0:1].clone()+cam*1.e-5
        if name=='coincident':cam[:]=cam[0:1].clone()
        if name=='antipodal':cam[1]=2*pos.mean(0)-cam[0]
        yield name,cam,pos,v,y,prior
def triple(name,cam,pos,w,y,prior,order):
    seq=list(order)
    v=w[:,seq];src=cam[seq].contiguous();d=Z.directions(pos,src)
    S=([dict(v=v[:,i%3]*.5,d=d[:,i%3],weight=.5,y=y[:,seq[i%3]],gate=v[:,i%3])
        for i in range(6)],v.sum(1),la.center(d,v),0.)
    def op(m,c,grad):return (c-m['y'])*m['gate'][:,None] if grad else (c-m['y'])*m['gate'][:,None].sqrt()+m['y']
    x,trace,_,_=dense('SH3',S,prior,op,{})
    with M.strict():
        a,h,_,diag=K.solve(S,prior,op);f=tempfile.TemporaryFile(dir=J/'tmp');z=K.store(f,a,src,'1'*64)
    f.seek(0);q,stat,cen=Z.decode(f,pos,'1'*64);f.close()
    assert z==stat and torch.equal(src,cen)
    e=Z.bound(q['coeff'].double()-x['coeff'].double())+(q['color'].double()-sh.fold(x)['color'].double()).abs().amax(1)
    assert torch.isfinite(e).all()
    return q,dict(kind=name,case=''.join(map(str,seq)),n=len(pos),bound=float(e.max()),over=int((e>1.e-5).sum()),literal=stat['literal'],
                obj=max(abs(b['obj']-c['obj']) for b,c in zip(trace,h)),rank1=stat['rank1'],rank2=stat['rank2'])
def general(m,name,cam,pos,w,y,prior,seq):
    d=unit(Z.directions(pos,cam[seq]).double());v=w[:,seq].double()
    q=v/v.sum(1,keepdim=True).where(v.sum(1,keepdim=True)>0,1.)
    f=sh.design(d,3);r=la.penalty(d,3);u=f-(q[:,:,None]*f).sum(1,keepdim=True)
    a=v[:,:,None]*(y[:,seq].double()-prior.double()[:,None,:])
    b=torch.linalg.solve(torch.diag(r)[None]+u.transpose(1,2)@(v[:,:,None]*u),u.transpose(1,2)@a)
    x=-.5*(d[:,:,None]-d[:,None,:]).square().sum(-1);k0=x*(36+x*(21+5*x))/12.
    p=k0@q[:,:,None];g=(k0-p-p.transpose(1,2)+(q[:,:,None]*p).sum(1,keepdim=True))/.035
    t=torch.linalg.solve(torch.eye(m,device='cuda',dtype=torch.float64)[None]+v[:,:,None]*g,a)
    s=t-q[:,:,None]*t.sum(1,keepdim=True)
    assert torch.all(s[v==0]==0.)
    z=s.clone()
    if v.sum()>0:
        i=int(torch.where(v[0]>0)[0][-1])
        z[:,i]=0.;z[:,i]=-z.sum(1)
    bb=(f/r).transpose(1,2)@z
    residual=Z.bound(b-bb)
    return bb,dict(kind=name,case=''.join(map(str,seq)),n=len(pos),bound=float(residual.max()),over=int((residual>1.e-5).sum()),
      centering=float((u.transpose(1,2)@q[:,:,None]).abs().max()),zero_sum=float(z.sum(1).abs().max()),
      max_coefficients=int((v[0]>0).sum().clamp_min(1))*3)
@torch.no_grad()
def main():
    eng.setup();k.precise();torch.set_num_threads(2);torch.manual_seed(510425)
    K.test()
    requirements=dict(code=DIGEST,kernel=sha(Path(K.__file__)),solver=sha(Path(opt.__file__)),seed=510425,three='FP32 actual 24 steps, all six orders',five='FP64 one ridge update, distinct orders, no videos or input images')
    if (tgt/'verified.json').exists():R.verify(tgt,requirements);return
    for m in (3,5):
        rows=[];seqs=list(permutations(range(3))) if m==3 else [tuple((i+j)%5 for i in range(5)) for j in range(5)]+[(4,3,2,1,0)]
        for data in synthetic(m):
            ref=None;local=[]
            for s in seqs:
                if m==3:
                    val,stats=triple(*data,s)
                    if ref is None:ref=val
                    test=Z.bound(val['coeff'].double()-ref['coeff'].double())+(val['color'].double()-ref['color'].double()).abs().amax(1)
                else:
                    val,stats=general(m,*data,list(s))
                    if ref is None:ref=val
                    test=Z.bound(val-ref)
                stats['vs_original_order']=float(test.max());local.append(stats);rows.append(stats)
            print('SYN',m,data[0],max(i['bound'] for i in local),sum(i['over'] for i in local),max(i['vs_original_order'] for i in local),flush=True)
        R.table(tgt/f'm{m}.csv',rows)
    R.seal(tgt,requirements,sorted(tgt.glob('*.csv')));R.verify(tgt,requirements)
    print('SYN_LOCK',sha(tgt/'verified.json'),flush=True)
if __name__=='__main__':main()
