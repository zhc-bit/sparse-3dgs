"""CPU integration tests with a known sparse nonnegative image formation operator.
Checks the six-view adjoint, all seven trajectories, checkpoint selection,
identity of centered SH1 and the primal implementation and a dense full-image
solution. No scan input, evaluation masks or renderer required.
"""
import json
import torch
from torch.nn.functional import normalize
from . import r43_points as sh,r43_linear as la,r43_fitter as fit

def fixture(typ):
    torch.manual_seed(43431)
    n=23
    c=.48+torch.rand(n,3,dtype=typ)*.03
    xyz=normalize(torch.randn(n,3,3,dtype=typ),dim=-1)
    xyz[0,1]=xyz[0,0];xyz[1,2]=xyz[1,1]
    bright=torch.randn(n,3,3,dtype=typ)*.017
    obs=[];h=torch.zeros(n,dtype=typ);mean=torch.zeros_like(c)
    for j in range(6):
        edge=13 if j<3 else 9
        ids=torch.randint(0,n-1,(edge*edge,3))
        iid=torch.arange(edge*edge)
        W=torch.zeros(edge*edge,n,dtype=typ)
        for k,x in enumerate([.53,.24,.13]):
            W[iid,ids[:,k]]+=x
        w=81./(2*len(W));d=xyz[:,j%3];v=W.sum(0)*w
        truth=(W@(c+(d[:,:,None]*bright).sum(1))).reshape(edge,edge,3)
        h+=v;mean+=v[:,None]*d
        obs.append(dict(d=d,v=v,W=W,y=truth,weight=w))
    return c,(obs,h,mean/h[:,None].clamp_min(1.e-12),0.)
def op(v,x,adj):
    y=v['W']@x
    if adj:return v['W'].T@(y-v['y'].reshape(-1,3))
    return y.reshape_as(v['y'])
def prior(views,h,bar,lam,center):
    P=torch.eye(3,dtype=h.dtype)*lam
    for v in views:
        x=v['d']-bar
        P=P+(x*v['v'][:,None])[:,:,None]*x[:,None,:]
    return bar,torch.linalg.inv(P.double()).to(h),0.
def reference(c,S,L,lam):
    views,h,bar,adj=S
    d,v=fit.source_mapping(S)
    B=sh.design(d,L);bar=la.center(B,v)
    if L:bar[:,:3]=S[2]
    stack=[];rhs=[]
    for j,q in enumerate(views):
        W=q['W'];r=q['weight']**.5
        basis=torch.cat([torch.ones_like(h[:,None]),B[:,j%3]-bar],dim=1)
        A=(W[:,:,None]*basis[None]).flatten(1)
        stack.append(r*A);rhs.append(r*(q['y'].reshape(-1,3)-W@c))
    z=torch.cat(stack);target=torch.cat(rhs)
    reg=torch.cat([c.new_tensor([.035]),la.penalty(c,L,lam)]).repeat(len(c))
    x=torch.linalg.solve(z.T@z+reg.diag(),z.T@target)
    params=x.reshape(len(c),-1,3)
    recon=fit.basis(c+params[:,0],params[:,1:],bar)
    assert (recon['color']>0).all() and (recon['color']<1).all()
    opt=((z@x-target).square().sum()+(x.square()*reg[:,None]).sum())/(3*3*81)
    return recon,float(opt)

def run():
    torch.set_num_threads(1)
    c,S=fixture(torch.float64);rows={};sol={}
    for arm,(l,lam) in fit.ARMS.items():
        keep={}
        def save(t,a,b,r,m,d):
            keep[t]={k:v.clone() for k,v in a.items()}
            assert r['selected'] in (*fit.PROBES,t)
        hist,src,info=fit.run(arm,S,c,op,save,prior)
        assert tuple(keep)==fit.STEPS and len(src)==6*len(hist)
        ref,opt=reference(c,S,l,lam)
        for r in hist:
            if r['step'] in fit.STEPS:
                best=min([p for p in hist if p['step'] in (*fit.PROBES,r['step'])],key=lambda q:q['obj'])
                assert best['step']==r['selected']
        obj=hist[-1]['obj']
        gap=max(float((keep[384][k]-ref[k]).abs().max()) if ref[k].numel() else 0. for k in sh.COLOR)
        rows[arm]=dict(objective=obj,absolute=abs(obj-opt),coefficient=gap,effective=info['local_eff'])
        assert abs(obj-opt)<1.e-11 and gap<.00015,(arm,rows[arm])
        sol[arm]=keep
    delta=max(float((sol['Legacy'][t][k]-sol['SH1'][t][k]).abs().max()) for t in fit.STEPS for k in sh.COLOR)
    assert delta<1.e-10,delta
    c,s=fixture(torch.float32);aux={}
    for a in fit.ARMS:
        history,sources,diag=fit.run(a,s,c,op,lambda t,u,b,r,m,d:aux.update({(a,t):u}),prior)
        assert all(r['recovery_error']<1.e-5 for r in history)
    diff=max(float((aux['Legacy',t][k]-aux['SH1',t][k]).abs().max()) for t in fit.STEPS for k in sh.COLOR)
    assert diff<1.e-5,diff
    print(json.dumps(dict(direct=rows,primal_gap=delta,primal_float_gap=diff),sort_keys=True))
if __name__=='__main__':run()
