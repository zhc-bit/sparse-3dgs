"""43G4. Exact (real arithmetic) training-to-deployment map for K's centered,
two-scale, three-direction regularized SH3 update. No general arbitrary SH prior.
Fit and store without constructing a 15-column design, origin or coefficient tensor.
"""
from . import r43_linear as la,r43_fitter as opt,r46_dualcodec as Z
from .r46_dualcodec import torch,np,sh
import math
LAMBDA=.035
STEP=24
BLOCK=32768
def slices(n):
    for i in range(0,n,BLOCK):yield slice(i,min(i+BLOCK,n))
def kernel(d,v):
    # Unit-sphere dot minus one from squared distance, including very close views.
    d=torch.nn.functional.normalize(d.double(),dim=-1);v=v.double()
    h=v.sum(1,keepdim=True)
    q=v/h.where(h>0,torch.ones_like(h))
    u=-.5*(d[:,:,None,:]-d[:,None,:,:]).square().sum(-1)
    k=u*(36.+u*(21.+5.*u))/12.
    z=k@q.unsqueeze(-1)
    g=k-z-z.transpose(1,2)+(z*q[:,:,None]).sum(1,keepdim=True)
    g=torch.where((h>0)[:,:,None],g,0.)/LAMBDA
    return (g+g.transpose(1,2))*.5,z,q
def system(g,v):
    s=v.double().sqrt()
    eye=torch.eye(3,dtype=g.dtype,device=g.device)[None]
    p=eye+s[:,:,None]*g*s[:,None,:]
    j=la.inverse3(p)
    e=(j@p-eye).abs().amax()
    d=eye-(s[:,:,None]*j*s[:,None,:])@g
    h=g@d
    return (h+h.transpose(1,2))*.5,d,e
def prepare(d,v):
    assert d.shape==(len(v),3,3) and v.shape==(len(d),3) and len(v)
    assert (d.norm(dim=-1)-1).abs().max()<2.e-5 and v.min()>=0 and torch.isfinite(v).all()
    out=torch.empty_like(d);check=[]
    for sl in slices(len(d)):
        g,_,_=kernel(d[sl],v[sl]);h,_,e=system(g,v[sl])
        out[sl]=h.float();check.append(e)
    error=float(torch.stack(check).max())
    assert torch.isfinite(out).all() and error<1.e-6
    return dict(v=v,H=out),error
def support(v):
    # Zero and one direction admit no angular signal after centering.
    y=(v>0).to(torch.uint8)
    return torch.where(y.sum(1)>1,y[:,0]+2*y[:,1]+4*y[:,2],0).to(torch.uint8)
def pack(d,v,b,c,forecast):
    # Recompute small systems only in blocks for the last step. No retained D.
    code=support(v);beta=c.new_zeros((len(c),2,3));dc=torch.empty_like(c)
    errors=[]
    for sl in slices(len(d)):
        g,offset,q=kernel(d[sl],v[sl])
        h,A,e=system(g,v[sl]);a=A@b[sl].double()
        w=(a-q[:,:,None]*a.sum(1,keepdim=True))/LAMBDA
        invisible=v[sl]==0
        void=w.masked_fill(~invisible[...,None],0.).abs().max()
        w=w.masked_fill(invisible[...,None],0.)
        s=code[sl];out=beta[sl]
        stored=torch.zeros_like(w)
        for key in (3,5,6,7):
            m=s==key
            ids=Z.groups(3)[key];sub=list(ids[:-1])
            part=w[m][:,sub].float()
            out[m,:len(sub)]=part
            for j,i in enumerate(sub):stored[m,i]=part[:,j].double()
            stored[m,ids[-1]]=-part.double().sum(1)
        dc[sl]=(c[sl].double()-(stored*offset).sum(1)).float()
        dual=g@a
        drift=(dual-forecast[sl].double()).abs().max()
        residual=stored-w
        errors.append(torch.stack([e,void,drift,residual.abs().max(),a.abs().max()]))
    e,absent,drift,gap,big=map(float,torch.stack(errors).amax(0))
    assert torch.isfinite(dc).all() and torch.isfinite(beta).all()
    assert absent<1.e-5 and drift<.0005,(absent,drift)
    return dict(code=code,coef=beta,dc=dc),dict(inv=e,absent=absent,recovery_error=drift,delta=gap,max_a=big)
def store(file,x,centers,geometry):
    assert centers.shape==(3,3) and len(geometry)==64 and torch.isfinite(centers).all()
    code=x['code'];stat=Z.stats(code,3)
    assert stat['literal']==0
    file.write(Z.HEAD.pack(Z.MAGIC,3,0,3,len(code),Z.EPS,bytes.fromhex(geometry)))
    file.write(Z.fp(centers).tobytes());file.write(sh.numpy(code).tobytes());file.write(Z.fp(x['dc']).tobytes())
    for k in (3,5,6,7):
        z=x['coef'][code==k,:Z.size(k,3)]
        file.write(Z.fp(z).tobytes())
    assert file.tell()==stat['size']
    return stat
def metric(views,op,c0,c,f,b,v,t):
    scalar=LAMBDA*(c-c0).square().sum()
    reg=scalar.double().new_zeros(())
    if t:
        for sl in slices(len(c)):
            y=f[sl].double()
            reg+=((b[sl].double()-v[sl].double().unsqueeze(-1)*y)*y).sum()
    assert torch.isfinite(reg) and reg>=-1.e-5,float(reg)
    total=c.new_zeros(());deployed=c.new_zeros(());clip=c.new_zeros(())
    one=3.*views[0]['weight']*views[0]['y'].numel()*2
    rows=[]
    for j,i in enumerate(views):
        x=c+f[:,j%3];y=op(i,x,False)
        loss=(y-i['y']).square()
        total+=loss.sum()*i['weight'];clip+=((x<0)|(x>1)).sum()
        z=op(i,x.clamp(0.,1.),False)
        dif=(z-i['y']).square()
        deployed+=dif.sum()*i['weight']
        rows.append(dict(step=t,camera=(22,25,28)[j%3],size='full' if j<3 else 'std',
            mse=float(loss.mean()),deployed=float(dif.mean()),psnr=float(-10.*torch.log10(dif.mean().clamp_min(1.e-18))),
            saturated=float((z.amax(-1)>=254./255.).float().mean()),frac_clip=float(((x<0)|(x>1)).float().mean())))
    val=scalar+reg.float()
    obj=float((total+val)/one)
    assert math.isfinite(obj) and math.isfinite(float(deployed))
    return dict(step=t,obj=obj,mse=float(total/one),reg=float(val/one),deployed=float(deployed/one),
        angular_penalty=float(reg/one),frac_clip=float(clip/(6*c.numel())),shift=float((c-c0).abs().mean()),
        full=sum(r['psnr'] for r in rows[:3])/3,std=sum(r['psnr'] for r in rows[3:])/3),rows
@torch.no_grad()
def solve(S,c0,op):
    st=opt.now(c0);views,h,bar,adj=S;d,v=opt.source_mapping(S)
    arrays,inv=prepare(d,v)
    denom=(h+LAMBDA)[:,None]
    c=c0.clone();y=c.clone();oldf=c0.new_zeros(len(c0),3,3);extrap=oldf
    b=None;prep=opt.now(c0)-st;seconds=0.;check=0.;hist=[];sources=[];tick=opt.now(c0)
    for t in range(STEP+1):
        if t:
            g=LAMBDA*(y-c0);r=torch.zeros_like(extrap)
            for i,m in enumerate(views):
                x=y+extrap[:,i%3]
                dx=m['weight']*op(m,x,True);g+=dx;r[:,i%3]+=dx
            new=(y-g/denom).clamp(0.,1.)
            mu=(t-1)/(t+2.)
            y=new+mu*(new-c);c=new
            f,b=la.advance(arrays,extrap,r)
            extrap=f+mu*(f-oldf);oldf=f
        if t not in opt.PROBES and t!=STEP:continue
        now=opt.now(c0);seconds+=now-tick
        row,imgs=metric(views,op,c0,c,oldf,b,v,t)
        check+=opt.now(c0)-now
        row.update(prep=prep,iterate=seconds,probe=check,adj=adj,inv=inv)
        hist.append(row);sources+=imgs;tick=opt.now(c0)
    del arrays,extrap,r,g,dx,y
    result,diag=pack(d,v,b,c,oldf)
    end=opt.now(c0)
    diag.update(prep=prep,iterate=seconds,probe=check,pack=end-tick,total=end-st,
         step=STEP,angle=3,support=int((v>0).sum()),tiny=int(((h>0)&(h<1.e-12)).sum()))
    return result,hist,sources,diag
def test():
    import tempfile,os
    from unittest.mock import patch
    torch.manual_seed(434408)
    n=2048
    pos=torch.randn(n,3)*.2;pos[:,2]+=1.
    centers=torch.tensor([[.05,.2,0.],[.0,-.1,.1],[-.11,.0,.0]])
    d=Z.directions(pos,centers)
    v=.03+torch.rand(n,3)
    for j in range(3):v[torch.arange(n)&(1<<j)==0,j]=0.
    h=v.sum(1);bar=la.center(d,v)
    S=([dict(v=v[:,i%3]*.5,d=d[:,i%3],weight=.5,y=torch.rand(n,3),gate=v[:,i%3])
        for i in range(6)],h,bar,0.)
    def op(m,c,grad):
        return (c-m['y'])*m['gate'][:,None] if grad else (c-m['y'])*m['gate'][:,None].sqrt()+m['y']
    c=torch.rand(n,3);dense={}
    def callback(t,x,*rest):dense.update(sh.fold(x))
    a,_,_=opt.run('SH3',S,c,op,callback,steps=(24,))
    def stop(*a,**kw):raise RuntimeError('dense expansion')
    with patch.object(sh,'design',stop),patch.object(la,'recover',stop),patch.object(Z,'choose',stop):
        x,b,imgs,diag=solve(S,c,op)
        with tempfile.TemporaryFile(dir=os.environ['TMPDIR']) as f:
            cnt=store(f,x,centers,'1'*64)
    with tempfile.TemporaryFile(dir=os.environ['TMPDIR']) as f:
        assert cnt==store(f,x,centers,'1'*64)
        f.seek(0);q,p,r=Z.decode(f,pos,'1'*64)
    assert p==cnt and torch.equal(r,centers)
    assert [cnt[k] for k in ('flat','rank1','rank2','literal')]==[n//2,3*n//8,n//8,0]
    e=Z.bound(q['coeff'].double()-dense['coeff'].double())+(q['color']-dense['color']).abs().amax(1)
    assert e.max()<1.e-5 and max(abs(x['obj']-y['obj']) for x,y in zip(a,b))<1.e-6,(float(e.max()),diag)
    d=torch.nn.functional.normalize(torch.randn(n,3,3,dtype=torch.double),dim=-1)
    d[:20]=d[:20,:1].clone();d[20:50,2]=d[20:50,0]+1.e-10
    d[50:70,2]=-d[50:70,0];d=torch.nn.functional.normalize(d,dim=-1)
    v=v.double();v[:100,1]*=1.e-7;v[50:100,0]*=1.e4
    g,z,q=kernel(d,v);reg=la.penalty(d,3)
    B=sh.design(d,3);U=B-la.center(B,v)[:,None];goal=(U/reg)@U.transpose(1,2)
    active=v.sum(1)>0
    assert g[~active].abs().max()==0 and (g[active]-goal[active]).abs().max()<1.e-11
    R=torch.linalg.qr(torch.randn(3,3,dtype=torch.double))[0]
    delta=float((kernel(d@R,v)[0]-g).abs().max());assert delta<1.e-10
    j,dd,err=system(g,v);assert err<1.e-7
    print('KERNEL_UNIT',float(e.max()),delta,float(err),cnt)
if __name__=='__main__':test()
