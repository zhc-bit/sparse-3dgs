"""43G6-M. Direct N-source SH3 kernel iteration, 3 or 5 original Bonsai inputs.
The fixed geometry and cameras are the only state reused at fit time.
"""
from . import r44_mipshade as S0,r44_mipaxis as A,r44_mipcuda as C,r44_dualcodec as Z
from .r44_mipaxis import SC,N,sh,K,rec,torch,np,math,time,Q,Path,argparse
from . import r43_linear as la
from unittest.mock import patch
from contextlib import ExitStack
def timestamp():torch.cuda.synchronize();return time.monotonic()
def mapping(S):
    v,h,_,adj=S
    assert len(v)==2*N and adj<1.e-6
    assert all(torch.equal(m['d'],v[j%N]['d']) for j,m in enumerate(v))
    d=torch.stack([i['d'] for i in v[:N]],1)
    w=torch.stack([i['v'] for i in v],1)
    assert torch.isfinite(w).all() and w.min()>=0
    return d,w[:,:N]+w[:,N:]
def op(v,x,grad):
    p=S0.set_rgb(v['op'],x)
    if grad:return S0.adjoint(v['cam'],p,v['y'])[1]
    return S0.render(v['cam'],*p)['rgb']
def forbidden(*arg,**kw):
    raise AssertionError('dense path')
def setup():
    Q.M.configure();S0.precise();Q.k.reset39();torch.cuda.reset_peak_memory_stats()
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
    eye=torch.eye(N,dtype=g.dtype,device=g.device)[None]
    p=eye+s[:,:,None]*g*s[:,None,:]
    j,info=torch.linalg.inv_ex(p,check_errors=False)
    assert not info.any()
    e=(j@p-eye).abs().amax()
    d=eye-(s[:,:,None]*j*s[:,None,:])@g
    h=g@d
    return (h+h.transpose(1,2))*.5,d,e
def prepare(d,v):
    assert d.shape==(len(v),N,3) and v.shape==(len(d),N) and len(v)
    assert (d.norm(dim=-1)-1).abs().max()<2.e-5 and v.min()>=0 and torch.isfinite(v).all()
    out=v.new_empty((len(v),N,N));check=[]
    for sl in slices(len(d)):
        g,_,_=kernel(d[sl],v[sl]);h,_,e=system(g,v[sl])
        out[sl]=h.float();check.append(e)
    error=float(torch.stack(check).max())
    assert torch.isfinite(out).all() and error<1.e-6
    return dict(v=v,H=out),error
def support(v):
    active=v>0
    bits=torch.arange(N,device=v.device,dtype=torch.long)
    q=(active.long()*(1<<bits)).sum(1)
    return torch.where(active.sum(1)>1,q,0).to(torch.uint8)
def pack(d,v,b,c,forecast):
    # Recompute small systems only in blocks for the last step. No retained D.
    code=support(v);beta=c.new_zeros((len(c),N-1,3));dc=torch.empty_like(c)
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
        # Sort the visible source ids, omit the last coefficient by the zero-sum condition.
        val=v[sl]>0
        rank=torch.cumsum(val.long(),dim=1);count=rank[:,-1]
        keep=val&(rank<count[:,None])
        for j in range(N-1):
            # At most one nonzero entry per record at each rank.
            take=keep&(rank==j+1)
            out[:,j]=(w*take[:,:,None]).sum(1).float()
            stored+=take[:,:,None]*out[:,j:j+1].double()
        last=val&(rank==count[:,None])
        stored-=last[:,:,None]*stored.sum(1,keepdim=True)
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
    assert centers.shape==(N,3) and len(geometry)==64 and torch.isfinite(centers).all()
    code=x['code'];stat=Z.stats(code,N)
    assert stat['literal']==0
    file.write(Z.HEAD.pack(Z.MAGIC,N,0,3,len(code),Z.EPS,bytes.fromhex(geometry)))
    file.write(Z.fp(centers).tobytes());file.write(sh.numpy(code).tobytes());file.write(Z.fp(x['dc']).tobytes())
    for k in Z.groups(N):
        if k in (0,255):continue
        z=x['coef'][code==k,:Z.size(k,N)]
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
    one=N*views[0]['weight']*views[0]['y'].numel()*2
    rows=[]
    for j,i in enumerate(views):
        x=c+f[:,j%N];y=op(i,x,False)
        loss=(y-i['y']).square()
        total+=loss.sum()*i['weight'];clip+=((x<0)|(x>1)).sum()
        z=op(i,x.clamp(0.,1.),False)
        dif=(z-i['y']).square()
        deployed+=dif.sum()*i['weight']
        rows.append(dict(step=t,camera=j%N,size='full' if j<N else 'std',
            mse=float(loss.mean()),deployed=float(dif.mean()),psnr=float(-10.*torch.log10(dif.mean().clamp_min(1.e-18))),
            saturated=float((z.amax(-1)>=254./255.).float().mean()),frac_clip=float(((x<0)|(x>1)).float().mean())))
    val=scalar+reg.float()
    obj=float((total+val)/one)
    assert math.isfinite(obj) and math.isfinite(float(deployed))
    return dict(step=t,obj=obj,mse=float(total/one),reg=float(val/one),deployed=float(deployed/one),
        angular_penalty=float(reg/one),frac_clip=float(clip/(2*N*c.numel())),shift=float((c-c0).abs().mean()),
        full=sum(r['psnr'] for r in rows[:N])/N,std=sum(r['psnr'] for r in rows[N:])/N),rows
@torch.no_grad()
def solve(S,c0,op):
    st=timestamp();views,h,bar,adj=S;d,v=mapping(S)
    arrays,inv=prepare(d,v)
    denom=(h+LAMBDA)[:,None]
    c=c0.clone();y=c.clone();oldf=c0.new_zeros(len(c0),N,3);extrap=oldf
    b=None;prep=timestamp()-st;seconds=0.;check=0.;hist=[];sources=[];tick=timestamp()
    for t in range(STEP+1):
        if t:
            g=LAMBDA*(y-c0);r=torch.zeros_like(extrap)
            for i,m in enumerate(views):
                x=y+extrap[:,i%N]
                dx=m['weight']*op(m,x,True);g+=dx;r[:,i%N]+=dx
            new=(y-g/denom).clamp(0.,1.)
            mu=(t-1)/(t+2.)
            y=new+mu*(new-c);c=new
            f,b=la.advance(arrays,extrap,r)
            extrap=f+mu*(f-oldf);oldf=f
        if t not in S0.STEPS and t!=STEP:continue
        now=timestamp();seconds+=now-tick
        row,imgs=metric(views,op,c0,c,oldf,b,v,t)
        check+=timestamp()-now
        row.update(prep=prep,iterate=seconds,probe=check,adj=adj,inv=inv)
        hist.append(row);sources+=imgs;tick=timestamp()
        print("MIP_KERN_STEP",N,t,row["obj"],round(row["iterate"],4),flush=True)
    del arrays,extrap,r,g,dx,y
    result,diag=pack(d,v,b,c,oldf)
    end=timestamp()
    diag.update(prep=prep,iterate=seconds,probe=check,pack=end-tick,total=end-st,
         step=STEP,angle=3,support=int((v>0).sum()),tiny=int(((h>0)&(h<1.e-12)).sum()))
    return result,hist,sources,diag

def preset(t):
    assert N in (3,5) and SC=='bonsai'
    return dict(input=N,scene=SC,pin=K['pin'],tag=t,lam=LAMBDA,degree=3,step=STEP,
               code={Path(x).name:rec.sha(Path(x)) for x in (__file__,S0.__file__,Q.__file__,Z.__file__,la.__file__,A.__file__,C.__file__)})
@torch.no_grad()
def run(t):
    setup();d=A.location(t);st=timestamp()
    m,w,views,geom,c0,h,meta=S0.load(SC,K['pin'],'front1' if N==5 else 'front2','geo1')
    assert len(c0)==N*448*672 and set(geom)==set(sh.GEOMETRY)
    g=sh.geo_digest(geom)
    req=dict(**preset(t),source=meta,parent=h,geometry=g)
    if (d/'verified.json').exists():
        rec.verify(d,req);print('MIP_KERN_LOCK',N,rec.sha(d/'verified.json'));return
    rec.put(d/'request.json',req)
    with ExitStack() as u:
        for mod,key in [(sh,'design'),(sh,'fold'),(sh,'read'),(S0,'fit'),(S0,'conditioning'),
                        (la,'recover'),(Z,'choose'),(Z,'decode')]:
            u.enter_context(patch.object(mod,key,forbidden))
        S=S0.prepare_light(views,m,'both')
        cams=torch.stack([i['cam'].raster_settings.campos for i in S[0][:N]]).contiguous()
        src=Z.directions(geom['xyz'],cams)
        assert all(torch.equal(i['d'],src[:,j%N]) for j,i in enumerate(S[0]))
        del src
        before=timestamp();torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        P,H,Y,diag=solve(S,c0,op)
        assert [x['step'] for x in H]==list(S0.STEPS) and len(Y)==2*N*len(H)
        assert diag['angle']==3 and diag['step']==24
        with rec.produce(d/'angles.bin') as f:s=store(f,P,cams,g)
        end=timestamp();inc=torch.cuda.max_memory_allocated()-base
        assert s['literal']==0 and s['size']==(d/'angles.bin').stat().st_size
        with rec.produce(d/'geometry.npz') as f:np.savez(f,**{k:sh.numpy(geom[k]) for k in sh.GEOMETRY})
        rec.table(d/'trace.csv',H);rec.table(d/'source.csv',Y)
        files=[d/v for v in ['request.json','angles.bin','geometry.npz','trace.csv','source.csv']]
        spec=dict(format='KDIFF03',order=3,views=N,geometry=g,count=len(c0),sizes=s,
                  files={k.name:rec.sha(k) for k in files if k.suffix in ('.npz','.bin')})
        rec.put(d/'field.json',spec);files.append(d/'field.json')
        size=sum((d/k).stat().st_size for k in ('field.json','angles.bin','geometry.npz'))
        rec.seal(d,req,files,stats=s,diag=diag,length=size,peak=torch.cuda.max_memory_allocated(),
            iteration_extra=inc,seconds=end-before,load=before-st)
    rec.verify(d,req)
    print('MIP_KERN_LOCK',N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='compact1')
    assert __debug__;run(p.parse_args().tag)
