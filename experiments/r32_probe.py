"""32C1. Counterfactual matching at fixed known cameras.
All probes refer to the same real target photograph. The rectified image is
not a supervision label. Carry the actual coordinate maps back to the target.
"""
from .r32_fit import *
from .r27_match import getnet,transform,warp,solve,inside,tests,SHA,MODEL
from itertools import permutations
PROBES=dict(direct=None,plane='median',zero=0,minus=-3,plus=3,left=-9,right=9,down=-3j,up=3j,again=0)
def axis(P,z):
    center,dc=warp(P,z);D,t=P
    vec=D[...,:2]*t[2]-D[...,2:]*t[:2]
    norm=vec.norm(dim=-1,keepdim=True).clamp_min(1.e-7)
    unit=vec/norm
    orth=torch.stack([-unit[...,1],unit[...,0]],-1)
    return center,unit,orth,dc
def recover(P,z0,disp):
    # Exact conversion of signed image displacement to camera Z, including projective denominator.
    D,t=P;center,unit,orth,dc=axis(P,z0)
    norm=(D[...,:2]*t[2]-D[...,2:]*t[:2]).norm(dim=-1)
    den=norm-disp*dc*D[...,2]
    step=disp*dc.square()/den.clamp_min(1.e-6)
    val=z0+step
    good=(dc>.01)&(den>.05*norm)&(norm>1.e-5)&(val>.1)&(val<3.)
    return val,good
def coords(P,z,mode):
    if mode is None:return uvgrid(*z.shape)[...,:2].contiguous()
    if mode=='median':return warp(P,torch.ones_like(z)*z.median())[0]
    q,t,l,dc=axis(P,z)
    return q+t*float(mode.real)+l*float(mode.imag)
def check32(P,z):
    center,unit,orth,dc=axis(P,z)
    mask=(dc>.1)&(dc<3.)&(z>.2)&(z<2.)
    errors=[]
    for dz in (-.017,.017):
        q,d1=warp(P,z+dz);diff=q-center
        val,ok=recover(P,z,(diff*unit).sum(-1))
        pick=mask&ok&(d1>.1);assert pick.sum()>100
        err=abs(val-(z+dz))[pick]
        assert torch.quantile(err,.999)<.00008 and abs((diff*orth).sum(-1))[pick].median()<.0005
        assert (((diff*unit).sum(-1)*dz)[pick]>0).float().mean()>.999
        errors.append(float(1000*err.max()))
    # Known physical correspondence is invariant, pure conditioning follows the applied shift.
    a=T([-9.,-3.,0.,3.,9.])
    for r in (0.,.25,.8,1.):
        y=(1.-r)*2.3+r*a;lam=(y[3]-y[1])/6
        assert abs(float(lam)-r)<1.e-5 and (y[2]+lam*a-y).abs().max()<1.e-5
        if r!=1:assert abs(float(y[2]/(1-lam))-2.3)<1.e-5
    return errors
def readwarp(net,a,b,grid,uv):
    h,w=b.shape[:2];valid=inside(grid,h,w,0)
    target=torch.where(valid[...,None],sample(b,grid),.5)
    prep=lambda u:((u*2-1).permute(2,0,1)[None].contiguous())
    flow=net(prep(a),prep(target),num_flow_updates=12)[-1][0].permute(1,2,0)
    assert torch.isfinite(flow).all()
    u=uv+flow;q=sample(grid,u);assert torch.isfinite(q).all()
    support=sample(valid.float(),u)>.9999
    mask=support&inside(u,h,w)&inside(q,h,w)&inside(uv,h,w)
    return q,mask
def raw32(n,src,key):
    a=get(n,src,key);assert tuple(a['ids'])==SOURCES
    return T(a['K']),T(a['E']),T(a['z']),T(a['rgb'])/255.
def order32(i,j):return f'pair_{i}_{j}'
def geometry32(k,e,i,j,z):return transform(k[i],e[i],k[j],e[j],*z.shape[-2:])
@torch.no_grad()
def trace32(n,src,stage,net,test,initial):
    t=time.monotonic();d=out(n,stage);files={};rows=[]
    k,e,z,X=raw32(n,src,initial);h,w=z.shape[-2:];xy=uvgrid(h,w)[...,:2]
    ref=receipt(n,src)[2];torch.cuda.reset_peak_memory_stats()
    ctx=dict(scan=n,src=src,source=ref,initial=initial,model=SHA,code=io.sha(Path(__file__)))
    for i,j in permutations(range(3),2):
        f=order32(i,j);done=d/(f+'.json');name=f+'.npz'
        if done.exists():
            rec=io.read(done);assert rec['ctx']==ctx
            io.verified(d/name,rec['sha']);files[name]=rec['sha'];files[done.name]=io.sha(done)
            rows.extend(rec['rows']);continue
        P=geometry32(k,e,i,j,z);errors=check32(P,z[i])
        center,tangent,normal,dep=axis(P,z[i]);bank={};reports=[]
        for key,m in PROBES.items():
            torch.cuda.synchronize();t1=time.monotonic()
            grid=coords(P,z[i],m);q,valid=readwarp(net,X[i],X[j],grid,xy)
            if key=='direct':
                assert abs(sample(X[j],grid)-X[j]).max()<.0003
            if key=='again':
                dx=abs(q-T(bank['zero_q'])).max();assert dx<.001,(i,j,dx)
            val,err,sense,possible=solve(P,q)
            ok=valid&possible&(err<=.75)
            vec=q-center;y=(vec*tangent).sum(-1)
            true,good=recover(P,z[i],y)
            align=ok&good&(dep>.1)
            reproj=warp(P,true)[0];pred=center+tangent*y[...,None]
            # Empty support is a measurement, never manufacture a match.
            count=int(align.sum());readable=count>100
            if count:assert (reproj-pred).norm(dim=-1)[align].median()<.001
            med=lambda r:float(r[align].median()) if readable else None
            torch.cuda.synchronize()
            row=dict(scan=n,i=i,j=j,key=key,N=h*w,valid=int(valid.sum()),ok=int(ok.sum()),aligned=count,readable=int(readable),med=med(y),mag=med(abs(y)),
                epi=med(err),median_z=med(true),sens=med(sense),seconds=time.monotonic()-t1,
                max_mm=max(errors),repeat=float(dx) if key=='again' else 0.)
            reports.append(row);bank[key+'_q']=arr(q);bank[key+'_m']=arr(valid&readable)
        archive(d,files,f,**bank)
        io.put(done,dict(ctx=ctx,sha=files[name],rows=reports));files[done.name]=io.sha(done)
        rows.extend(reports);table(d/'probes.csv',rows)
        print('PROBE',n,i,j,[round(x['med'],2) if x['med'] is not None else 'EMPTY' for x in reports],round(time.monotonic()-t,2),flush=True)
    table(d/'probes.csv',rows);assert len(rows)==6*len(PROBES)
    finish(n,stage,d,files,__file__,inputs=src,source=ref,model=SHA,init=initial,test=test,
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--init',default='full_std',choices=['full_std','full_native','full_hi'])
    args=p.parse_args();precise();net=getnet();test=tests(net)
    for n in args.scan:trace32(n,args.src,args.out,net,test,args.init)
