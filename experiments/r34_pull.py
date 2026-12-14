"""34G. Pull measured axial corrections back through the ordered composite.
The participating surfels and the low-pass branch are fixed ONLY for this linearization.
"""
from .r34_step import *
from .r33_order import forward,coords,KERNEL
from .r33_refit import solve_chart
from .r34_joint import load_joint
from .r34_portion import check as algebra
FRAGMENT=KERNEL[KERNEL.index('    int j=index[k];'):KERNEL.index('    if(.86f*h<1.f/255.f)')]
PULL=PROGRAM+r"""
__device__ float piece(float t,float next,float lo,float hi){
  if(lo==hi)return t>.5f&&next<=.5f?1.f:0.f;
  return fmaxf(0.f,fminf(1.f-next,hi)-fmaxf(1.f-t,lo))/(hi-lo);
}
extern "C" __global__ void parts(const float *alpha,float *res,float lo,float hi,int n){
  int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=n)return;
  float t=1.f;
  for(int i=0;i<16;i++){
    float a=alpha[16*j+i];if(a<1.f/255.f)continue;float next=t*(1.f-a);
    if(next<.0001f)break;
    res[16*j+i]=piece(t,next,lo,hi);t=next;
  }
}
__device__ float dot3(const float* u,const float* v){return u[0]*v[0]+u[1]*v[1]+u[2]*v[2];}
extern "C" __global__ void pull(
 const int *where,const int *range,const int *index,const float *plane,const float *center,
 const float *opacity,const float *normal,const float *dirs,const float *axis,const float *rx,
 const float *target,const float *portion,float *H,float *B,float *stats,
 int w,int n,int nv,int view,int unit,float lo,float hi){
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=n)return;
 float goal=target[row];if(goal<=0.f)return;
 int xy=where[row],iy=xy/w,ix=xy-iy*w,tile=(iy/16)*((w+15)/16)+ix/16;
 int start=range[2*tile],stop=range[2*tile+1];
 float x=ix,y=iy,t=1.f,med=0.f;
 float *o=stats+10*row;
 for(int k=start;k<stop;k++){
"""+FRAGMENT+r"""
    float alpha=h*opacity[j];if(alpha<1.f/255.f)continue;
    float next=t*(1.f-alpha);if(next<.0001f)break;
    if(t>.5f)med=distance*1000.f;
    float a0=piece(t,next,lo,hi);t=next;if(a0==0.f)continue;
    float mass=a0*portion[row];o[0]+=mass;
    bool screen=r>l;
    float residual=goal-distance*1000.f;
    const float *N=normal+3*j,*U=dirs+3*j,*V=rx+3*row;
    float den=dot3(N,V);
    float J=screen?dot3(axis,U):dot3(N,U)/den;
    if((!screen&&fabsf(den)<.1f)||J<.25f||J>4.f||!isfinite(J)){o[4]+=mass;continue;}
    if(fabsf(residual)>12.f){o[5]+=mass;continue;}
    if(unit)J=1.f;
    float beta=mass*fminf(1.f,2.5f/fmaxf(.0001f,fabsf(residual)));
    atomicAdd(H+j,beta*J*J);
    atomicAdd(B+j,beta*J*residual);
    o[1]+=mass;o[2]+=(j/nv!=view?mass:0.f);o[3]+=(screen?mass:0.f);
    o[6]+=beta;o[7]+=mass*fabsf(residual);
 }
 o[8]=1.f-t;o[9]=t<=.5f?med:0.f;
}
"""
KEYS34G=['Chart','Peak','Mass','Band','Unit','Shift','Only','Multi']
def engine_pull(d):
    e=Device(d,PULL,('collect','pick','lines','solve','parts','pull'))
    import numpy as np
    from .r34_portion import intervals
    tests=dict(scalar=algebra(),basic=micro(e))
    rng=np.random.default_rng(34082)
    a=rng.uniform(0.,.859,(320,16)).astype('f4')
    a[::4]=a[::4]*.09;a[:2]=0.;a[1,0]=.5;a[::3,1::4]=.003
    err=0.;x=T(a)
    for lo,hi in [(.5,.5),(0.,1.),(.25,.75)]:
        y=torch.zeros_like(x)
        e('parts',len(a),x,y,lo,hi,len(a))
        ref=np.zeros_like(a)
        for i,row in enumerate(a):
            v=list(intervals(row.astype(float),lo,hi))
            ref[i,:len(v)]=v
        err=max(err,float(np.abs(arr(y)-ref).max()))
        assert err<2.e-6 and float(y.sum(1).max())<1.00001,err
    tests.update(projection_error=err,events=3*int(x.numel()))
    return e,tests
def dirs34(w):
    q=uvgrid(*w['z'].shape[-2:]);return torch.stack([q@torch.linalg.inv(T(k)).T@T(e)[:3,:3] for k,e in zip(w['K'],w['E'])])
def normal34(Q):
    a,b,c,d=Q.unbind(-1)
    v=torch.stack([2*(b*d+a*c),2*(c*d-a*b),1-2*(b*b+c*c)],1).contiguous()
    assert torch.max(torch.abs(v.norm(dim=1)-1))<.0001
    return v
def inject(n,e,w,M,target,dirs,normal,key,rows):
    _,h,b=target.shape
    mix=key=='Multi';configs=(1,3,-3) if mix else (1,)
    low,high={'Peak':(.5,.5),'Mass':(0.,1.)}.get(key,(.25,.75))
    D=torch.zeros_like(target);U=torch.zeros_like(D);portion=torch.ones_like(target[0])
    if mix:portion*=.5;portion[1::3,1::3]=1./3.
    conserve=torch.zeros_like(D)
    for i in range(3):
        for s in configs:
            H,W,sub,ds=coords(h,b,s)
            ray=sub(dirs[i]).reshape(-1,3).contiguous()
            pov=calibration(lattice(w['K'][i],ds),w['E'][i],H,W)
            g=query(pov,M)
            _,buf,ranges,index,geo=forward(pov,g)
            where=torch.arange(H*W,dtype=torch.int32,device='cuda').reshape(H,W)
            if s>0:where=where[s//2::s,s//2::s]
            where=where.flatten().contiguous()
            count=len(where);p=target.new_zeros((count,10))
            Y=sub(target[i]).flatten().contiguous();coeff=sub(portion).flatten().contiguous()
            axis=T(w['E'][i,:3,:3])[2].contiguous()
            e('pull',count,where,ranges,index,geo['plane'],geo['center'],g[4].flatten().contiguous(),
               normal,dirs.reshape(-1,3).contiguous(),axis,ray,Y,coeff,D,U,p,
               W,count,h*b,i,int(key=='Unit'),low,high)
            assert torch.isfinite(p).all() and torch.max(p[:,0]-coeff)<1.e-5
            assert (abs(p[:,0]-p[:,1]-p[:,4]-p[:,5])).max()<.00002
            qty=p[:,0].reshape(sub(target[i]).shape)
            if s<0:conserve[i,1::3,1::3]+=qty
            else:conserve[i]+=qty
            gt=(Y>0.);raw=buf[5].flatten()[where.long()]*1000.;a=buf[1].flatten()[where.long()]
            z=torch.where((a>=.5)&(raw>10.),raw,0.)
            bad=int((gt&((z-p[:,9]).abs()>.05)).sum())
            assert bad<=.001*int(gt.sum())+1,(bad,int(gt.sum()))
            metrics={k:float(v) for k,v in zip(('total','used','cross','screen','angle','range','robust','raw_l1'),p[:,:8].double().sum(0))}
            rows.append(dict(scan=n,arm=key,view=i,scale=s,active=int(gt.sum()),bad=bad,**metrics))
    assert conserve.max()<1.00002 and torch.isfinite(D).all() and torch.isfinite(U).all()
    return D,U
def motion34(n,w,a,key,diag,rhs,p,solver):
    direct=p['cycle_valid'].float();v=p['cycle']
    if key=='Shift':
        diag=diag.roll(336,2);rhs=rhs.roll(336,2)
    f=0. if key=='Chart' else (1. if key=='Only' else .5)
    d=(1.-f)*direct+f*diag
    r=(1.-f)*direct*v+f*rhs
    s=torch.where(d>0.,r/d.clamp_min(1.e-10),0.)
    v0=solve_chart(n,w,a,s,d,False,solver)
    return v0[0],dict(nonzero=int((d>0).sum()),maxdiag=float(d.max()),upper_diag=float(d.max()+.004+6.),
            nonlocal_support=int(((d>0)&(direct==0)).sum()),avg_shift=float(v0[0].abs().mean()))
@torch.no_grad()
def run_pull(n,tag,base,keys,lock):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    if saved34(n,tag,lock,keys):return
    d=out(n,tag);files={};states={}
    _,w,a,G,p,m,goals,counts=construct(n,base[3],None)
    _,M,_=load_joint(n,base[4],'recheck')
    assert digest(M['base'][:3])==digest(G[:3])
    views,hs=capture(n,w);assert hs==receipt(n,base[0])[1]['pixels']
    Y,mask=goals['combined']
    zs=T(a['z']);valid=p['cycle_valid']
    target=torch.where(valid,1000.*zs+p['cycle'],0.)
    dirs=dirs34(w);norm=normal34(G[1])
    delta=T(get(n,base[4],'jointly')['motion'])[0]
    rows=[];checks=[];trace=[];paint=[];source_rows=[];exp=[];observations=[];solver=[]
    e,tests=engine_pull(d)
    print('TEST',n,tests,flush=True)
    c0=T(w['rgb']).reshape(-1,3)/255.
    actions={};ident=dict(lock=lock,pixels=hs,code=io.sha(Path(__file__)),keys=keys)
    for key in keys:
        tk=time.monotonic()
        stamp=key+'-stage.json';path=d/stamp
        if path.exists():
            q=io.read(path);assert q['identity']==ident
            for k,h in q['outputs'].items():io.verified(d/k,h);files[k]=h
        else:
            obs=[];tr=[];pa=[];ch=[];so=[];ex=[];sl=[]
            mode='Band' if key in ['Shift','Only'] else key
            if mode=='Chart':
                D=torch.zeros_like(target);B=D.clone()
            elif mode in actions:D,B=actions[mode]
            else:
                D,B=inject(n,e,w,M,target,dirs,norm,mode,obs)
                if mode=='Band':actions[mode]=(D,B)
            v,info=motion34(n,w,a,key,D,B,p,sl)
            for u in sl:u['arm']=key
            err=abs(v-delta)
            if key=='Chart':assert float(err.max())<.0001,float(err.max())
            geo=build(w,zs+.001*v)
            if key=='Chart':assert digest(geo[:3])==receipt(n,base[4])[1]['states']['jointly']['position']
            print('GEOMETRY',n,key,info,int(valid.sum()),round(float(err.mean()),6),flush=True)
            t1=time.monotonic()
            rec,rate,pack,axis=fitbranch(n,key,d,files,e,w,views,geo,Y,mask,'fit',c0,tr,pa,ch,so,ex)
            if key=='Chart':
                x=get(n,base[4],'jointly')
                print('CONTROL',float((axis-T(x['axis'])).abs().max()),float(np.mean(np.abs(pack['z']-x['z']))),flush=True)
            rate.update(**info,geometry_s=t1-tk,mean_delta=float(err.mean()),max_delta=float(err.max()),
               over1=int((err>1).sum()),over2=int((err>2).sum()),geom=digest(geo[:3]),count=int(valid.sum()))
            archive(d,files,key+'-motion',shift=arr(v),diagonal=arr(D),rhs=arr(B))
            q=dict(identity=ident,rate=rate,state=rec,controls=obs,solver=sl,
                outputs={k:files[k] for k in [key+'.npz',key+'-motion.npz']},
                checks=ch,trace=tr,paint=pa,source=so,exp=ex)
            io.put(path,q)
        files[stamp]=io.sha(path);states[key]=q['state'];rows.append(q['rate']);checks+=q['checks']
        trace+=q['trace'];paint+=q['paint'];source_rows+=q['source'];exp+=q['exp']
        observations+=q['controls'];solver+=q['solver']
        emit34(d,rows,checks,trace,paint,source_rows,exp)
        if observations:table(d/'portions.csv',observations)
        table(d/'systems.csv',solver)
        print('PULL',n,key,q['rate']['actual'],round(q['rate']['psnr'],5),round(time.monotonic()-t,1),flush=True)
    close34(n,tag,d,files,lock,keys,states,tests,t,rows,__file__,parents=base,pixels=hs,counts=counts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',choices=KEYS34G,default=KEYS34G)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns) and len(set(a.arms))==len(a.arms)
    base=parents34(ns);lock={s:freeze(s,ns) for s in base}
    for n in a.scan:run_pull(n,a.out,base,a.arms,lock)