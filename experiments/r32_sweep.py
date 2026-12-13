"""32E1. Reachability of other measured rays over a moving surfel's depth interval.
Depth and displacement use millimetres. The physical support test is exact for the fixed
tangent disk. The screen filter test is a conservative octagon. Neither proves alpha sorting.
"""
from .r32_motion import *
import ctypes as ct
from . import r6_dtu_nvrtc as compile32

KERNEL=r"""
// Ray / swept tangent constraints. World units converted to millimetres before entry.
struct Span {
 double l,h;
 __device__ void cut(double a,double b) { // a + b*d <= 0
    if(b>0.)h=fmin(h,-a/b);else if(b<0.)l=fmax(l,-a/b);
    else if(a>0.){l=1.;h=-1.;}
 }
 __device__ void band(double x,double v,double r,double dr){
    cut(x-r,v-dr);cut(-x-r,-v-dr);
 }
 __device__ void block(Span hazard) { // retain origin-connected interval
    if(hazard.l>hazard.h)return;
    if(hazard.l>0.)h=fmin(h,fmax(0.,hazard.l-0.0001));
    else if(hazard.h<0.)l=fmax(l,fmin(0.,hazard.h+0.0001));
    else{l=0.;h=0.;}
 }
 __device__ void keep(Span feasible){
    l=fmax(l,fmin(feasible.l,0.));h=fmin(h,fmax(feasible.h,0.));
 }
};
__device__ Span bounds(double l,double h){Span s={l,h};return s;}
__device__ Span disk(double x,double y,double a,double b,double r2) {
 // x+a*d, y+b*d inside disk. Cross product discriminant avoids large b^2-4ac.
 const double A=a*a+b*b, D=x*a+y*b, E=x*b-y*a;
 if(A<1.e-28){if(x*x+y*y<=r2+1.e-9)return bounds(-25.,25.);return bounds(1.,-1.);}
 double g=r2*A-E*E;
 if(g < -1.e-12*A)return bounds(1.,-1.);
 double s=sqrt(fmax(0.,g));
 return bounds((-D-s)/A,(-D+s)/A);
}
__device__ double radius(double x,double dx,double z,double dz,double u,double v,
        double uz,double vz,double l,double h,double zmin,double extent,double f,double r,double &mn,double &mx){
 double left=(x+l*dx)/(z+l*dz),right=(x+h*dx)/(z+h*dz);
 mn=fmin(left,right);mx=fmax(left,right);
 double tu=fmax(fabs(u-uz*mn),fabs(u-uz*mx)),tv=fmax(fabs(v-vz*mn),fabs(v-vz*mx));
 const double g=sqrt(tu*tu+tv*tv);
 double plane=g*r/(zmin-r*extent);
 double screen=f+9.*g*extent/(zmin*zmin-9.*extent*extent);
 return fmax(plane,screen)+1.e-6;
}
extern "C" __global__ void sweep(const double *input,const double *anchor,double *out,
 int n,int w,int h,double r2,double strong2,double margin,int exhaustive){
 const int idx=blockIdx.x*blockDim.x+threadIdx.x;
 if(idx>=n)return;
 const double *p=input+idx*14;double *o=out+idx*13;
 double x=p[0],y=p[1],z=p[2],a=p[3],b=p[4],c=p[5];
 double ux=p[6],uy=p[7],uz=p[8],vx=p[9],vy=p[10],vz=p[11];
 double l=p[12],r=p[13],zmin=z+fmin(l*c,r*c),extent=sqrt(uz*uz+vz*vz),srad=sqrt(.5*r2);
 Span physical={l,r},lowpass={l,r},retain={l,r},heavy={l,r};
 int seen=0,pairs=0,deg=0,prior=0,strong=0;
 if(zmin<=200.+3.*extent){ // Outside the documented safe projection regime
    for(int j=0;j<13;j++)o[j]=0.;o[10]=-1.;return;
 }
 double xmin,xmax,ymin,ymax;
 double rx=radius(x,a,z,c,ux,vx,uz,vz,l,r,zmin,extent,srad,sqrt(r2),xmin,xmax);
 double ry=radius(y,b,z,c,uy,vy,uz,vz,l,r,zmin,extent,srad,sqrt(r2),ymin,ymax);
 int i0=exhaustive?0:max(0,(int)ceil(xmin-rx)),i1=exhaustive?w-1:min(w-1,(int)floor(xmax+rx));
 int j0=exhaustive?0:max(0,(int)ceil(ymin-ry)),j1=exhaustive?h-1:min(h-1,(int)floor(ymax+ry));
 for(int j=j0;j<=j1;j++)for(int i=i0;i<=i1;i++){
    double Y=anchor[j*w+i];if(Y<=0.)continue;seen++;
    double U=ux-i*uz,V=vx-i*vz,P=uy-j*uz,Q=vy-j*vz;
    double X=x-i*z,W=y-j*z,A=a-i*c,B=b-j*c;
    const double cu=9.*(U*uz+V*vz),cv=9.*(P*uz+Q*vz);
    double den=z*z-9.*extent*extent;
    double su=(z*X-cu)/den,sv=(z*W-cv)/den;
    bool has=su*su+sv*sv<=.5*r2+1.e-11;
    // Conservative circumscribed octagon for actual filtered conic center.
    Span filter={l,r};
    filter.band(X,A,srad*z+fabs(cu)/zmin,srad*c);
    filter.band(W,B,srad*z+fabs(cv)/zmin,srad*c);
    const double rt=sqrt(r2);
    filter.band(X+W,A+B,rt*z+fabs(cu+cv)/zmin,rt*c);
    filter.band(X-W,A-B,rt*z+fabs(cu-cv)/zmin,rt*c);
    double target=Y-margin;
    filter.cut(z-(has?fmin(target,z-.05):target),c);
    lowpass.block(filter);
    double determinant=U*Q-V*P;
    if(fabs(determinant)<1.e-11){
        deg++;physical=bounds(0.,0.);continue;
    }
    const double m=(V*W-Q*X)/determinant,n0=(P*X-U*W)/determinant;
    const double dm=(V*B-Q*A)/determinant,dn=(P*A-U*B)/determinant;
    Span region=disk(m,n0,dm,dn,r2);
    if(region.l>region.h||region.l>r||region.h<l)continue;
    pairs++;
    double t=z+uz*m+vz*n0,dt=c+uz*dm+vz*dn;
    bool active=m*m+n0*n0<=r2+1.e-11;
    prior+=active&&t<target;
    Span bad=region;
    bad.cut(t-(active?fmin(target,t-.05):target),dt);
    physical.block(bad);
    // High-opacity physical anchors can be kept inside a wider supported disk.
    if(m*m+n0*n0<=strong2 && fabs(t-Y)<=margin){
        strong++;
        Span allowed=region;
        allowed.band(t-Y,dt,margin,0.);
        retain.keep(allowed);
        Span stable=disk(m,n0,dm,dn,strong2);
        stable.band(t-Y,dt,margin,0.);
        heavy.keep(stable);
    }
 }
 o[0]=physical.l;o[1]=physical.h;o[2]=lowpass.l;o[3]=lowpass.h;
 o[4]=retain.l;o[5]=retain.h;o[6]=heavy.l;o[7]=heavy.h;
 o[8]=seen;o[9]=pairs;o[10]=deg;o[11]=prior;o[12]=strong;
}
"""

class Sweep:
    def __init__(self,work):
        torch.cuda.init();torch.empty(1,device='cuda')
        self.driver=ct.CDLL('libcuda.so.1')
        self.module=ct.c_void_p();self.fn=ct.c_void_p()
        with patch.object(compile32.gpu,'KERNEL',KERNEL):
            code,self.hash=compile32.ptx(work/'ptx',torch)
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(code)))
        self.check(self.driver.cuModuleGetFunction(ct.byref(self.fn),self.module,b'sweep'))
    def check(self,code):return compile32.gpu.Nearest.check(self,code)
    def __call__(self,pixels,truth,r2,strong,margin,full=False):
        h,w=truth.shape;assert pixels.shape[1]==14 and w>0 and h>0
        a=pixels.contiguous().double();m=truth.contiguous().double()
        out=a.new_empty((len(a),13))
        vals=[ct.c_void_p(v.data_ptr()) for v in (a,m,out)]
        vals.extend([ct.c_int(len(a)),ct.c_int(w),ct.c_int(h),
            ct.c_double(r2),ct.c_double(strong),ct.c_double(margin),ct.c_int(int(full))])
        params=(ct.c_void_p*len(vals))(*[ct.addressof(v) for v in vals])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.fn,(len(a)+127)//128,1,1,128,1,1,0,stream,params,None))
        return out

def axes32(q,s):
    w,x,y,z=q.double().unbind(-1)
    # quaternion is wxyz, axes are columns of Q
    u=torch.stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)],-1)
    v=torch.stack([2*(x*y-w*z),1-2*(x*x+z*z),2*(y*z+w*x)],-1)
    return u*s[:,0:1]*1000.,v*s[:,1:2]*1000.

def project32(w,x,G,i,j,low,high):
    X,Q,S,_,_=tuple(v.chunk(3)[i] for v in G)
    e=T(w['E'][j]).double();k=T(w['K'][j]).double()
    other=T(w['E'][i]).double()
    C=-other[:3,3]@other[:3,:3]
    velo=(X.double()-C)/x[i].reshape(-1,1).double()
    u,v=axes32(Q,S.double())
    P=(k@e[:3,:3]).T
    centers=1000.*(X.double()@P+e[:3,3]@k.T)
    return torch.cat((centers,velo@P,u@P,v@P,low[i].reshape(-1,1),high[i].reshape(-1,1)),dim=-1)

def opacity(alpha=.1):
    assert 1./255<=alpha<=.5
    return (2.*np.log(.86/alpha),2.*np.log(.86/.5),2.5)
def pairlimit(x):
    return x[:,0:8].reshape(-1,4,2)

@torch.no_grad()
def independent(engine):
    # Moving, oblique disks on a small detector. Independent direct solves on a dense timeline.
    torch.manual_seed(32011)
    n=196;h=13;w=17
    def rnd(*dims):return torch.rand(*dims,device='cuda',dtype=torch.float64)
    k=torch.tensor([[670.,0.,8.],[0.,680.,6.],[0.,0.,1.]],device='cuda',dtype=torch.float64)
    Y=(604.+(rnd(h,w)-.5)*12.)*(rnd(h,w)>.28)
    Z=594.+rnd(n,1)*20.
    C=torch.cat([(rnd(n,1)-.5)*24.,(rnd(n,1)-.5)*22.,Z],1)
    V=torch.cat([(rnd(n,2)-.5)*.85,.77+rnd(n,1)*.39],1)
    q=F.normalize(rnd(n,4)-.5,dim=-1)
    S=(.35+rnd(n,2)*1.55)/1000.
    U,W=axes32(q,S)
    x=torch.cat([C@k.T,V@k.T,U@k.T,W@k.T,-24.*rnd(n,1),24.*rnd(n,1)],dim=1)
    a=engine(x,Y,*opacity());b=engine(x,Y,*opacity(),True)
    torch.testing.assert_close(a[:,:8],b[:,:8],rtol=0,atol=1.e-10)
    assert (a[:,10]==0).all()
    # Ray and moving plane in the camera frame, independent of the pixel-space determinant.
    J,I=torch.where(Y>0.)
    pp=torch.stack([I,J,torch.ones_like(I)],1).double()
    rays=pp@torch.linalg.inv(k).T
    normal=torch.cross(U,W,dim=-1)
    denom=normal@rays.T
    def evaluate(d):
        pos=C+d[:,None]*V
        z=pos[:,2:3]
        depth=((pos*normal).sum(-1,keepdim=True)/denom)
        offset=depth[...,None]*rays-pos[:,None,:]
        sx=(offset*U[:,None,:]).sum(-1)/U.square().sum(-1,keepdim=True)
        sy=(offset*W[:,None,:]).sum(-1)/W.square().sum(-1,keepdim=True)
        r=sx.square()+sy.square()
        # Forward conic center for the low-pass fallback.
        A=torch.stack([U,W,pos],dim=-1);M=k@A
        K=M.new_tensor([9.,9.,-1.]);R=(M*(K*M[:,2])[:,None,:]).sum(-1)
        rho=2.*(pp[None,:,:2]-R[:,None,:2]/R[:,None,2:]).square().sum(-1)
        return depth,r,z,rho
    u0,r0,c0,g0=evaluate(torch.zeros_like(Z[:,0]))
    r2,st,margin=opacity();tgt=Y[J,I][None,:]
    ref=tgt-margin
    watch=(r0<=st)&(abs(u0-tgt)<=margin)
    ref1=torch.where(r0<=r2,torch.minimum(ref,u0-.05),ref)
    ref2=torch.where(g0<=r2,torch.minimum(ref,c0-.05),ref)
    sums=torch.zeros(6,device='cuda',dtype=torch.long)
    for t in torch.linspace(-1.,1.,129,device='cuda',dtype=torch.float64):
        d=torch.where(t<=0.,-t*x[:,12],t*x[:,13]);D=d[:,None]
        z,r,c,g=evaluate(d)
        span=pairlimit(a);allowed=(D>=span[:,:,0])&(D<=span[:,:,1])
        event=(z<ref1-1.e-6)&(r<r2-1.e-7)
        screen=(c<ref2-1.e-6)&(g<r2-1.e-7)
        late=watch&((abs(z-tgt)>margin+1.e-6)|(r>r2+1.e-7))
        heavy=watch&((abs(z-tgt)>margin+1.e-6)|(r>st+1.e-7))
        events=torch.stack([event,screen,late,heavy],1)
        sums[:4]+=(events&allowed[:,:,None]).sum((0,2))
        sums[4]+=event.sum();sums[5]+=screen.sum()
    assert (sums[:4]==0).all() and (sums[4:]>0).all() and watch.any(),sums
    return dict(n=n,anchors=len(I),checked=129*n*len(I),events=sums.tolist(),watch=int(watch.sum()),
             exact_full=bool((a[:,:8]==b[:,:8]).all()),broad=float(a[:,8].sum()/b[:,8].sum()))

def intersection32(*pairs):
    return (torch.stack([p[0] for p in pairs]).amax(0),torch.stack([p[1] for p in pairs]).amin(0))
@torch.no_grad()
def ranges(n,src,stage,cutoff):
    precise();t=time.monotonic();d=out(n,stage);files={}
    direct,s,lock=receipt(n,src)
    w=get(n,s['inputs'],'full_std');field=s['correspondence'];assert s['parent']==receipt(n,field)[2]
    anchor=get(n,field,'anchors');x=T(get(n,src,'raw')['z'])
    gate=T(anchor['keep'],torch.bool)
    source=T(w['z'])*(.001*T(anchor['delta'])).exp()*1000.
    Y=torch.where(gate,source,0.)
    G=build(w,x)
    assert digest(G)==s['states']['raw']['digest'] and torch.allclose(G[4],torch.full_like(G[4],.86))
    original=get(n,src,'bounds');box=(T(original['joint_low']),T(original['joint_high']))
    engine=Sweep(d)
    validation=independent(engine)
    io.put(d/'validation.json',validation);files['validation.json']=io.sha(d/'validation.json')
    print('CHECK',n,validation,flush=True)
    table_rows=[];counts=[];modes=['disk','filter','retain','strong']
    bound={key:[v.double().clone() for v in box] for key in modes}
    saved={}
    for i in range(3):
        for j in range(3):
            data=project32(w,x,G,i,j,*box)
            result=engine(data,Y[j],*opacity(cutoff))
            assert torch.isfinite(result).all()
            span=pairlimit(result)
            assert (span[:,:,0]<=0).all() and (span[:,:,1]>=0).all()
            for l,key in enumerate(modes):
                q=bound[key]
                q[0][i]=torch.maximum(q[0][i],span[:,l,0].view_as(x[i]))
                q[1][i]=torch.minimum(q[1][i],span[:,l,1].view_as(x[i]))
            counters=result[:,8:].sum(0).tolist()
            count=dict(scan=n,src=i,dst=j,used=int(counters[0]),disk=int(counters[1]),
               singular=int((result[:,10]>0).sum()),invalid=int((result[:,10]<0).sum()),
               prior=int(counters[3]),strong=int(counters[4]))
            for l,key in enumerate(modes):
                count[key+'_tight']=int(((span[:,l,0]>data[:,12]+.001)|(span[:,l,1]<data[:,13]-.001)).sum())
            counts.append(count)
            if i==j:
                # Own center stays at the calibrated source pixel throughout training.
                pts=data[:,:3];uv=pts[:,:2]/pts[:,2:3]
                uv0=uvgrid(*x.shape[-2:])[...,:2].reshape(-1,2)
                assert (uv-uv0).abs().max()<.01
            if i==0 and j==1:
                r=torch.linspace(0,len(data)-1,steps=1024,device='cuda').long()
                saved=dict(points=arr(data[r]),field=arr(Y[j]),bounds=arr(result[r]))
    table(d/'pairs.csv',counts);archive(d,files,'example',**saved)
    bound.update(joint=list(box))
    bound['both']=intersection32(bound['disk'],bound['filter'])
    bound['safe']=intersection32(bound['both'],bound['retain'])
    bound['heavy']=intersection32(bound['both'],bound['strong'])
    for key,(l,r) in bound.items():
        l=l.float();r=r.float()
        assert ((l>=box[0])&(r<=box[1])&(l<=0)&(r>=0)).all()
        for part,v in [('on',gate),('off',~gate)]:
            v0=(r-l)[v]
            row=dict(scan=n,set=key,part=part,N=int(v.sum()),width=float(v0.mean()),
              fixed=int((v0<.001).sum()),partial=int(((v0>=.001)&(v0<.999)).sum()),
              reduced=int(((box[1]-box[0])[v]>v0+.01).sum()),
              negative=float(-l[v].mean()),positive=float(r[v].mean()))
            table_rows.append(row)
    table(d/'limits.csv',table_rows)
    archive(d,files,'bounds',**{key+t0:arr(a.float()) for key,pair in bound.items()
                                  for t0,a in zip(['_low','_high'],pair)})
    finish(n,stage,d,files,__file__,input=src,parent=lock,cutoff=cutoff,ptx=engine.hash,
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,round(time.monotonic()-t,2),sum(x['invalid'] for x in counts),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--cutoff',type=float,default=.1)
    a=p.parse_args()
    for n in a.scan:ranges(n,a.src,a.out,a.cutoff)
