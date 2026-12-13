"""Independent input-only perspective rasterizer for first competing edge events.
Double-precision camera projection and positive depths in millimetres.
"""
from .r21_ribbon import *
import ctypes as ct
from unittest.mock import patch
from .r6_dtu_nvrtc import ptx
from . import dtu_knn_cuda as api
KERNEL=r"""
extern "C" __global__ void raster(const double *p,const int *f,int nt,int w,int h,
 double du,double dv,double *depth,const double *parent,float *event,int mode) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=nt) return;
  const double *a=p+3*f[3*i], *b=p+3*f[3*i+1], *c=p+3*f[3*i+2];
  const double x0=a[0]-du,y0=a[1]-dv,x1=b[0]-du,y1=b[1]-dv,x2=c[0]-du,y2=c[1]-dv;
  const double X=x1-x0,Y=y1-y0,U=x2-x0,V=y2-y0,den=X*V-Y*U;
  if(fabs(den)<1.e-13) return;
  const int l=(int)fmax(ceil(fmin(x0,fmin(x1,x2))-1.e-9),0.);
  const int r=(int)fmin(floor(fmax(x0,fmax(x1,x2))+1.e-9),w-1.);
  const int t=(int)fmax(ceil(fmin(y0,fmin(y1,y2))-1.e-9),0.);
  const int btm=(int)fmin(floor(fmax(y0,fmax(y1,y2))+1.e-9),h-1.);
  for(int y=t;y<=btm;++y)for(int x=l;x<=r;++x) {
    double v=((x-x0)*V-(y-y0)*U)/den,u=(X*(y-y0)-Y*(x-x0))/den,s=1.-u-v;
    if(v < -1.e-10 || u < -1.e-10 || s < -1.e-10)continue;
    double z=1./(s*a[2]+v*b[2]+u*c[2]);
    if(!(z>0.))continue;
    int pixel=y*w+x;
    atomicMin((unsigned long long*)(depth+pixel),(unsigned long long)__double_as_longlong(z));
    if(!mode)continue;
    float k=(float)(4.*z*(v*b[2]+((i&1)? u*c[2]:0.)));
    k=fmaxf(0.f,fminf(k,4.f));
    int q=i/2,n=nt/2;
    int val=__float_as_int(k);
    double d=parent[pixel]-z;
    atomicMin((int*)(event+q),val);
    if(d>1.e16) {
      atomicMin((int*)(event+n+q),val);
      atomicMax((int*)(event+5*n+q),val);
    } else {
      if(d>5.)atomicMin((int*)(event+2*n+q),val);
      if(d>20.)atomicMin((int*)(event+3*n+q),val);
      if(fabs(d)<=5.)atomicMin((int*)(event+4*n+q),val);
    }
  }
}
"""
class Device:
    def __init__(self,d):
        torch.cuda.init();torch.empty(1,device='cuda')
        self.driver=ct.CDLL('libcuda.so.1')
        self.module=ct.c_void_p();self.fn=ct.c_void_p()
        with patch.object(api,'KERNEL',KERNEL):code,self.key=ptx(d/'ptx',torch)
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module),ct.c_char_p(code)))
        self.check(self.driver.cuModuleGetFunction(ct.byref(self.fn),self.module,b'raster'))
    def check(self,r):
        if r:
            s=ct.c_char_p();self.driver.cuGetErrorString(r,ct.byref(s))
            raise RuntimeError(f'driver {r} {s.value!r}')
    def run(self,mesh,shape,shift=(0.,0.),parent=None):
        p,f=mesh;h,w=shape;u,v=shift;nt=len(f)
        assert p.is_contiguous() and p.dtype==torch.float64 and f.is_contiguous() and f.dtype==torch.int32
        mode=int(parent is not None)
        if mode:
            assert nt%2==0 and parent.shape==(h,w) and parent.dtype==torch.float64 and parent.is_contiguous()
        depth=torch.full((h,w),torch.inf,dtype=torch.float64,device='cuda')
        event=torch.full((6,nt//2 if mode else 1),5.,device='cuda',dtype=torch.float32)
        event[-1].zero_()
        ptr=lambda x:ct.c_void_p(x.data_ptr())
        args=[ptr(p),ptr(f),ct.c_int(nt),ct.c_int(w),ct.c_int(h),ct.c_double(u),ct.c_double(v),ptr(depth),
              ptr(parent if mode else depth),ptr(event),ct.c_int(mode)]
        params=(ct.c_void_p*len(args))(*[ct.addressof(a) for a in args])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.fn,(nt+127)//128,1,1,128,1,1,0,stream,params,None))
        return depth,event
def store_mesh(X,F):
    p=to(X).double()*1000.;f=to(F).int().contiguous()
    assert f.min()>=0 and f.max()<len(p) and p.shape[1]==f.shape[1]==3 and p.isfinite().all()
    return p,f
def projection(mesh,cam):
    x,f=mesh;K=to(cam['K']).double();E=to(cam['w2c']).double()
    q=(x@E[:3,:3].T+1000.*E[:3,3])@K.T
    assert bool((q[:,2]>.1).all())
    q[:,:2]=q[:,:2]/q[:,2,None];q[:,2]=q[:,2].reciprocal()
    assert bool(q.isfinite().all())
    return q.contiguous(),f
def test_raster(gpu):
    # Project a square in front of a displaced surface.
    cam=dict(K=np.diag([100.,100.,1.]),w2c=np.eye(4))
    X=np.array([[2.,2.,100.],[6.,2.,100.],[2.,6.,100.],[6.,6.,100.]])*.001
    F=np.array([[0,2,1],[1,2,3]],'i4')
    m=projection(store_mesh(X,F),cam)
    Z,U=gpu.run(m,(10,10),(.5,.5),torch.full((10,10),125.,device='cuda',dtype=torch.float64))
    assert int(Z.isfinite().sum())==16 and float((Z[Z.isfinite()]-100.).abs().max())<1.e-8
    assert U[:,0].tolist()==[.5,5.,.5,.5,5.,0.]
    # Check perspective interpolation on a sloping strip.
    X[2:,2]=.120
    m=projection(store_mesh(X,F),cam)
    Z,U=gpu.run(m,(10,10),(.5,.5),torch.full_like(Z,float('inf')))
    # Projection y=2.5 corresponds to y_world=2+q, z_world=100+5q.
    q=.5/.875
    assert abs(float(Z[2,3])-100.-5*q)<1.e-7 and abs(float(U[1,0])-q)<1.e-5
    return True
