"""46G. Shared CUDA code for a folded FP32 SH3 baseline and its direct camera
difference representation. The latter needs no dense SH coefficient buffer.
"""
from . import r46_dualcodec as Z
from .r46_dualcodec import np,torch,Path,sh
from . import r43_record as rec
import os,ctypes,subprocess,hashlib,struct,time,tempfile
SOURCE=r'''
#include <cuda_runtime.h>
#include <math.h>
#define INLINE static __device__ __forceinline__
INLINE float dot(float3 a, float3 b){
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
INLINE float3 delta(float3 a,float3 b){
    return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);
}
INLINE float3 dir(float3 c,float3 x){
    float3 v=delta(c,x);
    float f=rsqrtf(fmaxf(dot(v,v),1.e-24f));
    return make_float3(f*v.x,f*v.y,f*v.z);
}
INLINE void add(float3 &c,float3 b,float r){
    c.x=fmaf(b.x,r,c.x);c.y=fmaf(b.y,r,c.y);c.z=fmaf(b.z,r,c.z);
}
INLINE float3 eval3(float3 c,const float3* b,float3 u){
    const float t=1.7320508075688772f,a=.79056941504209488f,h=.61237243569579452f,j=3.872983346207417f;
    float x=u.x,y=u.y,z=u.z,xx=x*x,yy=y*y,zz=z*z;
    add(c,b[0],x);add(c,b[1],y);add(c,b[2],z);
    add(c,b[3],t*x*y);add(c,b[4],t*y*z);add(c,b[5],.5f*(3.f*zz-1.f));
    add(c,b[6],t*x*z);add(c,b[7],.5f*t*(xx-yy));
    add(c,b[8],a*y*(3.f*xx-yy));add(c,b[9],j*x*y*z);add(c,b[10],h*y*(5.f*zz-1.f));
    add(c,b[11],.5f*z*(5.f*zz-3.f));add(c,b[12],h*x*(5.f*zz-1.f));
    add(c,b[13],.5f*j*z*(xx-yy));add(c,b[14],a*x*(xx-3.f*yy));
    return c;
}
INLINE float dk(float3 d,float3 u,float3 v){
    float t=dot(d,u),s=dot(d,v);
    return dot(d,delta(u,v))*(.75f+.5f*(t+s)+(5.f/12.f)*(t*t+t*s+s*s));
}
template<bool packed>
__global__ void colour(int n,const float3* __restrict__ x,const float3* __restrict__ dc,
        const float3* __restrict__ b,const unsigned* __restrict__ ind,const float3* __restrict__ camera,
        const float3* __restrict__ source,float3* __restrict__ out){
    const int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=n)return;
    float3 c=dc[i];
    if(packed){
        unsigned label=ind[i],m=label>>24;
        if(m!=0){
            const float3 *r=b+(label&0xffffff);
            float3 v=x[i],d=dir(camera[0],v);
            if(m==255){c=eval3(c,r,d);}
            else{
                int lo=(m==6),end=(m==3 ? 1 : 2);
                float3 q=dir(source[end],v);
                add(c,r[0],dk(d,dir(source[lo],v),q));
                if(m==7)add(c,r[1],dk(d,dir(source[1],v),q));
            }
        }
    }else{c=eval3(c,b+15*i,dir(camera[0],x[i]));}
    out[i]=c;
}
extern "C" int render_sh(int mode,int n,const float3* x,const float3* dc,const float3* b,
   const unsigned* ind,const float3* camera,const float3* source,float3* out,cudaStream_t stream){
    if(mode)colour<true><<<(n+255)/256,256,0,stream>>>(n,x,dc,b,ind,camera,source,out);
    else colour<false><<<(n+255)/256,256,0,stream>>>(n,x,dc,b,ind,camera,source,out);
    return (int)cudaGetLastError();
}
'''
def place():
    h=hashlib.sha256(SOURCE.encode()).hexdigest()
    return rec.checked(rec.base(46)/'results/46G-library'/h[:14]),h
def build():
    root,h=place()
    req=dict(source=h,source_file=rec.sha(Path(__file__)),abi='cuda11.sm80',options=['-std=c++14','-O3','-arch=sm_80','--shared','-Xcompiler=-fPIC'])
    if (root/'verified.json').exists():rec.verify(root,req);return
    rec.put(root/'request.json',req);src=root/'kernel.cu';lib=root/'kernel.so'
    src.write_text(SOURCE);assert rec.sha(src)==h
    env=dict(os.environ,TMPDIR=str(root),TMP=str(root),TEMP=str(root))
    subprocess.run(['nvcc',*req['options'],src.name,'-o',lib.name],cwd=root,env=env,check=True)
    rec.seal(root,req,[root/'request.json',src,lib]);rec.verify(root,req)
    print('CUDA_OK',rec.sha(root/'verified.json'),rec.sha(lib),flush=True)
def load():
    root,h=place();a=rec.verify(root)
    assert a['request']['source']==h and a['request']['source_file']==rec.sha(Path(__file__))
    fn=ctypes.CDLL(str(root/'kernel.so')).render_sh
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*8
    fn.restype=ctypes.c_int
    return fn
def stream(path,num,geo,device='cuda'):
    with path.open('rb') as f:
        magic,n,r,L,N,t,h=Z.HEAD.unpack(f.read(Z.HEAD.size))
        assert n==3 and magic==Z.MAGIC and r==0 and L==3 and N==num
        assert abs(t-Z.EPS)<1.e-11 and h.hex()==geo
        poses=np.fromfile(f,dtype='<f4',count=9).reshape(3,3)
        code=np.fromfile(f,dtype='u1',count=N)
        dc=np.fromfile(f,dtype='<f4',count=3*N).reshape(N,3)
        bank=np.fromfile(f,dtype='<f4').reshape(-1,3)
        assert all(np.isfinite(v).all() for v in [poses,dc,bank])
    labels=code.astype('u4')<<24;offset=0
    assert np.isin(code,list(Z.groups(3))).all() and len(bank)<(1<<24)
    for key in Z.groups(3):
        if key==0:continue
        ix=np.flatnonzero(code==key)
        offset0=offset+np.arange(len(ix),dtype='u4')*Z.size(key,3)
        labels[ix]|=offset0
        offset+=len(ix)*Z.size(key,3)
    assert offset==len(bank) and path.stat().st_size==Z.HEAD.size+36+N*13+12*offset
    a=tuple(torch.as_tensor(v,device=device) for v in (dc,bank,labels.view('i4'),poses))
    assert nbytes(a)==16*N+12*offset+36
    return a
def nbytes(a):return sum(x.numel()*x.element_size() for x in a if x is not None)
def dense(obj):
    assert not torch.count_nonzero(obj['origin'])
    return obj['color'].contiguous(),obj['coeff'].contiguous(),None,None
def runner(fn,xyz,params):
    dc,b,offset,src=params;n=len(xyz);compact=int(offset is not None)
    for v in (xyz,dc,b,offset,src):
        if v is None:continue
        assert v.is_contiguous() and v.device==xyz.device and v.is_cuda
        assert v.dtype==(torch.int32 if v is offset else torch.float32)
    assert xyz.shape==dc.shape==(n,3) and 0<n<2000000
    if compact:assert b.ndim==2 and b.shape[1]==3 and src.shape==(3,3) and offset.shape==(n,)
    else:assert b.shape==(n,15,3) and src is None
    ptr=lambda x:None if x is None else x.data_ptr()
    inputs=[compact,n,xyz.data_ptr(),dc.data_ptr(),ptr(b),ptr(offset)]
    def call(camera,out=None):
        if out is None:out=torch.empty_like(xyz)
        assert camera.is_cuda and camera.numel()==3 and camera.is_contiguous()
        assert xyz.device==camera.device==out.device and xyz.dtype==camera.dtype==out.dtype
        assert out.shape==xyz.shape and out.is_contiguous()
        code=fn(*inputs,camera.data_ptr(),ptr(src),out.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if code:raise RuntimeError(('CUDA',code))
        return out
    # Keep all pointer owners live for the lifetime of the callable.
    call.tensors=(xyz,params)
    return call
@torch.no_grad()
def test():
    fn=load();torch.manual_seed(671521);torch.backends.cuda.matmul.allow_tf32=False
    root,_=place()
    for span in (1.,.0002):
        n=1507;xyz=torch.randn((n,3),device='cuda')*.1
        c=torch.tensor([[0.,0.,1.],[span,0.,1.],[0.,span,1.]],device='cuda')
        dc=torch.rand((n,3),device='cuda')
        a=Z.directions(xyz,c);y=Z.design(a);b=torch.zeros((n,15,3),device='cuda')
        for m,key in enumerate((3,5,6,7)):
            i=slice((m+1)*250,(m+2)*250)
            g=Z.basis(y[i],Z.groups(3)[key])
            b[i]=(g@torch.randn((250,g.shape[2],3),device='cuda',dtype=torch.double)*.2).float()
        b[1250:]=torch.randn_like(b[1250:])*.15
        with tempfile.TemporaryDirectory(dir=root) as folder:
            p=Path(folder)/'test.bin'
            with p.open('xb') as f:out=Z.encode(f,xyz,c,dc,b,'0'*64)
            with p.open('rb') as f:obj,st,poses=Z.decode(f,xyz,'0'*64)
            assert st['flat']>=250 and st['literal']>=257
            if span==1.:assert st['rank2']==250 and st['rank1']==750
            ref=dict(color=dc,origin=xyz.new_zeros((n,15)),coeff=b)
            Z.certify(ref,obj);compact=stream(p,n,'0'*64)
            V=runner(fn,xyz,compact);W=runner(fn,xyz,dense(ref))
            worst=[0.,0.]
            for center in list(c)+list(torch.randn((21,3),device='cuda')):
                d=torch.nn.functional.normalize(center[None]-xyz,dim=1)
                target=sh.raw(ref,d)
                for j,x in enumerate((W(center),V(center))):
                    worst[j]=max(worst[j],float((x-target).abs().max()))
            print('DIRECT_TEST',span,st,worst,flush=True)
            assert worst[0]<4.e-6 and worst[1]<2.e-5
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('step',choices=['build','test'])
    assert __debug__
    if p.parse_args().step=='build':build()
    else:test()
