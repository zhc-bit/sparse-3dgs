"""R46K. Derive a reusable row operator from the pinned research rasterizer's sorted visibility.
Does not alter the installed extension. All buffers checked before the standalone CUDA call."""
import os,hashlib,ctypes,subprocess,sys,time,gc
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from . import r43_record as rec
from . import r22_surfel as S
SOURCE=r'''// Standalone fixed-geometry compositor for research comparison with the pinned 2DGS forward.
// Buffers and optical convention: upstream MAtCha, diff-surfel-rasterization. See README and original license.
#include <cuda_runtime.h>
#include <stdint.h>
struct Pair { int id; float weight; };
__device__ inline void report(int* status,int code){atomicCAS(status,0,code);}
template<bool WRITE>
__global__ void collect(int width,int height,int n,int size,const float2 *xy,const float *transform,
 const float4 *normal,const unsigned *list,const uint2 *bins,const unsigned *last,
 const float *endT,int *ptr,Pair *dst,int *status,float *drift){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=width*height)return;
    int y=id/width, x=id-y*width;
    uint2 region=bins[(y>>4)*((width+15)>>4)+(x>>4)];
    if(region.x>region.y || region.y>size || last[id]>region.y-region.x){report(status,1);return;}
    float t=1.f;
    int nnz=0;unsigned stop=region.x+last[id],tail=region.x;
    int offset=WRITE?ptr[id]:0;
    for(unsigned k=region.x;k<stop;k++){
        unsigned j=list[k];
        if(j>=n){report(status,2);return;}
        const float *m=transform+9*j;
        float ax=x*m[6]-m[0], ay=x*m[7]-m[1], az=x*m[8]-m[2];
        float bx=y*m[6]-m[3], by=y*m[7]-m[4], bz=y*m[8]-m[5];
        float h=ax*by-ay*bx;
        if(h==0.f)continue;
        float u=(ay*bz-az*by)/h, v=(az*bx-ax*bz)/h;
        float r=u*u+v*v;
        float2 z=xy[j];float dx=z.x-x,dy=z.y-y;
        float alt=2.f*(dx*dx+dy*dy);
        float depth=r<=alt?(u*m[6]+v*m[7])+m[8]:m[8];
        if(depth<.2f)continue;
        float fall=-.5f*fminf(r,alt);
        if(fall>0)continue;
        float a=fminf(.99f,normal[j].w*expf(fall));
        if(a<1.f/255.f)continue;
        float after=t*(1.f-a);
        if(after<.0001f){report(status,3);return;}
        float weight=t*a;
        if(!(weight>0.f && weight<=1.f)){report(status,4);return;}
        if(WRITE){
            if(offset+nnz>=ptr[id+1]){report(status,5);return;}
            dst[offset+nnz]={(int)j,weight};
        }
        t=after;++nnz;tail=k+1;
    }
    if(tail!=stop){report(status,6);return;}
    if(WRITE){
        if(ptr[id+1]!=offset+nnz)report(status,7);
    }else ptr[id+1]=nnz;
    drift[id]=fabsf(t-endT[id]);
}
extern "C" int make_rows(int mode,int w,int h,int n,int size,const float2 *xy,const float *m,
 const float4 *normal,const unsigned *list,const uint2 *bins,const unsigned *last,
 const float *endT,int *ptr,Pair *dst,int *status,float *drift,cudaStream_t stream){
    if(mode)collect<true><<<(w*h+255)/256,256,0,stream>>>(w,h,n,size,xy,m,normal,list,bins,last,endT,ptr,dst,status,drift);
    else collect<false><<<(w*h+255)/256,256,0,stream>>>(w,h,n,size,xy,m,normal,list,bins,last,endT,ptr,dst,status,drift);
    return cudaGetLastError();
}
template<int MODE>
__global__ void compute(int size,const int *row,const Pair *src,const float3 *col,
 const float3 *rhs,float3 *result,double *grad){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=size)return;
    int start=row[p],end=row[p+1];
    if(MODE==4){
        double total=0.;
        for(int k=start;k<end;k++)total+=(double)src[k].weight;
        grad[p]=total;return;
    }
    float3 c={0.f,0.f,0.f};
    if(MODE<=1){
        for(int k=start;k<end;k++){
            Pair q=src[k];
            float3 f=col[q.id];
            c.x+=f.x*q.weight;c.y+=f.y*q.weight;c.z+=f.z*q.weight;
        }
        if(result)result[p]=c;
    }
    if(MODE){
        if(MODE==1){
            float3 y=rhs[p];c.x-=y.x;c.y-=y.y;c.z-=y.z;
        }else if(MODE==2)c=rhs[p];
        else c=make_float3(1.f,1.f,1.f);
        for(int k=start;k<end;k++){
            Pair q=src[k];
            double *d=grad+3*q.id;double a=q.weight;
            atomicAdd(d,  a*c.x);
            atomicAdd(d+1,a*c.y);
            atomicAdd(d+2,a*c.z);
        }
    }
}
extern "C" int apply_rows(int mode,int size,const int *rows,const Pair* src,const float3 *col,
 const float3 *rhs,float3 *result,double *grad,cudaStream_t stream){
    int b=(size+255)/256;
    switch(mode){
        case 0:compute<0><<<b,256,0,stream>>>(size,rows,src,col,rhs,result,grad);break;
        case 1:compute<1><<<b,256,0,stream>>>(size,rows,src,col,rhs,result,grad);break;
        case 2:compute<2><<<b,256,0,stream>>>(size,rows,src,col,rhs,result,grad);break;
        case 3:compute<3><<<b,256,0,stream>>>(size,rows,src,col,rhs,result,grad);break;
        case 4:compute<4><<<b,256,0,stream>>>(size,rows,src,col,rhs,result,grad);break;
        default:return 91;
    }
    return cudaGetLastError();
}
'''
CHECK={"cuda_rasterizer/config.h":"86d90fe26989e5a991104842961341d1bcb4374d5068dcb2a56d63a9017f8d65","cuda_rasterizer/rasterizer_impl.h":"6aebed812748ed98d13868aaad8d61dc9d7af93627ba7da9690db8be9ff6c2f3","cuda_rasterizer/rasterizer_impl.cu":"3fb83843fb8b0725d0265f22a72f80e3a330cfd122514af0e7ea26590a55ddd7","cuda_rasterizer/forward.cu":"9de9da6db7dbf09f8048edd6a8f57f04a237aaef4bb57e840431649ac537b786","cuda_rasterizer/auxiliary.h":"4cc11fee9e10d671b1c0fe6a8f539be34652f35d3908a3c32c55f8a2a919a696","diff_surfel_rasterization/__init__.py":"046c1c81f22969b9ca5de2352061c2973c611c475257d938ab15d33c7836839a","rasterize_points.cu":"38a02baf5bf43f76b40749d0663d7ffb16b5845d90342393d93bab8bc24e1b37"}
def place():
    h=hashlib.sha256(SOURCE.encode()).hexdigest()
    return rec.checked(rec.base(44)/"results/46K-sparse"/h[:16]),h
def validate():
    src=rec.ROOT/"sparse-round2/job-911430/src/MAtCha-official/2d-gaussian-splatting/submodules/diff-surfel-rasterization"
    assert src.resolve()==src
    for k,x in CHECK.items():rec.match(src/k,x)
def build():
    root,h=place();validate()
    req=dict(source=h,original=CHECK,abi="cuda11.sm80",options=["-std=c++14","-O3","-arch=sm_80","--shared","-Xcompiler=-fPIC"])
    if (root/"verified.json").exists():rec.verify(root,req);return
    rec.put(root/"request.json",req)
    src=root/"rows.cu";lib=root/"rows.so";src.write_text(SOURCE)
    assert rec.sha(src)==h
    env=dict(os.environ,TMPDIR=str(root),TMP=str(root),TEMP=str(root))
    subprocess.run(["nvcc",*req["options"],src.name,"-o",lib.name],cwd=root,env=env,check=True)
    rec.seal(root,req,[root/"request.json",src,lib]);rec.verify(root,req)
    print("ROW_BUILD",rec.sha(root/"verified.json"),rec.sha(lib),flush=True)
def load():
    folder,h=place()
    validate();m=rec.verify(folder)["request"]
    assert m["source"]==h and m["original"]==CHECK
    lib=ctypes.CDLL(str(folder/"rows.so"))
    for f,i,p in [(lib.make_rows,5,12),(lib.apply_rows,2,7)]:
        f.argtypes=[ctypes.c_int]*i+[ctypes.c_void_p]*p;f.restype=ctypes.c_int
    return lib
def offsets(buf,sizes):
    assert buf.is_cuda and buf.is_contiguous() and buf.dtype==torch.uint8
    left=ptr=buf.data_ptr();out=[]
    for n in sizes:
        ptr=(ptr+127)&~127
        out.append(ptr);ptr+=n
    assert ptr<=left+buf.numel()
    return out
def cp(x):
    if x is None:return None
    assert x.is_contiguous() and x.is_cuda
    return x.data_ptr()
class Rows:
    def __init__(self,lib,m,y):
        from diff_surfel_rasterization import _C
        cam=m["cam"];G=m["op"]
        old=_C.rasterize_gaussians
        saved=[]
        def observe(*args):
            r=old(*args)
            assert len(r)==7
            saved.append((r[0],*r[4:]))
            return r
        h,w=self.hw=m["y"].shape[:2];n=self.n=len(G[0])
        assert 0<n<2**30 and 0<h*w<2**31 and m["y"].device==G[0].device
        assert float(cam.raster_settings.bg.abs().max())==0.
        self.lib=lib
        with patch.object(_C,"rasterize_gaussians",observe):
            native=S.render(cam,G[0],G[1],G[2],y,G[4])
        assert len(saved)==1
        size,geom,binning,image=saved[0]
        assert 0<size<2**31
        xy,xyz,no=offsets(geom,[4*n,3*n,4*n,8*n,36*n,16*n])[3:]
        ids=offsets(binning,[4*size])[0]
        lastT,last,bins=offsets(image,[12*h*w,8*h*w,8*h*w])
        ptr=torch.zeros(h*w+1,dtype=torch.int32,device="cuda")
        chk=torch.zeros(1,dtype=torch.int32,device="cuda")
        drift=ptr.new_zeros(h*w,dtype=torch.float32)
        def call(mode,a):
            rc=lib.make_rows(mode,w,h,n,size,xy,xyz,no,ids,bins,last,lastT,cp(ptr),cp(a),cp(chk),cp(drift),torch.cuda.current_stream().cuda_stream)
            assert not rc,("ROW_LAUNCH",rc)
            flag=int(chk[0]);diff=float(drift.max())
            assert not flag and diff<1.e-6,("ROW_MISMATCH",mode,flag,diff)
            return diff
        self.drift=call(0,None);count=self.nnz=int(ptr.long().sum())
        assert 0<count<2**31
        self.bytes=ptr.numel()*4+count*8
        ptr=torch.cumsum(ptr,0,dtype=torch.int32)
        assert int(ptr[-1])==count
        free,total=torch.cuda.mem_get_info()
        need=count*8
        if need>free+torch.cuda.memory_reserved()-torch.cuda.memory_allocated():
            raise MemoryError(("row cache",need,free,total))
        dst=torch.empty((count,2),dtype=torch.int32,device="cuda")
        assert call(1,dst)==self.drift
        self.ptr=ptr;self.pairs=dst
        self.original=native["rgb"].contiguous();self.alpha=native["alpha"].contiguous()
    def sum64(self):
        h,w=self.hw
        sums=torch.empty((h,w),device="cuda",dtype=torch.float64)
        status=self.lib.apply_rows(4,h*w,cp(self.ptr),cp(self.pairs),None,None,None,cp(sums),torch.cuda.current_stream().cuda_stream)
        assert status==0
        return sums
    def apply(self,mode,x=None,rhs=None):
        assert mode in range(4)
        h,w=self.hw
        if mode in (0,1):assert x.shape==(self.n,3) and x.dtype==torch.float32
        if mode in (1,2):assert rhs.shape==(h,w,3) and rhs.dtype==torch.float32
        g=torch.zeros((self.n,3),dtype=torch.float64,device="cuda") if mode else None
        y=torch.empty((h,w,3),dtype=torch.float32,device="cuda") if not mode else None
        status=self.lib.apply_rows(mode,h*w,cp(self.ptr),cp(self.pairs),cp(x),cp(rhs),cp(y),cp(g),torch.cuda.current_stream().cuda_stream)
        assert status==0
        return g if mode else y
def code():return rec.sha(Path(__file__).resolve())
if __name__=="__main__":
    assert __debug__;build()
