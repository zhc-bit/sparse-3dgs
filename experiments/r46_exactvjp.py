"""46K9. Isolated fixed-point backward experiment for the fixed R41 motion interface.
The local build retains the installed rasterizer source header. It never replaces an installed file.
"""
from . import r46_sparseop as U
from .r46_sparseop import rec,torch,os,subprocess,hashlib,ctypes,Path,patch
from contextlib import contextmanager
SRC=rec.ROOT/"sparse-round2/job-911430/src/MAtCha-official/2d-gaussian-splatting/submodules/diff-surfel-rasterization"
PROOF={"backward.cu":"496127bcbde4e3d3782dde90cd67ca104b93e194938bca672fddae5589d9859f",
       "backward.h":"690b93e42650b37e171b73275a9f5a67842c88d4856ed7f69ff8fe65e9c6f975"}
BASE=rec.checked(Path(os.environ["W46"])/"results/46K9-fixed")
INSERT=r"""
// K9 experimental fixed-point accumulation. Workspace and original float output are disjoint.
__device__ __forceinline__ void sumFixed(unsigned long long *sums,int *err,int n,
                                       float *base,float *where,float x){
    long long offset=where-base;
    if(offset<0 || offset>=19LL*n){atomicOr(err,1);return;}
    if(!isfinite(x) || fabsf(x)>=256.f){atomicOr(err,2);return;}
    long long signedQ=__float2ll_rn(ldexpf(x,54));
    unsigned long long q=(unsigned long long)signedQ;
    unsigned long long old=atomicAdd(sums+offset,q);
    unsigned long long next=old+q;
    if(((~(old^q))&(next^old))>>63)atomicOr(err,4);
}
__global__ void undoFixed(int n,const long long *sums,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<19*n)out[i]=ldexpf(__ll2float_rn(sums[i]),-54);
}
"""
WRAPPER=r"""
extern "C" int fixed_step(int w,int h,int n,float tx,float ty,void** v){
    float fx=w/(2.f*tx),fy=h/(2.f*ty);
    if(w!=672 || h!=504 || n!=1016064 || NUM_CHANNELS!=3)return 9201;
    auto grid=dim3((w+BLOCK_X-1)/BLOCK_X,(h+BLOCK_Y-1)/BLOCK_Y,1);
    auto block=dim3(BLOCK_X,BLOCK_Y,1);
    float *out=(float*)v[20],*dT=out,*dm=out+9*n,*dn=out+12*n,*dop=out+15*n,*dc=out+16*n;
    unsigned long long *bins=(unsigned long long*)v[19];
    int *errors=(int*)v[24];
    renderCUDA<NUM_CHANNELS><<<grid,block>>>(bins,errors,n,
        (uint2*)v[0],(uint32_t*)v[1],w,h,fx,fy,(float*)v[2],(float2*)v[3],(float4*)v[4],
        (float*)v[5],(float*)v[6],(float*)v[7],(float*)v[8],(uint32_t*)v[9],
        (float*)v[10],(float*)v[11],dT,(float3*)dm,dn,dop,dc);
    auto e=cudaGetLastError(); if(e!=cudaSuccess)return (int)e;
    undoFixed<<<(19*n+255)/256,256>>>(n,(long long*)bins,out);
    e=cudaGetLastError();if(e!=cudaSuccess)return (int)e;
    BACKWARD::preprocess(n,0,0,(float3*)v[12],(int*)v[13],nullptr,nullptr,(glm::vec2*)v[14],
        (glm::vec4*)v[15],1.f,(float*)v[5],(float*)v[16],(float*)v[17],fx,fy,tx,ty,
        (glm::vec3*)v[18],(float3*)dm,dn,dT,dc,nullptr,(glm::vec3*)v[21],(glm::vec2*)v[22],(glm::vec4*)v[23]);
    return int(cudaGetLastError());
}
"""
def source():
    U.validate();assert SRC==SRC.resolve()
    d=SRC/"cuda_rasterizer";assert d==d.resolve()
    for k,h in PROOF.items():rec.match(d/k,h)
    s=(d/"backward.cu").read_text()
    mark="template <uint32_t C>\n__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)\nrenderCUDA("
    assert s.count(mark)==1 and s.count("atomicAdd(")==15 and s.count("void BACKWARD::render(")==1
    s=s.split("void BACKWARD::render(")[0]
    s=s.replace("atomicAdd(","sumFixed(accbuf,accerr,npix,dL_dtransMat,")
    s=s.replace(mark,INSERT+mark+"unsigned long long* accbuf,int* accerr,int npix,")
    return s+WRAPPER
def data():
    s=source();h=hashlib.sha256(s.encode()).hexdigest()
    d=BASE/"ops"/h[:16];rec.checked(d)
    req=dict(code=rec.sha(Path(__file__)),source=h,upstream=PROOF,arch="sm_80",abi=1,terms=19,range=54)
    return s,h,d,req
def build():
    s,h,d,q=data()
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",q);p=d/"vjp.cu";p.write_text(s);rec.match(p,h)
        env=dict(os.environ,TMPDIR=str(d),TEMP=str(d),TMP=str(d))
        subprocess.run(["nvcc","-O3","--shared","-arch=sm_80","-std=c++14","-Xcompiler=-fPIC","-Xlinker=-Bsymbolic",
            "-I"+str(SRC/"cuda_rasterizer"),"-I"+str(SRC/"third_party/glm"),p.name,"-o","vjp.so"],cwd=d,env=env,check=True)
        rec.seal(d,q,[p,d/"vjp.so",d/"request.json"])
    rec.verify(d,q)
    print("FIXED_BUILD",rec.sha(d/"verified.json"),rec.sha(d/"vjp.so"),flush=True)
def compiled():
    s,h,d,q=data();rec.verify(d,q)
    lib=ctypes.CDLL(str(d/"vjp.so"))
    lib.fixed_step.argtypes=[ctypes.c_int]*3+[ctypes.c_float]*2+[ctypes.POINTER(ctypes.c_void_p)]
    lib.fixed_step.restype=ctypes.c_int
    return lib,rec.sha(d/"verified.json")
def execute(lib,args):
    bg,X,radii,color,scale,quat,factor,cov,mv,proj,tx,ty,grad,gz,sh,deg,cpos,geom,size,binning,im,debug=args
    assert not debug and sh.numel()==cov.numel()==deg==0 and factor==1. and size>0
    c,h,w=grad.shape;n=len(X)
    assert (c,h,w,n)==(3,504,672,1016064) and gz.shape==(7,h,w)
    assert all(x.device==X.device and x.dtype==torch.float32 for x in (bg,X,color,scale,quat,mv,proj,grad,gz,cpos))
    assert X.shape==color.shape==(n,3) and scale.shape==(n,2) and quat.shape==(n,4)
    assert radii.shape==(n,) and radii.dtype==torch.int32 and X.is_cuda
    assert torch.cuda.current_stream()==torch.cuda.default_stream()
    depth,_,_,xy,tm,no=U.offsets(geom,[4*n,3*n,4*n,8*n,36*n,16*n])
    ids=U.offsets(binning,[4*size])[0]
    trans,last,bins=U.offsets(im,[12*h*w,8*h*w,8*h*w])
    buf=torch.zeros(19*n,device=X.device,dtype=torch.int64)
    out=X.new_zeros(19*n);gx=X.new_zeros((n,3));gs=X.new_zeros((n,2));gq=X.new_zeros((n,4))
    error=radii.new_zeros(1)
    values=[bins,ids,bg,xy,no,tm,color,depth,trans,last,grad.contiguous(),gz.contiguous(),X,radii,scale,quat,
            mv,proj,cpos,buf,out,gx,gs,gq,error]
    fields=(ctypes.c_void_p*25)(*[k if isinstance(k,int) else U.cp(k) for k in values])
    rc=lib.fixed_step(w,h,n,tx,ty,fields)
    assert rc==0,("kernel",rc)
    bad=int(error[0]);assert bad==0,("fixed point status",bad)
    return (out[9*n:12*n].view(n,3),out[16*n:].view(n,3),out[15*n:16*n].view(n,1),gx,
            out[:9*n].view(n,9),X.new_zeros((n,0,3)),gs,gq)
@contextmanager
def active(lib):
    from diff_surfel_rasterization import _C
    calls=[]
    def step(*args):
        y=execute(lib,args);calls.append(1);return y
    with patch.object(_C,"rasterize_gaussians_backward",step):
        yield calls
if __name__=="__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    build()
