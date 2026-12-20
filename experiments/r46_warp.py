"""46K15. Compare checked fixed accumulators, optionally aggregating small terms in each warp."""
from . import r46_exactvjp as F
from .r46_exactvjp import torch,rec,os,hashlib,Path,ctypes,patch
import numpy as np
ROOT=rec.checked(Path(os.environ["W46"])/"results/46K15-warp")
ARM=("R","Z","W")
GROUP=r"""
    // Bounds: each low limb < 2^27 and each signed high limb <= 2^25 in magnitude.
    // In a warp those sums fit unsigned and signed 32 bits respectively.
    const unsigned a=__activemask();
    const unsigned peers=__match_any_sync(a,(unsigned)offset);
    if(__popc(peers)>=4 && __all_sync(peers, fabsf(x)<0.25f)){
        unsigned lo=__reduce_add_sync(peers,(unsigned)(q&((1ULL<<27)-1ULL)));
        int hi=__reduce_add_sync(peers,(int)(signedQ>>27));
        unsigned lane=(threadIdx.y*blockDim.x+threadIdx.x)&31;
        if(lane!=(unsigned)(__ffs(peers)-1))return;
        q=((unsigned long long)hi<<27)+(unsigned long long)lo;
        if(!q)return;
    }
"""
PROBE=r"""
__global__ void check_acc(int n,int len,const int *key,const float *v,float *dest,unsigned long long *out,int *status){
    int i=blockIdx.x*blockDim.x*blockDim.y+threadIdx.y*blockDim.x+threadIdx.x;
    if(i<len)sumFixed(out,status,n,dest,dest+key[i],v[i]);
}
extern "C" int small_test(int n,int len,const int *key,const float *v,float *dest,unsigned long long *out,int *status){
    check_acc<<<(len+255)/256,dim3(16,16)>>>(n,len,key,v,dest,out,status);
    return (int)cudaGetLastError();
}
"""
def data(mode):
    assert mode in ARM[1:]
    key="    unsigned long long old=atomicAdd(sums+offset,q);"
    assert F.INSERT.count(key)==1
    insert=F.INSERT.replace(key,"    if(!q)return;\n"+(GROUP if mode=="W" else "")+key)
    with patch.object(F,"INSERT",insert):s=F.source()+PROBE
    h=hashlib.sha256(s.encode()).hexdigest();d=rec.checked(ROOT/"ops"/h[:16])
    return s,h,d,dict(code=rec.sha(Path(__file__)),base=rec.sha(Path(F.__file__)),source=h,
        upstream=F.PROOF,arch="sm_80",abi=1,terms=19,range=54,mode=mode)
def build(mode):
    with patch.object(F,"data",lambda:data(mode)):F.build()
def lib(mode):
    if mode=="R":return F.compiled()
    with patch.object(F,"data",lambda:data(mode)):l,h=F.compiled()
    l.small_test.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*5
    l.small_test.restype=ctypes.c_int
    return l,h
def check(l):
    assert torch.cuda.default_stream()==torch.cuda.current_stream()
    n=3;m=19*n
    def run(ix,v,status=0):
        x=np.asarray(v,dtype=np.float32);ids=np.asarray(ix,dtype=np.int32)
        assert x.shape==ids.shape==(len(x),) and min(ix)>=0 and max(ix)<=m
        out=torch.zeros(m,dtype=torch.int64,device="cuda")
        bad=torch.zeros(1,dtype=torch.int32,device="cuda")
        a=(torch.as_tensor(ids,device="cuda"),torch.as_tensor(x,device="cuda"),
               torch.empty(m+1,device="cuda",dtype=torch.float32),out,bad)
        assert l.small_test(n,len(x),*[t.data_ptr() for t in a])==0
        assert int(bad[0])==status,(int(bad[0]),status)
        if status:return
        sums=[0]*m
        for i,z in zip(ix,x):
            sums[i]+=round(float(z)*(2**54));assert -(1<<63)<=sums[i]<(1<<63)
        assert np.array_equal(out.cpu().numpy(),np.array(sums,dtype="i8"))
    gen=np.random.default_rng(461501)
    for width in (1,2,3,4,7,14,16,23,31,32,33,65,145):
        ix=(np.arange(4093)//width)%m;x=gen.uniform(-.248,.248,len(ix)).astype("f4")
        x[::7]=0.;x[::13]=2.**-55;x[::53]=-3.*2.**-55
        run(ix,x)
    for j in (1,2,5,12,31,57):
        ix=gen.integers(j,size=18325)
        x=(gen.uniform(-1.,1.,len(ix))*2.**gen.integers(-57,0,len(ix))).astype("f4")
        run(ix,x)
    for sign in (-1.,1.):
        run([0]*32,[sign*np.nextafter(np.float32(.25),np.float32(0.))]*32)
        run([3]*32,[sign*.25]*32)
        run([m-1]*2,[sign*255.999]*2)
        run([0]*3,[sign*200.]*3,4)
        run([1],[sign*256.],2)
    run([m],[0.],1);run([0],[np.nan],2);run([0],[np.inf],2)
    return 32
if __name__=="__main__":
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"]
    for mode in ARM[1:]:build(mode)
