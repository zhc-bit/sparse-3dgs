"""Exact, truncated double-precision KD-tree point queries using one GPU thread per ray."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


KERNEL=r"""
extern "C" __device__ __forceinline__
double box_distance(const double* lo,const double* hi,int node,const double* q) {
    double d=0.;
    for(int dim=0;dim<3;dim++){
        double delta=fmax(fmax(lo[3*node+dim]-q[dim],q[dim]-hi[3*node+dim]),0.);
        d+=delta*delta;
    }
    return d;
}
extern "C" __global__
void nearest(const double* db,const long long* ids,const long long* bounds,
             const double* lo,const double* hi,const double* query,double* out,int n,double cutoff) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    const double* q=query+3*j;
    double best=cutoff*cutoff;
    int stack[64], count=1;
    stack[0]=0;
    while(count){
        int node=stack[--count];
        if(box_distance(lo,hi,node,q)>best)continue;
        if(bounds[3*node+2]){
            for(long long k=bounds[3*node];k<bounds[3*node+1];k++){
                const double* p=db+3*ids[k];
                double dx=p[0]-q[0],dy=p[1]-q[1],dz=p[2]-q[2];
                best=fmin(best,(dx*dx+dy*dy)+dz*dz);
            }
        }else{
            int a=2*node+1,b=a+1;
            double da=box_distance(lo,hi,a,q),dbb=box_distance(lo,hi,b,q);
            if(da>dbb){int t=a;a=b;b=t;double u=da;da=dbb;dbb=u;}
            if(dbb<=best)stack[count++]=b;
            if(da<=best)stack[count++]=a;
        }
    }
    out[j]=sqrt(best);
}
"""


def ptx(cache,torch):
    major,minor=torch.cuda.get_device_capability();arch=f"compute_{major}{minor}"
    path=shutil.which("nvcc")
    if path is None:raise RuntimeError("nvcc is not in PATH; use a VRLab CUDA environment with nvcc")
    version=subprocess.check_output([path,"--version"])
    key=hashlib.sha256(KERNEL.encode()+version+arch.encode()).hexdigest()
    folder=Path(cache)/key;folder.mkdir(parents=True,exist_ok=True)
    target=folder/"nearest.ptx"
    if not target.is_file():
        with TemporaryDirectory(dir=folder) as tmp:
            src=Path(tmp)/"nearest.cu";out=Path(tmp)/"nearest.ptx"
            src.write_text("#include <math.h>\n"+KERNEL,encoding="utf8")
            subprocess.run([path,"--ptx","-O3","--fmad=false","--gpu-architecture="+arch,
                str(src),"-o",str(out)],check=True)
            os.replace(out,target)
    return target.read_bytes()+b"\0",key


class Nearest:
    def __init__(self,cache):
        import torch
        if not torch.cuda.is_available():raise RuntimeError("CUDA tensor allocation unavailable")
        self.torch=torch;torch.cuda.init()
        torch.empty(1,device="cuda")  # Bind the torch primary context before loading our PTX.
        self.driver=ctypes.CDLL("libcuda.so.1")
        self.module=ctypes.c_void_p();self.fn=ctypes.c_void_p()
        code,self.key=ptx(cache,torch)
        self.check(self.driver.cuModuleLoadData(ctypes.byref(self.module),ctypes.c_char_p(code)))
        self.check(self.driver.cuModuleGetFunction(ctypes.byref(self.fn),self.module,b"nearest"))

    def check(self,code):
        if code:
            msg=ctypes.c_char_p()
            self.driver.cuGetErrorString(code,ctypes.byref(msg))
            raise RuntimeError(f"CUDA driver returned {code}: {msg.value!r}")

    def query(self,reference,query,cutoff=20.,batch=131072):
        from sklearn.neighbors import KDTree
        torch=self.torch
        reference=np.ascontiguousarray(reference,np.float64);query=np.ascontiguousarray(query,np.float64)
        if min(len(query),len(reference))<1 or not all(a.ndim==2 and a.shape[1]==3 and np.isfinite(a).all() for a in (reference,query)):
            raise ValueError("Expected nonempty finite 3D point arrays")
        tree=KDTree(reference,leaf_size=32)
        points,indices,nodes,boxes=tree.get_arrays()
        leaves=nodes["is_leaf"].astype(bool)
        internals=np.flatnonzero(~leaves)
        if len(nodes)>=2**30 or (len(internals) and 2*internals[-1]+2>=len(nodes)) or boxes.shape!=(2,len(nodes),3):
            raise ValueError("Unexpected KD-tree representation or depth")
        packed=np.column_stack([nodes["idx_start"],nodes["idx_end"],nodes["is_leaf"]]).astype(np.int64)
        fixed=[torch.from_numpy(np.array(x,copy=True,order="C")).cuda() for x in
               (points,indices.astype(np.int64),packed,boxes[0],boxes[1])]
        result=np.empty(len(query),np.float64)
        for start in range(0,len(query),batch):
            q=torch.from_numpy(query[start:start+batch]).cuda()
            o=torch.empty(len(q),dtype=torch.float64,device="cuda")
            vals=[ctypes.c_void_p(t.data_ptr()) for t in (*fixed,q,o)]
            vals.extend((ctypes.c_int(len(q)),ctypes.c_double(cutoff)))
            params=(ctypes.c_void_p*len(vals))(*[ctypes.addressof(x) for x in vals])
            stream=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            self.check(self.driver.cuLaunchKernel(self.fn,(len(q)+127)//128,1,1,128,1,1,0,stream,params,None))
            result[start:start+len(q)]=o.cpu().numpy()
        return result
