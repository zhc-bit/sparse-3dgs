"""Exact, order-preserving GPU radius thinning and index shuffle for the pinned DTU score.
A point becomes rejected only by a definite earlier kept neighbor, and becomes
kept only if every earlier neighbor is rejected. Synchronous copies make results
independent of warp scheduling. No evaluation inputs feed geometry.
"""
import argparse
import ctypes as C
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from e1.io import read_json,sha,write_json
from . import dtueval_chunked as dc, dtu_fast_samples as sf, matcha_mesh as mm, stability

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
from . import r6_dtu_exact as cpu
from . import r6_dtu_nvrtc as nv
from . import dtu_knn_cuda as knn
import torch

PROGRAM=r"""
__device__ inline int binhash(int x,int y,int z,int mask){
  unsigned int h=(unsigned int)x*2654435761u^(unsigned int)y*2246822519u^(unsigned int)z*3266489917u;
  h^=h>>16; h*=0x85ebca6bu; h^=h>>13;
  return (int)(h&(unsigned int)mask);
}
extern "C" __global__ void build(const double* v,int* head,int* link,int n,int mask) {
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if (i>=n)return;
  const double* p=v+3LL*i;
  int h=binhash(__double2int_rd(p[0]*2.),__double2int_rd(p[1]*2.),__double2int_rd(p[2]*2.),mask);
  link[i]=atomicExch(head+h,i);
}
extern "C" __global__ void sweep(const double* v,const int* head,const int* link,
 const unsigned char* prev,unsigned char* curr,const long long* indices,int n,int mask,int indirect){
  int k=blockDim.x*blockIdx.x+threadIdx.x;
  if(k>=n)return;
  int i=indirect?(int)indices[k]:k;
  if(prev[i]){curr[i]=prev[i];return;}
  const double* p=v+3LL*i;
  // Each half-mm index interval is a conservative superset of the radius query.
  int x0=__double2int_rd(p[0]*2.-.40001),x1=__double2int_rd(p[0]*2.+.40001);
  int y0=__double2int_rd(p[1]*2.-.40001),y1=__double2int_rd(p[1]*2.+.40001);
  int z0=__double2int_rd(p[2]*2.-.40001),z1=__double2int_rd(p[2]*2.+.40001);
  bool wait=false;
  for(int x=x0;x<=x1;x++) for(int y=y0;y<=y1;y++) for(int z=z0;z<=z1;z++){
    int h=binhash(x,y,z,mask);
    for(int j=head[h];j>=0;j=link[j]){
      if(j>=i||prev[j]==2)continue;
      const double* q=v+3LL*j;
      double a=p[0]-q[0],b=p[1]-q[1],c=p[2]-q[2];
      if((a*a+b*b)+c*c<=.2*.2){
        if(prev[j]==1){curr[i]=2;return;}
        wait=true;
      }
    }
  }
  curr[i]=wait?0:1;
}
"""
class Ordered:
    def __init__(self,folder):
        torch.cuda.init();torch.empty(1,device='cuda')
        self.driver=C.CDLL('libcuda.so.1')
        self.module=C.c_void_p()
        with patch.object(knn,'KERNEL',PROGRAM):
            code,self.key=nv.ptx(folder,torch)
        self.check(self.driver.cuModuleLoadData(C.byref(self.module),C.c_char_p(code)))
        self.functions={}
        for name in ['build','sweep']:
            f=C.c_void_p();self.check(self.driver.cuModuleGetFunction(C.byref(f),self.module,name.encode()))
            self.functions[name]=f
    def check(self,x):
        if x:raise RuntimeError('CUDA driver returned '+str(x))
    def launch(self,name,n,*values):
        args=[C.c_void_p(x.data_ptr()) if torch.is_tensor(x) else C.c_int(int(x)) for x in values]
        params=(C.c_void_p*len(args))(*[C.addressof(x) for x in args])
        stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name],(n+127)//128,1,1,128,1,1,0,stream,params,None))
    def __call__(self,data,r):
        if r!=.2 or data.dtype!=np.float64 or data.shape!=(len(data),3) or not 0<len(data)<2**30:raise ValueError('invalid point array')
        n=len(data)
        X=torch.from_numpy(np.ascontiguousarray(data)).cuda()
        if not bool(torch.isfinite(X).all()) or X.abs().max().item()>1e8:raise ValueError('unsafe coordinates')
        b=2**min(27,max(10,(n-1).bit_length()))
        head=torch.full((b,),-1,dtype=torch.int32,device='cuda')
        link=torch.empty(n,dtype=torch.int32,device='cuda')
        self.launch('build',n,X,head,link,n,b-1)
        state=torch.zeros(n,device='cuda',dtype=torch.uint8)
        ids=torch.zeros(1,dtype=torch.int64,device='cuda')
        m=n;history=[]
        for step in range(256):
            next_state=state.clone() if step else torch.empty_like(state)
            self.launch('sweep',m,X,head,link,state,next_state,ids,m,b-1,int(step>0))
            state=next_state
            ids=torch.nonzero(state==0,as_tuple=True)[0].contiguous()
            if len(ids)>=m:raise ArithmeticError('invalid non-decreasing pass')
            m=len(ids);history.append(m)
            if m==0:
                if n>20000:print('GPU_PRIORITY',n,history,flush=True)
                return (state==1).cpu().numpy()
        raise RuntimeError('Unresolved priority chain, use CPU reference')
def kernel(folder):
    engine=Ordered(folder)
    return engine,dict(compiler_key=engine.key,backend='synchronous priority GPU',device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),knn=nv.ptx(folder,torch)[1])
def fast_shuffle(data,rng):
    t=perf_counter()
    ids=np.arange(len(data),dtype=np.int64)
    rng.shuffle(ids,axis=0)
    arr=np.ascontiguousarray(data[ids])
    print('INDEX_SHUFFLE',len(ids),perf_counter()-t,flush=True)
    return arr

def check_geometry(mask):
    cpu.check_geometry(mask)
    for seed,n in [(23,2803),(601,3007),(607,19)]:
        x=np.random.default_rng(seed).normal(size=(n,3))
        a=x.copy();np.random.default_rng(seed).shuffle(a,axis=0)
        b=fast_shuffle(x,np.random.default_rng(seed))
        np.testing.assert_array_equal(a,b)
def additional_validation(mask,dir0):
    prior,_=cpu.kernel(dir0/'baseline')
    g=np.random.default_rng(601)
    for x in [g.normal(size=(400000,3))*4.,g.uniform(-2.,2.,(160000,3)),
              np.column_stack([np.arange(101)*.19,np.zeros((101,2))]),
              np.repeat(g.normal(size=(20000,3)),4,axis=0)]:
        np.testing.assert_array_equal(prior(x,.2),mask(x,.2))
def vendor(source,workers):
    script=cpu.vendor(source,workers)
    target="    nn_engine = skln.NearestNeighbors(n_neighbors=1, radius=thresh, algorithm='kd_tree', n_jobs=-1)"
    mix='    shuffle_rng.shuffle(data_pcd, axis=0)'
    if script.count(target)!=1 or script.count(mix)!=1:raise ValueError('Unexpected pinned evaluator')
    return script.replace(target,"    nn_engine = _r10_nn()").replace(mix,"    data_pcd = _r10_shuffle(data_pcd, shuffle_rng)")
def evidence(out):
    diag=read_json(out/'dtueval-trace.json')
    rec=read_json(out/'metrics.json')
    if diag['metrics_sha256']!=sha(out/'metrics.json'):raise ValueError('Changed metrics')
    return dict(inputs=rec['inputs'],raw=diag['raw_sample_count'],
                arrays={k:diag[k] for k in dc.ARRAYS},metrics={k:rec[k] for k in dc.METRICS})


def score(a):
    import open3d, scipy, sklearn
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    t0=perf_counter();times={}
    if sha(a.eval_script)!=mm.EVALUATOR:raise ValueError('Incorrect pinned evaluator')
    src=vendor(a.eval_script.read_text(encoding='utf8'),a.workers)
    mask,native=kernel(out/'native')
    check_geometry(mask)
    if a.reference:additional_validation(mask,out)
    times['build_and_test']=perf_counter()-t0
    spec=dict(runner=sha(__file__),sampler=sha(sf.__file__),evaluator=mm.EVALUATOR,
              compiler_key=native,source=sha(cpu.__file__),engine=sha(nv.__file__),cuda=sha(knn.__file__),numpy=np.__version__,scipy=scipy.__version__,
              sklearn=sklearn.__version__,open3d=open3d.__version__,python=sys.version.split()[0])
    reference=None
    if a.reference:
        reference=evidence(a.reference)
        if read_json(a.reference/'dtueval-trace.json')['mode'] not in ('live','block','official','r6_ordered_grid_cuda'):
            raise ValueError('Expected earlier pinned evaluator reference')
    else:
        validated=read_json(a.validated_by/'validation.json')
        if (validated['adapter']!=spec or validated['exact'] is not True or
                validated['measured']!=evidence(a.validated_by)):
            raise ValueError('Require a successful exact regression from this adapter')
    if (out/'metrics.json').exists():
        record=mm.evaluate(a.mesh,a.dataset,a.eval_script,a.scan,out,a.workers,seed=a.seed)
        diag=read_json(out/'dtueval-trace.json')
        if diag['adapter']!=spec:raise ValueError('Different adapter in output')
    else:
        diag={}
        def sample(vertices,triangles):
            t=perf_counter();arr=sf.sample(vertices,triangles)
            times['sample']=perf_counter()-t
            print('SAMPLED',len(arr),times['sample'],flush=True)
            return arr
        def keep(data,thresh):
            t=perf_counter();result=mask(data,thresh)
            times['radius']=perf_counter()-t
            print('SUPPRESSED',len(data),int(result.sum()),times['radius'],flush=True)
            return result
        def observed(path,run_name):
            if run_name!='__main__' or Path(path).resolve()!=a.eval_script.resolve():
                raise ValueError('Unexpected run path')
            state=dict(__name__=run_name,__file__=str(path),_r6_keep=keep,_r6_sample=sample,_r10_nn=lambda:nv.Engine('cuda',out),_r10_shuffle=fast_shuffle)
            exec(compile(src,str(path),'exec'),state)
            diag.update({k:dc.fingerprint(state[k]) for k in dc.ARRAYS})
            diag['raw_sample_count']=len(state['data_pcd'])
            return state
        with patch.object(runpy,'run_path',observed):
            record=mm.evaluate(a.mesh,a.dataset,a.eval_script,a.scan,out,a.workers,seed=a.seed)
        times['total']=perf_counter()-t0
        diag.update(metrics_sha256=sha(out/'metrics.json'),inputs=record['inputs'],mode='r10_prioritized_gpu',
             adapter=spec,native=native,workers=a.workers,time_s=times,derived_evaluator=hashlib.sha256(src.encode()).hexdigest(),
             validation_source=sha(a.validated_by/'validation.json') if a.validated_by else None,
             note='Pinned CPU sampling, identical index shuffle, synchronous CUDA thinning and double precision KNN, original masking and reduction.')
        write_json(out/'dtueval-trace.json',diag)
    assert len(read_json(out/'knn-cost.json'))==2
    result=evidence(out)
    if reference is not None:
        exact=reference==result
        write_json(out/'validation.json',dict(adapter=spec,reference=reference,measured=result,exact=exact))
        print('REGRESSION',exact,{k:reference[k]==result[k] for k in result},flush=True)
        if not exact:
            raise ValueError('Do not accept accelerated metrics: failed reference equality')
    print('FINISH',a.scan,record['chamfer_mm'],diag['time_s'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['out','mesh','dataset','eval-script']:
        p.add_argument('--'+name,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--reference',type=Path)
    g.add_argument('--validated-by',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--scan',type=int,required=True,choices=[24,37,40,106])
    p.add_argument('--seed',type=int,default=23)
    a=p.parse_args()
    if a.workers<1:p.error('Set a positive worker count')
    for k in [a.out,a.mesh,a.dataset,a.eval_script,a.reference,a.validated_by]:
        if k is not None and ROOT not in k.resolve().parents:
            p.error('Use only the authorized VRLab root')
    if any(k is not None and (a.out.resolve()==k.resolve() or k.resolve() in a.out.resolve().parents)
           for k in [a.reference,a.validated_by,a.dataset]):
        p.error('Choose an independent output')
    with stability.writer(a.out):score(a)


if __name__=='__main__':
    main()


