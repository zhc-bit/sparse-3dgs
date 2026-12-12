"""R6 pinned DTU evaluator with exact in-process sampling and greedy thinning.

Identical equations, point order and fixed seed. The adapter replaces only the
mesh sampling and suppression blocks of a hash-pinned evaluator in memory.
Leave the original shuffle, masking, distances, reduction and PLY export intact.
Run a byte-level regression against an existing official trace before bulk use.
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
NATIVE=r"""
#include <cstdint>
#include <cmath>
#include <vector>
#include <limits>
#include <algorithm>
extern "C" int64_t suppress(const double* X, int64_t n, unsigned char* take) {
  if(n<=0 || n>std::numeric_limits<int32_t>::max())return -1;
  try {
    // Width 0.5 mm is a binary-exact length. A radius-0.2 ball intersects
    // at most two bins on each axis. Hash collisions only cause additional
    // exact distance checks; they cannot drop an entry.
    uint64_t buckets=1024;
    while(buckets<uint64_t(n/2) && buckets < (uint64_t(1)<<26))buckets*=2;
    std::vector<int32_t> heads(buckets,-1),prev(n);
    auto index=[buckets](int64_t x,int64_t y,int64_t z)->uint64_t{
       uint64_t h=uint64_t(x)*11400714819323198485ull
          ^ uint64_t(y)*14029467366897019727ull ^ uint64_t(z)*1609587929392839161ull;
       return (h^(h>>32))&(buckets-1);
    };
    int64_t total=0;
    const double rr=.2*.2;
    for(int64_t i=0;i<n;i++){
      const double* p=X+3*i;
      int64_t k[3],other[3];
      for(int a=0;a<3;a++){
         double s=p[a]*2.;
         k[a]=int64_t(std::floor(s));
         double u=s-double(k[a]);
         // Conservative extra room affects bucket enumeration only.
         other[a]=k[a]+(u<.40001?-1:(u>.59999?1:0));
      }
      bool ok=true;
      for(int a=0;a<=(k[0]!=other[0])&&ok;a++)
        for(int b=0;b<=(k[1]!=other[1])&&ok;b++)
          for(int c=0;c<=(k[2]!=other[2])&&ok;c++){
            uint64_t hash=index(a?other[0]:k[0],b?other[1]:k[1],c?other[2]:k[2]);
            for(int32_t j=heads[hash];j>=0;j=prev[j]){
              const double* q=X+3*int64_t(j);
              double dx=p[0]-q[0],dy=p[1]-q[1],dz=p[2]-q[2];
              if((dx*dx+dy*dy)+dz*dz<=rr){ok=false;break;}
            }
          }
      take[i]=ok;
      if(ok){
        uint64_t hash=index(k[0],k[1],k[2]);
        prev[i]=heads[hash];heads[hash]=int32_t(i);total++;
      }
    }
    return total;
  } catch (...) {return -2;}
}
"""


def kernel(folder):
    compiler=shutil.which('c++') or shutil.which('g++')
    if not compiler:raise RuntimeError('Select an existing C++ compiler')
    ident=hashlib.sha256(NATIVE.encode()+subprocess.check_output([compiler,'--version'])).hexdigest()
    folder=folder/ident;folder.mkdir(exist_ok=True,parents=True)
    path=folder/('radius.exe' if os.name=='nt' else 'radius.so')
    if not path.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            root=Path(tmp).resolve();src=root/'suppress.cc';obj=root/path.name
            src.write_text(NATIVE+("""
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <io.h>
int main(int argc,char** argv){
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
    int n=std::atoi(argv[1]);std::vector<double> x(3*n);std::vector<unsigned char> out(n);
    if(std::fread(x.data(),sizeof(double),3*n,stdin)!=size_t(3*n))return 2;
    if(suppress(x.data(),n,out.data())<0)return 1;
    return std::fwrite(out.data(),1,n,stdout)==size_t(n)?0:3;
}
""" if os.name=='nt' else ''),encoding='ascii')
            flags=['-static'] if os.name=='nt' else ['-fPIC','-shared']
            env=dict(os.environ,TMPDIR=str(root),TEMP=str(root),TMP=str(root))
            subprocess.run([compiler,'-std=c++11','-O3','-ffp-contract=off',*flags,
                            src.name,'-o',obj.name],cwd=root,env=env,check=True)
            os.replace(obj,path)
    if os.name!='nt':
        fn=C.CDLL(str(path.resolve())).suppress
        fn.argtypes=[C.c_void_p,C.c_int64,C.c_void_p]
        fn.restype=C.c_int64
    def mask(data,r):
        if r!=.2 or data.ndim!=2 or data.shape[1]!=3 or data.dtype!=np.float64:
            raise ValueError('Unregistered suppression input')
        x=np.ascontiguousarray(data)
        if not np.isfinite(x).all() or x.min() < -1.e8 or x.max()>1.e8:
            raise ValueError('Invalid metric coordinates')
        if os.name=='nt':
            output=subprocess.check_output([str(path.resolve()),str(len(x))],input=x.tobytes())
            return np.frombuffer(output,dtype=np.bool_)
        out=np.empty(len(x),np.uint8)
        count=fn(x.ctypes.data,len(x),out.ctypes.data)
        if count<=0 or count!=int(out.sum()):raise RuntimeError('Radius suppression failed')
        return out.view(np.bool_)
    return mask,dict(compiler_key=ident,binary=sha(path))


def check_geometry(mask):
    from sklearn.neighbors import NearestNeighbors
    rng=np.random.default_rng(23)
    cloud=np.vstack([rng.normal(size=(1200,3))*.7,
        [[0,0,0],[.2,0,0],[.4,0,0],[.2,0,0],[.20000000001,0,0],
         [-.1,-.1,0.],[.1,-.1,0.],[.5,1,0],[.3,1,0],[.499999999,1,0]]])
    for seed in (23,137):
        d=np.random.default_rng(seed).permutation(cloud)
        nn=NearestNeighbors(n_neighbors=1,radius=.2,algorithm='kd_tree',n_jobs=1).fit(d)
        keep=np.ones(len(d),bool)
        for i,nbr in enumerate(nn.radius_neighbors(d,radius=.2,return_distance=False)):
            if keep[i]:
                keep[nbr]=False
                keep[i]=True
        np.testing.assert_array_equal(mask(d,.2),keep)


def vendor(source,workers):
    if hashlib.sha256(source.encode()).hexdigest()!=mm.EVALUATOR:
        raise ValueError('Unrecognized evaluator')
    begin=source.index('        tri_vert = vertices[triangles]')
    end=source.index("    elif args.mode == 'pcd':",begin)
    src=(source[:begin]+"        pbar.update(1)\n        pbar.set_description('vectorized sample')\n"
        +"        data_pcd = _r6_sample(vertices, triangles)\n"+source[end:])
    start=src.index('    nn_engine.fit(data_pcd)')
    stop=src.index('    data_down = data_pcd[mask]',start)
    return (src[:start]+"    nn_engine.n_jobs = "+str(int(workers))+"\n"
            +"    mask = _r6_keep(data_pcd, thresh)\n"+src[stop:])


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
    times['build_and_test']=perf_counter()-t0
    spec=dict(runner=sha(__file__),sampler=sha(sf.__file__),evaluator=mm.EVALUATOR,
              compiler_key=native['compiler_key'],numpy=np.__version__,scipy=scipy.__version__,
              sklearn=sklearn.__version__,open3d=open3d.__version__,python=sys.version.split()[0])
    reference=None
    if a.reference:
        reference=evidence(a.reference)
        if read_json(a.reference/'dtueval-trace.json')['mode'] not in ('live','block','official'):
            raise ValueError('Expected an independent unmodified sampler reference')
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
            state=dict(__name__=run_name,__file__=str(path),_r6_keep=keep,_r6_sample=sample)
            exec(compile(src,str(path),'exec'),state)
            diag.update({k:dc.fingerprint(state[k]) for k in dc.ARRAYS})
            diag['raw_sample_count']=len(state['data_pcd'])
            return state
        with patch.object(runpy,'run_path',observed):
            record=mm.evaluate(a.mesh,a.dataset,a.eval_script,a.scan,out,a.workers,seed=a.seed)
        times['total']=perf_counter()-t0
        diag.update(metrics_sha256=sha(out/'metrics.json'),inputs=record['inputs'],mode='r6_vectorized_grid',
             adapter=spec,native=native,workers=a.workers,time_s=times,derived_evaluator=hashlib.sha256(src.encode()).hexdigest(),
             validation_source=sha(a.validated_by/'validation.json') if a.validated_by else None,
             note='Pinned source with faster face sampling and ordered radius suppression. Official KNN and reduction unchanged.')
        write_json(out/'dtueval-trace.json',diag)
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
