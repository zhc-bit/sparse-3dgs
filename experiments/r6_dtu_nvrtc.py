"""Exact DTU acceleration. Require a same-backend bytewise three-array regression.

Pass the same arguments as r6_dtu_exact plus --backend cpu or cuda.
CUDA computes full distances including all outliers. The CPU implementation
uses cKDTree for exact neighbours and the original double precision sum order.
"""
import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np

from e1.io import read_json,sha,write_json
from . import r6_dtu_exact as base
from . import dtu_knn_cuda as gpu


def ptx(cache,torch):
    import os,ctypes as c,hashlib
    cuda=Path(os.environ['R2'])/'cuda118'
    nv=c.CDLL(str(next((cuda/'lib64').glob('libnvrtc.so*'))))
    arch='compute_%s%s'%torch.cuda.get_device_capability()
    opts=(c.c_char_p*2)(b'--fmad=false',('--gpu-architecture='+arch).encode())
    def check(status):
        if status:raise ValueError('nvrtc '+str(status))
    program=c.c_void_p()
    check(nv.nvrtcCreateProgram(c.byref(program),gpu.KERNEL.encode(),b'nearest.cu',0,None,None))
    try:
        check(nv.nvrtcCompileProgram(program,2,opts))
        size=c.c_size_t()
        check(nv.nvrtcGetPTXSize(program,c.byref(size)))
        p=c.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(program,p))
        key=hashlib.sha256(p.raw).hexdigest()
        cache.mkdir(exist_ok=True,parents=True)
        (cache/(key+'.ptx')).write_bytes(p.raw)
        return p.raw,key
    finally:nv.nvrtcDestroyProgram(c.byref(program))

gpu.ptx=ptx

class Engine:
    def __init__(self,mode,folder):
        self.mode=mode
        self.n_jobs=1
        self.calls=[]
        self.folder=Path(folder)
        self.device=gpu.Nearest(self.folder/'ptx') if mode=='cuda' else None

    def fit(self,points):
        self.start=perf_counter()
        self.ref=np.ascontiguousarray(points,dtype=np.float64)
        if not np.isfinite(self.ref).all() or not len(self.ref):
            raise ValueError('Missing or invalid KNN source')
        return self

    def kneighbors(self,query,n_neighbors,return_distance):
        if n_neighbors!=1 or not return_distance:
            raise ValueError('Unexpected pinned evaluation query')
        q=np.ascontiguousarray(query,dtype=np.float64)
        if not np.isfinite(q).all() or not len(q):
            raise ValueError('Missing or invalid KNN target')
        if self.device is None:
            from scipy.spatial import cKDTree
            tree=cKDTree(self.ref,leafsize=24,balanced_tree=True,compact_nodes=True)
            d=np.empty(len(q))
            ids=np.empty(len(q),np.intp)
            for i in range(0,len(q),262144):
                s=slice(i,min(i+262144,len(q)))
                _,idx=tree.query(q[s],k=1,eps=0.,workers=self.n_jobs)
                ids[s]=idx
                x,y,z=(self.ref[idx]-q[s]).T
                d[s]=np.sqrt((x*x+y*y)+z*z)
            indices=ids[:,None]
        else:
            # The authenticated metric code never uses neighbour IDs.
            # Infinity preserves distances outside the twenty-mm metric cut.
            d=self.device.query(self.ref,q,cutoff=float('inf'))
            indices=None
        if not np.isfinite(d).all():raise ValueError('Incomplete distance result')
        self.calls.append(dict(source=len(self.ref),query=len(q),seconds=perf_counter()-self.start,
                               over_20=int((d>=20).sum()),backend=self.mode,
                               ptx=self.device.key if self.device else None))
        print('KNN',self.calls[-1],flush=True)
        write_json(self.folder/'knn-cost.json',self.calls)
        return d[:,None],indices


def check_adapter(a):
    a.out.mkdir(exist_ok=True,parents=True)
    spec=dict(driver=sha(__file__),base=sha(base.__file__),kernel=sha(gpu.__file__),
              mode=a.backend,workers=a.workers)
    if a.backend=='cuda':
        import torch
        spec.update(torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                    ptx=gpu.ptx(a.out/'ptx',torch)[1])
    if a.validated_by:
        approval=read_json(a.validated_by/'knn-validation.json')
        if (approval['spec']!=spec or not approval['exact'] or
                approval['comparison']!=sha(a.validated_by/'validation.json')):
            raise ValueError('This KNN adapter has not passed the reference regression')
    marker=a.out/'knn-adapter.json'
    if marker.exists():
        if read_json(marker)!=spec:raise ValueError('Different KNN backend or workers')
    elif (a.out/'metrics.json').exists():
        raise ValueError('Use a new output folder for a different evaluator')
    else:
        write_json(marker,spec)
    parent=base.vendor
    def vendor(source,workers):
        script=parent(source,workers)
        target="    nn_engine = skln.NearestNeighbors(n_neighbors=1, radius=thresh, algorithm='kd_tree', n_jobs=-1)"
        if script.count(target)!=1 or any(script.count(k)!=1 for k in ['idx_d2s','idx_s2d']):
            raise ValueError('Unexpected KNN interface in official script')
        repl=("    from experiments.r6_dtu_nvrtc import Engine\n"
              +"    nn_engine = Engine("+repr(a.backend)+","+repr(str(a.out.resolve()))+")")
        return script.replace(target,repl)
    with patch.object(base,'vendor',vendor):
        base.score(a)
    if len(read_json(a.out/'knn-cost.json'))!=2:raise ValueError('Incomplete directional calls')
    diag=read_json(a.out/'dtueval-trace.json')
    diag.update(mode='r6_ordered_grid_'+a.backend,knn=spec,
                note='Ordered grid and untruncated double precision KNN. Original shuffle, masking, reduction and visualization.')
    write_json(a.out/'dtueval-trace.json',diag)
    if a.reference:
        comp=read_json(a.out/'validation.json')
        if not comp['exact'] or comp['measured']!=comp['reference']:
            raise ValueError('KNN regression failed')
        write_json(a.out/'knn-validation.json',dict(spec=spec,exact=True,comparison=sha(a.out/'validation.json')))
        print('KNN_REFERENCE_IDENTICAL',a.backend,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['mesh','dataset','out','eval-script']:
        p.add_argument('--'+name,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--reference',type=Path)
    g.add_argument('--validated-by',type=Path)
    p.add_argument('--scan',type=int,choices=[24,37,40,106],required=True)
    p.add_argument('--backend',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=23)
    a=p.parse_args()
    if a.workers<1:p.error('Positive worker count required')
    for k in [a.out,a.mesh,a.dataset,a.eval_script,a.reference,a.validated_by]:
        if k is not None and base.ROOT not in k.resolve().parents:
            p.error('Use the authorized VRLab root')
    if any(k is not None and (a.out.resolve()==k.resolve() or k.resolve() in a.out.resolve().parents)
           for k in [a.reference,a.validated_by,a.dataset]):
        p.error('Use an independent output')
    with base.stability.writer(a.out):check_adapter(a)


if __name__=='__main__':
    main()



