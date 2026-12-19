"""Exact deterministic storage of ten redundant R4 D2S visualizations.
Recovery: python -B -m experiments.r44_recoverviz restore --slot N  (0..9).
The original sampler code is embedded. No network, no GPU, no eval scores.
"""
from . import r44_cold as C,r44_coldviz as V
import os,hashlib,sys,json,ctypes,subprocess,tempfile,zlib,argparse,re
from pathlib import Path
import numpy as np
import open3d as o3d
HOME=C.ROOT/'sparse-round44/job-18193332/reports/viz4-recovery'
MAN='044fb8ff8265c5e01a760d1035cbabfdc3bd4c7ce2590c8ffe5e4c8ee43a1e5a'
def pattern(nx,ny,block=100000):
    if nx==0 or ny==0:return
    total=(nx+1)*(ny+1)
    for j in range(0,total,block):
        i=np.arange(j,min(j+block,total),dtype=np.int64)
        x=(i//(ny+1)+.5)/nx;y=(i%(ny+1)+.5)/ny
        take=x+y<1
        if take.any():yield x[take],y[take]


def sample(vertices,faces):
    tri=vertices[faces];a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0]
    ar=np.linalg.norm(np.cross(a,b),axis=1);use=ar>0
    if not use.any():raise ValueError("No positive-area triangle")
    origin=tri[use,0];a=a[use];b=b[use]
    la=np.linalg.norm(a,axis=1);lb=np.linalg.norm(b,axis=1)
    spacing=.2*np.sqrt(la*lb/ar[use])
    bins=np.column_stack((np.floor(la/spacing),np.floor(lb/spacing))).astype(np.int64)
    pairs,inverse=np.unique(bins,axis=0,return_inverse=True);inverse=inverse.reshape(-1)
    lengths=np.array([sum(len(x) for x,_ in pattern(int(nx),int(ny))) for nx,ny in pairs],dtype=np.int64)
    offsets=len(vertices)+np.r_[0,np.cumsum(lengths[inverse])]
    output=np.empty((int(offsets[-1]),3),np.float64);output[:len(vertices)]=vertices
    order=np.argsort(inverse,kind="stable");stops=np.r_[0,np.cumsum(np.bincount(inverse))]
    for k,(nx,ny) in enumerate(pairs):
        if not lengths[k]:continue
        ids=order[stops[k]:stops[k+1]];written=0
        for x,y in pattern(int(nx),int(ny)):
            width=len(x);batch=max(1,100000//width);local=np.arange(width)
            for j in range(0,len(ids),batch):
                m=ids[j:j+batch]
                data=a[m,None,:]*x[None,:,None]+b[m,None,:]*y[None,:,None]+origin[m,None,:]
                output[offsets[m,None]+written+local]=data
            written+=width
        if written!=lengths[k]:raise ValueError("Changed sampling grid")
    return output



SOURCE=r"""
#include <stdint.h>
#include <string.h>
int64_t locate(const unsigned char* xyz,const int64_t* ids,const unsigned char* src,
 unsigned char* mask,int64_t n,int64_t m,int64_t i){
 for(int64_t j=0;j<m;++j){
  while(i<n && memcmp(xyz+24*ids[i],src+27*j,24)!=0)++i;
  if(i==n)return -1-j;
  mask[i++]=1;
 }
 return i;
}"""

def locator():
    with tempfile.TemporaryDirectory(dir=HOME) as td:
        obj=Path(td)/'locate.so'
        subprocess.run(['cc','-O3','-x','c','-fPIC','-shared','-o',str(obj),'-'],
                       input=SOURCE.encode(),check=True,env=dict(os.environ,TMPDIR=td))
        fn=ctypes.CDLL(str(obj)).locate
        fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int64]*3;fn.restype=ctypes.c_int64
        return fn


def inputs(p):
    old,receipt=C.names(p)
    a=json.loads(receipt.read_bytes());assert a['original']==str(p.relative_to(C.ROOT)) and a['format']=='VRARC01'
    mesh=C.safe(p.parent/'mesh-in-dtu-mm.ply');trace=C.safe(p.parent/'dtueval-trace.json')
    doc=json.loads(trace.read_bytes());raw=doc['raw_sample_count'];assert 0<raw<200000000
    ident=dict(old_receipt=C.sha(receipt),original=a['raw'],prev=a['archive'],raw=raw,prevsize=a['stored'],
            nbytes=a['signature'][2],mesh=C.sha(mesh),trace=C.sha(trace),metrics=C.sha(C.safe(p.parent/'metrics.json')),
            orig=str(p.relative_to(C.ROOT)))
    return old,mesh,ident
def positions(mesh,needed):
    a=o3d.io.read_triangle_mesh(str(mesh))
    xyz=sample(np.asarray(a.vertices),np.asarray(a.triangles));del a
    assert xyz.dtype.str=='<f8' and xyz.flags.c_contiguous and len(xyz)==needed
    order=np.arange(len(xyz),dtype='i8');np.random.default_rng(23).shuffle(order,axis=0)
    return xyz,order
def payload(old,mesh,q,target):
    assert C.sha(old)==q['prev']
    xyz,ids=positions(mesh,q['raw']);flags=np.zeros(len(xyz),'u1');loc=locator()
    class Match:
        header=b'';carry=b'';i=0;j=0
        def write(self,b):
            if not self.header:
                k=b.index(b'end_header\n')+11
                self.header=b[:k];b=b[k:]
                assert self.header.startswith(b'ply\nformat binary_little_endian 1.0\n')
                n=int(re.search(br'\nelement vertex (\d+)\n',self.header).group(1))
                assert n*27+len(self.header)==q['nbytes'] and n<=len(xyz)
                self.rgb=np.empty((n,3),dtype='u1')
            data=self.carry+b
            n=len(data)//27
            x=np.frombuffer(data[:27*n],dtype='u1').reshape(-1,27)
            self.carry=data[27*n:]
            i=loc(xyz.ctypes.data,ids.ctypes.data,x.ctypes.data,flags.ctypes.data,len(xyz),n,self.i)
            if i<0:raise ValueError(('not deterministic',self.j-1-i))
            self.rgb[self.j:self.j+n]=x[:,24:]
            self.i=i;self.j+=n
    sink=Match()
    with old.open('rb') as f:assert C.decode(f,sink)==(q['original'],q['nbytes'])
    assert not sink.carry and sink.j==len(sink.rgb)==flags.sum()
    C.publish(target,lambda f:np.savez_compressed(f,header=np.frombuffer(sink.header,'u1'),rgb=sink.rgb,bits=np.packbits(flags)))
class Bytes:
    def __init__(self,target,mesh,q):
        with np.load(target,allow_pickle=False) as z:
            self.rgb=z['rgb'];self.carry=z['header'].tobytes()
            bits=np.unpackbits(z['bits'],count=q['raw']).astype(bool)
        assert bits.sum()==len(self.rgb) and self.rgb.shape[1:]==(3,)
        self.xyz,order=positions(mesh,q['raw'])
        self.ids=order[bits];self.i=0
    def read(self,n):
        rows=min((n-len(self.carry)+26)//27,len(self.ids)-self.i)
        sl=slice(self.i,self.i+rows);self.i+=rows
        x=np.empty((rows,27),'u1');x[:,:24]=self.xyz[self.ids[sl]].view('u1');x[:,24:]=self.rgb[sl]
        out=self.carry+x.tobytes()
        self.carry=out[n:];return out[:n]
def reproduce(target,mesh,q,old,output=None):
    obj=Bytes(target,mesh,q)
    original=old.open('rb') if old.exists() else None
    dig=hashlib.sha256()
    class Proof:
        count=0
        def write(self,b):
            if original:assert original.read(len(b))==b
            if output:assert output.write(b)==len(b)
            dig.update(b);self.count+=len(b)
    proof=Proof()
    try:
        assert C.encode(obj,proof,27)==(q['original'],q['nbytes'])
        assert proof.count==q['prevsize'] and dig.hexdigest()==q['prev']
        if original:assert original.read(1)==b''
    finally:
        if original:original.close()
def run(i,action):
    p=V.entries()[i];old,mesh,q=inputs(p);base=p.parent
    target=C.safe(base/(p.name+'.samples.npz'));report=C.safe(base/(p.name+'.samples.json'))
    if action=='restore':
        log=json.loads(report.read_bytes());assert log['inputs']==q and log['payload']==C.sha(target)
        if not old.exists():C.publish(old,lambda f:reproduce(target,mesh,q,old,f))
        C.confirm(p,not p.exists())
        print('RESTORED',i,q['original'],flush=True);return
    if action=='prove' and not target.exists():
        print('BUILD',i,q['raw'],q['prevsize'],flush=True);payload(old,mesh,q,target)
    src=C.sha(target);size=C.signature(target)[2];assert size<q['prevsize']
    sig=C.signature(old) if old.exists() else None
    reproduce(target,mesh,q,old)
    if not report.exists():
        assert action=='prove' and sig is not None
        meta=dict(inputs=q,payload=src,size=size,archive=sig,code=C.sha(Path(__file__)),tool=C.sha(Path(C.__file__)),
            numpy=np.__version__,open3d=o3d.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION,python=sys.version,index=i)
        C.publish(report,lambda f:f.write(json.dumps(meta,sort_keys=True).encode()))
    log=json.loads(report.read_bytes())
    assert log['payload']==C.sha(target)==src and log['inputs']==q==inputs(p)[2] and log['index']==i and log['size']==size
    if action=='release' and old.exists():
        assert log['code']==C.sha(Path(__file__)) and log['tool']==C.sha(Path(C.__file__))
        assert not p.exists() and log['archive']==sig==C.signature(old)
        assert C.sha(old)==q['prev'] and C.signature(old)==sig and C.safe(old)==old and old.parent==base
        old.unlink()
    print('VALID',i,action,int(old.exists()),q['prevsize'],size,q['prevsize']-size,C.sha(report),flush=True)
    return C.sha(report),q['prevsize']-size
def main():
    assert __debug__ and HOME.resolve()==HOME and C.ROOT in HOME.parents
    HOME.mkdir(parents=True,exist_ok=True)
    a=argparse.ArgumentParser();a.add_argument('action',choices=('prove','release','check','restore'))
    a.add_argument('--slot',type=int,choices=range(10));a.add_argument('--digest')
    args=a.parse_args()
    paths=V.entries();assert len(paths)==10
    if args.action=='restore':assert args.slot is not None;run(args.slot,'restore');return
    if args.action=='prove':
        assert MAN==hashlib.sha256(json.dumps([V.record(p) for p in paths]).encode()).hexdigest()
    if args.action=='release':
        assert args.slot is None
        sig=[C.sha(C.safe(p.with_name(p.name+'.samples.json'))) for p in paths]
        assert args.digest==hashlib.sha256(json.dumps(sig).encode()).hexdigest()
    ids=range(10) if args.slot is None else [args.slot]
    records,sizes=zip(*(run(i,args.action) for i in ids))
    print('PROOF4',args.action,len(records),sum(sizes),hashlib.sha256(json.dumps(records).encode()).hexdigest(),flush=True)
if __name__=='__main__':main()
