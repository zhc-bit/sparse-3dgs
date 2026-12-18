"""Read-only proof. Only add new archives under R42. Input caches are never changed."""
from . import r42_lossless as v
from pathlib import Path
import numpy as np
import os, hashlib, json, re, sys, time, argparse, tempfile, ctypes, subprocess, zlib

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
    with tempfile.TemporaryDirectory(dir=v.BACKUP) as td:
        obj=Path(td)/'locate.so'
        subprocess.run(['cc','-O3','-x','c','-fPIC','-shared','-o',str(obj),'-'],
                       input=SOURCE.encode(),check=True,env=dict(os.environ,TMPDIR=td))
        fn=ctypes.CDLL(str(obj)).locate
        fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int64]*3;fn.restype=ctypes.c_int64
        return fn

def install(dest,write):
    assert dest.parent.resolve(strict=True)==dest.parent and v.BACKUP in dest.parents
    assert not dest.exists() and not dest.is_symlink()
    with v.temp(dest) as f:
        tmp=Path(f.name);write(f);f.flush();os.fsync(f.fileno())
    v.safeinstall(tmp,dest)

def store(dest,record):
    data=(json.dumps(record,indent=2,sort_keys=True)+'\n').encode()
    if not dest.exists():install(dest,lambda f:f.write(data))
    assert v.checked(dest).read_bytes()==data

def backup():
    assert v.W.resolve(strict=True)==v.W and v.BACKUP.resolve()==v.BACKUP
    v.BACKUP.mkdir(exist_ok=True)
    for code in [Path(v.__file__),Path(__file__)]:
        dest=v.BACKUP/code.name
        if not dest.exists():install(dest,lambda f:f.write(v.checked(code).read_bytes()))
        assert v.sha(v.checked(dest))==v.sha(code)

def build(z,m,b,rec):
    xyz,ids=v.resample(m,rec);mask=np.zeros(len(xyz),dtype='u1')
    rgb=np.empty((rec['rgb_rows'],3),dtype='u1');loc=locator()
    class Sink:
        i=0;j=0;head=None
        def write(self,part):
            if self.head is None:
                self.head=np.frombuffer(part,dtype='u1')
                assert part.endswith(b'end_header\n')
                return
            data=np.frombuffer(part,dtype='u1').reshape(-1,27)
            i=loc(xyz.ctypes.data,ids.ctypes.data,data.ctypes.data,mask.ctypes.data,len(xyz),len(data),self.i)
            if i<0:raise ValueError('Mismatch at retained sample '+str(self.j-i-1))
            self.i=i;rgb[self.j:self.j+len(data)]=data[:,24:];self.j+=len(data)
    sink=Sink();q=rec['v1']
    assert v.verify(z,sink)==(q['sha256'],q['bytes'])
    assert sink.j==len(rgb)==mask.sum()
    payload=b/'payload.npz'
    install(payload,lambda f:np.savez_compressed(f,header=sink.head,rgb=rgb,bits=np.packbits(mask)))
    proof=dict(inputs=rec,digest=v.sha(payload),size=payload.stat().st_size,
        versions=dict(open3d=v.o3d.__version__,python=sys.version,numpy=np.__version__,zlib=zlib.ZLIB_RUNTIME_VERSION),
        tool=v.sha(Path(__file__)),decoder=v.sha(Path(v.__file__)),
        instructions=['python','-B',str(v.BACKUP/'r42_lossless.py'),'--arm',rec['arm'],'--scan',str(rec['scan']),'--restore-v1'])
    store(b/'payload.json',proof)

def proof(arm,n):
    begin=time.monotonic()
    p,z,r,m,b,rec=v.context(arm,n)
    assert not p.exists() and not p.is_symlink()
    stamp=v.sig(z);q=rec['v1']
    assert stamp[0]==q['packed_bytes'] and v.sha(z)==q['compressed']
    b.mkdir(parents=True,exist_ok=True)
    print('CHECK6',arm,n,stamp[0],rec['raw'],rec['rgb_rows'],flush=True)
    if not (b/'payload.json').exists():build(z,m,b,rec)
    u=json.loads(v.checked(b/'payload.json').read_text())
    assert u['decoder']==v.sha(v.checked(v.BACKUP/'r42_lossless.py'))
    assert u['digest']==v.sha(v.checked(b/'payload.npz'))
    assert (b/'payload.npz').stat().st_size==u['size']<stamp[0]
    with z.open('rb') as orig:digests=v.extract(b,m,rec,against=orig)
    assert v.sig(z)==stamp and v.context(arm,n)[-1]==rec
    proof=dict(archive=str(z),stamp=stamp,hashes=digests,payload=u['digest'],receipt=v.sha(b/'payload.json'),
               delta=stamp[0]-u['size'],full_compare=True)
    store(b/'verified.json',proof)
    print('PROOF6',arm,n,stamp[0],u['size'],proof['delta'],v.sha(b/'verified.json'),round(time.monotonic()-begin,2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',required=True);ap.add_argument('--scan',type=int,required=True)
    a=ap.parse_args();assert __debug__;backup();proof(a.arm,a.scan)
