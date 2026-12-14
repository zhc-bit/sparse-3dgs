"""Lossless packing of completed R2 surface-v2 DTU color visualization caches only.
One separately verifiable equivalent copy per file. Never touch the actual meshes or scores.
The byte plane shuffle is bijective. A byte-identical streaming readback of the final
archive AND matching digest of the still-present original are required before compaction.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import NamedTemporaryFile
import os,struct,hashlib,json,zlib,re,argparse
import numpy as np
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
BASE=ROOT/'sparse-round2/job-911430/e2-surface-v2/e2'
JOB=ROOT/'sparse-round39/job-1494311'
BLOCK=27*(1<<18)
MAGIC=b'DTU6PL1\n'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(1<<22),b''):h.update(data)
    return h.hexdigest()
def sig(p):
    st=p.stat()
    assert p.resolve(strict=True)==p and p.is_file() and not p.is_symlink() and st.st_nlink==1
    return [st.st_size,st.st_dev,st.st_ino,st.st_mtime_ns]
def pack(src,f):
    h=hashlib.sha256();seen=0
    with src.open('rb') as r:
        header=b''
        for _ in range(32):
            header+=r.readline(256)
            if header.endswith(b'end_header\n'):break
        assert header.startswith(b'ply\nformat binary_little_endian 1.0\n')
        assert header.endswith(b'end_header\n') and len(header)<4096
        assert header.count(b'property double ')==3 and header.count(b'property uchar ')==3
        count=int(re.search(br'\nelement vertex (\d+)\n',header).group(1))
        assert len(header)+27*count==src.stat().st_size
        h.update(header);f.write(MAGIC);f.write(struct.pack('<I',len(header)));f.write(header)
        for raw in iter(lambda:r.read(BLOCK),b''):
            h.update(raw);seen+=len(raw)
            x=np.frombuffer(raw,dtype='u1').reshape(-1,27).T.copy()
            y=np.bitwise_xor(x[:,1:],x[:,:-1])
            x[:,1:]=y
            b=zlib.compress(x.tobytes(),2)
            f.write(struct.pack('<II',len(raw),len(b)));f.write(b)
    assert seen==27*count
    return h.hexdigest()
def verify(src,out=None):
    h=hashlib.sha256();size=0
    def add(x):
        nonlocal size
        size+=len(x);h.update(x)
        if out is not None:out.write(x)
    with src.open('rb') as f:
        assert f.read(8)==MAGIC
        sz,=struct.unpack('<I',f.read(4));assert 0<sz<=4096
        add(f.read(sz))
        for pair in iter(lambda:f.read(8),b''):
            n,m=struct.unpack('<II',pair);assert 0<n<=BLOCK and n%27==0 and 0<m<=BLOCK+65536
            obj=zlib.decompressobj();a=obj.decompress(f.read(m),n+1)
            assert len(a)==n and obj.eof and not obj.unused_data
            y=np.frombuffer(a,dtype='u1').reshape(27,-1)
            x=np.bitwise_xor.accumulate(y,axis=1,dtype=np.uint8)
            add(x.T.copy().tobytes())
    return h.hexdigest(),size
SCENES=(55,63,65,69,83,97)
GROUPS=('shared_native','full_spatial','depth_spatial','full_selected','depth_selected')
def validate(p):
    import math
    assert p.is_absolute() and p.parent.resolve(strict=True)==p.parent
    scan,typ,stage,arm,fn=p.relative_to(BASE).parts
    assert scan in ['scan'+str(n) for n in SCENES] and typ=='metrics'
    n=int(scan[4:]);assert stage in ('initial','final') and arm in GROUPS
    assert fn in [f'vis_{n:03d}_{t}.ply' for t in ('d2s','s2d')]
    out=p.parent
    for f in (out/'metrics.json',out/'producer.json',out/'coordinate-audit.json',out/'mesh-in-dtu-mm.ply'):
        assert f.resolve(strict=True)==f and f.is_file() and f.stat().st_size>0
    q=json.loads((out/'producer.json').read_text())
    m=json.loads((out/'metrics.json').read_text())
    assert q['stage']==stage and q['group']==arm and int(q['scan'])==n
    assert int(m['inputs']['scan'])==n and int(m['inputs']['seed'])==23
    assert len(m['inputs']['mesh'])==64 and math.isfinite(float(m['chamfer_mm']))
    return p.with_suffix('.ply.packed-v1'),p.with_suffix('.ply.packed-v1.json')
def safeinstall(tmp,dest):
    assert not dest.exists() and not dest.is_symlink() and tmp.parent==dest.parent
    os.link(tmp,dest);tmp.unlink()
    fd=os.open(str(dest.parent),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def temp(p):
    return NamedTemporaryFile(prefix=p.name+'.',suffix='.partial',dir=p.parent,delete=False)
def restore(p):
    z,r=validate(p)
    assert not p.exists() and not p.is_symlink()
    sig(z);sig(r);q=json.loads(r.read_text())
    assert q['source']==str(p) and q['compressed']==sha(z)
    with temp(p) as f:
        u=Path(f.name)
        assert verify(z,f)==(q['sha256'],q['bytes'])
        f.flush();os.fsync(f.fileno())
    assert sha(u)==q['sha256'];safeinstall(u,p)
    print('RESTORED',p,sha(p),flush=True)
def process(p,action):
    try:
        z,r=validate(p);stamp=sig(p);size=stamp[0]
        if not z.exists():
            assert not r.exists()
            with temp(z) as f:
                u=Path(f.name);digest=pack(p,f)
                f.flush();os.fsync(f.fileno())
            assert sig(p)==stamp
            assert (digest,size)==verify(u)
            if u.stat().st_size>=size:
                u.unlink();return 'unprofitable',0,0
            safeinstall(u,z)
        zs=sig(z);digest=sha(p)
        assert verify(z)==(digest,size)
        assert sig(p)==stamp and sig(z)==zs
        q=dict(source=str(p),sha256=digest,bytes=size,compressed=sha(z),packed_bytes=zs[0],archive=str(z),
               producer=sha(p.parent/'producer.json'),metrics=sha(p.parent/'metrics.json'),
               restore=['python','-B','-m','experiments.r39_store','--restore',str(p)])
        if not r.exists():
            with temp(r) as f:
                j=Path(f.name);f.write((json.dumps(q,indent=2)+'\n').encode());f.flush();os.fsync(f.fileno())
            safeinstall(j,r)
        sig(r);assert json.loads(r.read_text())==q
        assert sig(p)==stamp and sig(z)==zs and validate(p)==(z,r)
        if action=='compact':
            p.unlink();assert not p.exists()
        print('PACKED',action,p,size,zs[0],digest,q['compressed'],flush=True)
        return action,size,zs[0]
    except Exception as e:
        print('PRESERVE',p,type(e).__name__,str(e)[:90],flush=True)
        return 'preserved',0,0
def main():
    from collections import Counter
    ap=argparse.ArgumentParser();ap.add_argument('--action',choices=['probe','compact'],default='probe')
    ap.add_argument('--limit',type=int,default=0);ap.add_argument('--restore',type=Path)
    ap.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    a=ap.parse_args()
    assert __debug__ and ROOT==ROOT.resolve(strict=True) and BASE==BASE.resolve(strict=True)
    assert JOB==Path(os.environ['R39']).resolve(strict=True)
    if a.restore:return restore(a.restore)
    paths=sorted(f for n in SCENES for f in (BASE/f'scan{n}'/'metrics').glob('*/*/vis_*.ply'))
    if a.limit:paths=paths[:a.limit]
    total=packed=0;c=Counter()
    with ThreadPoolExecutor(a.workers) as t:
        for i,(k,u,v) in enumerate(t.map(lambda f:process(f,a.action),paths),1):
            c[k]+=1;total+=u;packed+=v
            if i%8==0:print('STATUS',i,len(paths),dict(c),total,packed,flush=True)
    print('COMPLETE',a.action,dict(c),total,packed,round((total-packed)/2**30,4),flush=True)
if __name__=='__main__':main()
