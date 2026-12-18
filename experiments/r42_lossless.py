"""Recovery for the D2S visualization caches of four R6 development scans.
Requires adjacent millimetre mesh, V1 receipt and evaluation trace, all retained.
No CUDA. To restore from the directory of this file, use
python -B r42_lossless.py --arm NAME --scan N --restore-v1
then add --restore-ply to read V1 back to the raw binary PLY too.
"""
from pathlib import Path
import os, json, argparse, re, hashlib, struct, zlib, tempfile
import numpy as np
import open3d as o3d

ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
R6=ROOT/'sparse-round6/job-1221425/dtu'
JOB=ROOT/'sparse-round34/job-1494311'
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
def validate(p):
    assert p.is_absolute() and p.parent.resolve(strict=True)==p.parent
    rel=p.relative_to(R6);assert len(rel.parts)==4
    arm,scan,output,fn=rel.parts
    assert re.fullmatch(r'[A-Za-z0-9_-]+',arm) and scan in ['scan24','scan37','scan40','scan106']
    n=int(scan[4:]);assert output=='output' and fn in [f'vis_{n:03d}_{j}.ply' for j in ('d2s','s2d')]
    out=p.parent
    for f in (out/'metrics.json',out/'dtueval-trace.json',out.parent/'score.rc'):
        assert f.resolve(strict=True)==f and f.is_file()
    assert (out.parent/'score.rc').read_text().strip()=='0'
    t=json.loads((out/'dtueval-trace.json').read_text())
    assert t['inputs']['scan']==n and sha(out/'metrics.json')==t['metrics_sha256']
    assert json.loads((out/'metrics.json').read_text())['inputs']==t['inputs']
    return p.with_suffix('.ply.packed-v1'),p.with_suffix('.ply.packed-v1.json')
def safeinstall(tmp,dest):
    assert not dest.exists() and not dest.is_symlink() and tmp.parent==dest.parent
    os.link(tmp,dest);tmp.unlink()
    fd=os.open(str(dest.parent),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def temp(p):
    return tempfile.NamedTemporaryFile(prefix=p.name+'.',suffix='.partial',dir=p.parent,delete=False)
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



W=ROOT/'sparse-round42/job-18193332'
BACKUP=W/'reports/cache-recovery-r6'
SAMPLER='e46e819bba3e5c32a3e0b1afef157f0a844068e61db50b91b02f1da21dc4572f'
def checked(p):
    assert p.resolve(strict=True)==p and ROOT in p.parents and p.is_file()
    return p

def context(arm,n):
    assert __debug__ and re.fullmatch('[a-zA-Z0-9_-]+',arm) and n in (24,37,40,106)
    assert W.resolve(strict=True)==W and R6.resolve(strict=True)==R6
    p=R6/arm/f'scan{n}/output/vis_{n:03d}_d2s.ply'
    z,r=validate(p);q=json.loads(checked(r).read_text())
    assert q['source']==str(p) and q['archive']==str(z)
    m=checked(p.parent/'mesh-in-dtu-mm.ply')
    f=checked(p.parent/'dtueval-trace.json')
    assert q['original_trace']==sha(f)
    t=json.loads(f.read_text())
    assert t['inputs']['seed']==23 and t['inputs']['density_mm']==.2
    assert t['adapter']['sampler']==SAMPLER and t['data_down']['dtype']=='<f8'
    assert t['data_down']['shape'][1:]==[3]
    b=BACKUP/arm/f'scan{n}'
    assert b.resolve()==b and W in b.parents
    record=dict(v1=q,mesh=sha(m),recipe=SAMPLER,receipt=sha(r),raw=t['raw_sample_count'],rgb_rows=t['data_down']['shape'][0],
                points=t['data_down']['sha256'],mm_path=str(m),scan=n,arm=arm)
    return p,z,r,m,b,record

def resample(m,record):
    g=o3d.io.read_triangle_mesh(str(m));xyz=sample(np.asarray(g.vertices),np.asarray(g.triangles))
    del g
    assert len(xyz)==record['raw'] and xyz.flags.c_contiguous and xyz.dtype.str=='<f8'
    ids=np.arange(len(xyz),dtype='i8');np.random.default_rng(23).shuffle(ids,axis=0)
    return xyz,ids

def extract(b,m,rec,output=None,against=None):
    f=checked(b/'payload.npz');proof=json.loads(checked(b/'payload.json').read_text())
    assert proof['inputs']==rec and sha(f)==proof['digest']
    with np.load(f,allow_pickle=False) as a:
        head=a['header'].tobytes();mask=np.unpackbits(a['bits'],count=rec['raw']).astype(bool)
        rgb=a['rgb'];assert rgb.shape==(rec['rgb_rows'],3) and rgb.dtype==np.uint8
    assert mask.sum()==len(rgb) and head.endswith(b'end_header\n') and head.startswith(b'ply\nformat binary_little_endian 1.0\n')
    assert int(re.search(br'\nelement vertex (\d+)\n',head).group(1))==len(rgb)
    xyz,ids=resample(m,rec);kept=ids[mask];del ids,mask
    raw=hashlib.sha256(head);points=hashlib.sha256();v1=hashlib.sha256();size=0
    def emit(block):
        nonlocal size
        size+=len(block);v1.update(block)
        if output is not None:assert output.write(block)==len(block)
        if against is not None:assert against.read(len(block))==block
    emit(MAGIC+struct.pack('<I',len(head))+head)
    for start in range(0,len(kept),BLOCK//27):
        sl=slice(start,start+BLOCK//27);positions=xyz[kept[sl]]
        points.update(memoryview(positions).cast('B'))
        c=np.empty((len(positions),27),dtype='u1');c[:,:24]=positions.view('u1');c[:,24:]=rgb[sl]
        raw.update(memoryview(c).cast('B'));x=c.T.copy()
        x[:,1:]=np.bitwise_xor(x[:,1:],x[:,:-1])
        block=zlib.compress(x.tobytes(),2)
        emit(struct.pack('<II',c.size,len(block)));emit(block)
    if against is not None:assert not against.read(1)
    q=rec['v1']
    assert points.hexdigest()==rec['points'] and raw.hexdigest()==q['sha256']
    assert q['bytes']==len(head)+27*len(rgb)
    assert v1.hexdigest()==q['compressed'] and size==q['packed_bytes']
    assert sha(m)==rec['mesh'] and sha(f)==proof['digest']
    return v1.hexdigest(),raw.hexdigest(),points.hexdigest()

def recover(arm,n,wantv1,wantply):
    p,z,r,m,b,rec=context(arm,n);q=rec['v1']
    if z.exists():
        with checked(z).open('rb') as orig:extract(b,m,rec,against=orig)
        assert sha(z)==q['compressed']
    elif wantv1:
        assert not z.is_symlink()
        with temp(z) as out:
            u=Path(out.name);extract(b,m,rec,out);out.flush();os.fsync(out.fileno())
        assert sha(u)==q['compressed'] and verify(u)==(q['sha256'],q['bytes'])
        safeinstall(u,z)
    else:
        extract(b,m,rec)
    if wantply:
        assert wantv1 and z.is_file()
        if p.exists():assert sha(checked(p))==q['sha256']
        else:restore(p)
    print('R6REPLAY',arm,n,q['compressed'],q['sha256'],z.exists(),p.exists(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',required=True);ap.add_argument('--scan',type=int,required=True)
    ap.add_argument('--restore-v1',action='store_true');ap.add_argument('--restore-ply',action='store_true')
    a=ap.parse_args();recover(a.arm,a.scan,a.restore_v1,a.restore_ply)
