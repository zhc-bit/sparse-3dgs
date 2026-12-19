"""R2. Lossless repacking of the six previously evaluated scenes' disposable D2S colours only.
Restore with python -B -m experiments.r44_viztwo restore --slot i  (0..29).
The saved mesh, archive receipt, producer and metrics remain inputs; never change them.
"""
from . import r44_recoverviz as V
from .r44_recoverviz import C,o3d,np,os,hashlib,json,zlib,re,sys,argparse,Path
import struct,gc
SEEN=(55,63,65,69,83,97)
MODELS=('full_selected','depth_selected','depth_spatial','full_spatial','shared_native')
PAIRS=tuple((m,n) for m in MODELS for n in SEEN)
EVAL='927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba'
HOME=C.ROOT/'sparse-round44/job-18193332/reports/viz2-recovery'
R2=C.ROOT/'sparse-round2/job-911430/e2-surface-v2/e2'
sha=C.sha
BLOCK=27*(1<<18)
MAGIC=b'DTU6PL1\n'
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

def read(p):
    return json.loads(C.safe(p).read_bytes())
def context(i):
    assert 0<=i<len(PAIRS)
    m,n=PAIRS[i];d=R2/f'scan{n}/metrics/final'/m
    base=C.safe(d/f'vis_{n:03d}_d2s.ply');orig=C.safe(base.with_suffix('.ply.packed-v1'))
    rp=C.safe(d/(orig.name+'.json'));r=read(rp)
    assert r['source']==str(base) and r['archive']==str(orig)
    assert r['metrics']==sha(C.safe(d/'metrics.json')) and r['producer']==sha(C.safe(d/'producer.json'))
    metrics=read(d/'metrics.json');a=metrics['inputs']
    assert a['seed']==23 and a['density_mm']==.2 and a['evaluator']==EVAL and a['scan']==n
    mesh=C.safe(d/'mesh-in-dtu-mm.ply')
    bundle=dict(v1=r,mesh=sha(mesh),receipt=sha(rp),rgb_rows=metrics['surface_samples_down'],arm=m,scan=n,slot=i,
                search=sha(Path(V.__file__)),system=sha(Path(C.__file__)),decoder=sha(Path(__file__)))
    q=C.safe(d/(orig.name+'.samples.npz'));proof=C.safe(d/(orig.name+'.samples.json'))
    return orig,mesh,q,proof,bundle
def store(p,data):
    if not p.exists():C.publish(p,lambda f:f.write((json.dumps(data,sort_keys=True,indent=2)+'\n').encode()))
    assert read(p)==data
def build(old,mesh,f,proof,rec):
    stamp=C.signature(old);q=rec['v1']
    assert stamp[2]==q['packed_bytes'] and sha(old)==q['compressed']
    obj=o3d.io.read_triangle_mesh(str(mesh));xyz=V.sample(np.asarray(obj.vertices),np.asarray(obj.triangles));del obj
    assert xyz.flags.c_contiguous and xyz.dtype.str=='<f8' and 0<len(xyz)<200000000
    ids=np.arange(len(xyz),dtype='i8');np.random.default_rng(23).shuffle(ids,axis=0)
    flags=np.zeros(len(xyz),'u1');rgb=np.empty((rec['rgb_rows'],3),'u1');points=hashlib.sha256()
    V.HOME=HOME;loc=V.locator()
    class Match:
        header=None;i=0;j=0
        def write(self,b):
            if self.header is None:
                self.header=b
                assert b.endswith(b'end_header\n') and len(b)+len(rgb)*27==q['bytes']
                return
            x=np.frombuffer(b,dtype='u1').reshape(-1,27)
            i=loc(xyz.ctypes.data,ids.ctypes.data,x.ctypes.data,flags.ctypes.data,len(xyz),len(x),self.i)
            if i<0:raise ValueError(('mismatch',self.j-1-i))
            points.update(x[:,:24].tobytes());rgb[self.j:self.j+len(x)]=x[:,24:]
            self.j+=len(x);self.i=i
    sink=Match()
    assert verify(old,sink)==(q['sha256'],q['bytes']) and len(rgb)==sink.j==flags.sum()
    data=dict(header=np.frombuffer(sink.header,dtype='u1'),rgb=rgb,bits=np.packbits(flags))
    if not f.exists():C.publish(f,lambda o:np.savez_compressed(o,**data))
    with np.load(f,allow_pickle=False) as w:assert all(np.array_equal(w[k],v) for k,v in data.items())
    size=C.signature(f)[2];assert size<q['packed_bytes']
    store(proof,dict(inputs=dict(**rec,raw=len(xyz),points=points.hexdigest()),stamp=stamp,digest=sha(f),size=size,
        versions=[o3d.__version__,sys.version,np.__version__,zlib.ZLIB_RUNTIME_VERSION],
        restore=f'python -B -m experiments.r44_viztwo restore --slot {rec["slot"]}'))
def extract(f,m,rec,proof,output=None,against=None):
    assert proof['inputs']==rec and sha(f)==proof['digest']
    with np.load(f,allow_pickle=False) as a:
        head=a['header'].tobytes();mask=np.unpackbits(a['bits'],count=rec['raw']).astype(bool)
        rgb=a['rgb'];assert rgb.shape==(rec['rgb_rows'],3) and rgb.dtype==np.uint8
    assert mask.sum()==len(rgb) and head.endswith(b'end_header\n') and head.startswith(b'ply\nformat binary_little_endian 1.0\n')
    assert int(re.search(br'\nelement vertex (\d+)\n',head).group(1))==len(rgb)
    xyz,ids=V.positions(m,rec['raw']);kept=ids[mask];del ids,mask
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


def run(i,op):
    z,m,f,p,rec=context(i)
    if not p.exists():
        assert op=='proof'
        build(z,m,f,p,rec);gc.collect()
    v=read(p);q=v['inputs']
    assert q==dict(**rec,raw=q['raw'],points=q['points'])
    expected=z.parent/(z.name+'.samples.valid.json')
    if op=='restore':
        h=read(expected);assert h['record']==sha(p) and h['source']==rec['v1']['compressed']
        if not z.exists():C.publish(z,lambda out:extract(f,m,q,v,output=out))
        assert sha(z)==h['source'] and verify(z)==(h['raw'],rec['v1']['bytes'])
        print('RECONSTRUCTED_V1',i,h['source'],flush=True);return
    assert op in ('proof','release','check')
    if z.exists():
        assert v['stamp']==C.signature(z)
        with z.open('rb') as src:out=extract(f,m,q,v,against=src)
    else:
        assert op=='check' and expected.exists()
        out=extract(f,m,q,v)
    claim=dict(source=out[0],raw=out[1],points=out[2],record=sha(p),bytes_saved=q['v1']['packed_bytes']-v['size'])
    assert claim['bytes_saved']>0 and v['size']==C.signature(f)[2]
    if op=='proof':store(expected,claim)
    assert claim==read(expected)
    if op=='release':
        assert z.exists() and z==C.safe(z) and read(p)==v and context(i)==(z,m,f,p,rec)
        assert sha(f)==v['digest'] and sha(z)==claim['source'] and v['stamp']==C.signature(z)
        z.unlink()
    print('R2_PROOF',op,i,claim['bytes_saved'],sha(expected),flush=True)
    return claim['bytes_saved'],sha(expected)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('op',choices=['proof','check','restore','release'])
    a.add_argument('--slot',nargs='+',type=int,choices=range(30),required=True)
    k=a.parse_args();assert __debug__ and len(set(k.slot))==len(k.slot)
    assert HOME.resolve()==HOME;HOME.mkdir(exist_ok=True,parents=True)
    sig=[];total=0
    for i in k.slot:
        r=run(i,k.op)
        if r:total+=r[0];sig.append(r[1])
        gc.collect()
    print('R2_SUM',k.op,len(sig),total,hashlib.sha256(''.join(sig).encode()).hexdigest(),flush=True)
