"""CPU, exact cold storage for the named R2 checkpoint caches only. Keep all final states.
Archive is adjacent to source, with .vrarch and .vrarch.json suffixes.
Recover an original with python -B r44_cold.py restore --one RELATIVE_PATH
or verify one without writing by substituting check. Only stdlib and numpy.
"""
import os,hashlib,json,sys,argparse,stat,zlib,struct,tempfile
from pathlib import Path
import numpy as np
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
MAGIC=b'VRARC01\n'
S={}
D=(24,37,40,106)
SEEN=(55,63,65,69,83,97)
R2='sparse-round2/job-911430/'
EXTRA={'seen2':[(R2+'e2-surface-v2/e2',SEEN,'models/'+arm,range(1000,6000,1000),6000)
          for arm in ('full_selected','depth_selected','full_spatial','depth_spatial')],
       'native2':[(R2+'e2/e2',SEEN,'models/native',range(1000,6000,1000),6000)]}
def pairs(group):
    for d,scans,arm,steps,last in EXTRA[group]:
        for n in scans:
            p=ROOT/d/f'scan{n}'/arm
            for step in steps:
                assert step<last and n in D+SEEN
                yield p/f'chkpnt{step}.pth',p/f'chkpnt{last}.pth'
def terminal(p):
    return {q:last for key in EXTRA for q,last in pairs(key)}.get(p,p.parent/'chkpnt6000.pth')
def candidates(group):
    assert group in EXTRA
    for p,_ in pairs(group):yield p
def safe(p):
    assert __debug__ and ROOT.is_absolute() and ROOT.resolve(strict=True)==ROOT
    p.relative_to(ROOT)
    assert p.parent.resolve(strict=True)==p.parent and not p.is_symlink()
    return p
def signature(p):
    st=safe(p).stat()
    assert stat.S_ISREG(st.st_mode) and st.st_nlink==1
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_mode & 0o777]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def encode(f,g,stride):
    assert stride in (4,27)
    g.write(MAGIC+bytes([stride]))
    h=hashlib.sha256();size=0
    width=(1<<18)*27 if stride==27 else (8<<20)
    while True:
        x=f.read(width)
        if not x:break
        h.update(x);size+=len(x);s=len(x)//stride*stride
        a=np.frombuffer(x[:s],np.uint8).reshape(-1,stride).T.copy()
        if stride==27:a[:,1:]=a[:,1:]^a[:,:-1]
        b=zlib.compress(a.tobytes()+x[s:],1)
        g.write(struct.pack('<II',len(x),len(b)));g.write(b)
    return h.hexdigest(),size
def decode(f,g=None):
    assert f.read(8)==MAGIC
    stride=f.read(1)[0];assert stride in (4,27)
    h=hashlib.sha256();size=0
    for hdr in iter(lambda:f.read(8),b''):
        n,c=struct.unpack('<II',hdr)
        assert 0<n<=8<<20 and 0<c<=9<<20
        z=zlib.decompressobj();chunk=f.read(c);assert len(chunk)==c
        b=z.decompress(chunk,n+1)
        assert len(b)==n and z.eof and not z.unused_data
        s=n//stride*stride
        a=np.frombuffer(b[:s],np.uint8).reshape(stride,-1)
        if stride==27:a=np.bitwise_xor.accumulate(a,1,dtype=np.uint8)
        x=a.T.copy().tobytes()+b[s:]
        if g is not None:g.write(x)
        h.update(x);size+=len(x)
    return h.hexdigest(),size
def names(p):
    return (safe(p.with_name(p.name+'.vrarch'+k)) for k in ('','.json'))
def publish(p,writer):
    safe(p)
    fd,a=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.partial.')
    tmp=Path(a)
    try:
        with os.fdopen(fd,'wb') as f:
            result=writer(f);f.flush();os.fsync(f.fileno())
        os.link(tmp,p,follow_symlinks=False)
        return result
    finally:
        if tmp.exists() and tmp.parent==p.parent and tmp.resolve()==tmp:tmp.unlink()
def seal(p):
    s=signature(p);dst,meta=names(p)
    assert not dst.exists() and not meta.exists()
    if p.suffix=='.pth':
        last=terminal(p)
        assert signature(last)[2]>50000000 and p!=last
        assert signature(p.parent/'point_cloud/iteration_7000/point_cloud.ply')[2]>1000000
    assert 50000000<s[2]<2000000000
    def pack(f):
        with p.open('rb') as g:return encode(g,f,27 if p.suffix=='.ply' else 4)
    digest,size=publish(dst,pack)
    assert signature(p)==s and size==s[2]
    with dst.open('rb') as f:assert decode(f)==(digest,size)
    obj=dict(original=str(p.relative_to(ROOT)),raw=digest,signature=s,archive=sha(dst),
             stored=signature(dst)[2],format=MAGIC.decode().strip(),code=sha(Path(__file__)))
    publish(meta,lambda f:f.write((json.dumps(obj,sort_keys=True)+'\n').encode()))
    return obj
def confirm(p,write=False):
    dst,meta=names(p);signature(meta)
    a=json.loads(meta.read_bytes())
    assert a['original']==str(p.relative_to(ROOT)) and a['format']==MAGIC.decode().strip()
    ds=signature(dst);assert ds[2]==a['stored'] and sha(dst)==a['archive']
    def restore(f):
        with dst.open('rb') as g:assert decode(g,f)==(a['raw'],a['signature'][2])
        assert signature(dst)==ds
        if f is not None:
            os.fchmod(f.fileno(),a['signature'][4])
            os.utime(f.fileno(),ns=(a['signature'][3],a['signature'][3]))
    if write:publish(p,restore)
    else:restore(None)
    if p.exists():assert signature(p)[2]==a['signature'][2] and sha(p)==a['raw']
    return a
def run(p,action):
    safe(p);dst,meta=names(p)
    if action=='restore' and not p.exists():a=confirm(p,True)
    elif action in ('pack','compact') and not dst.exists():a=seal(p)
    else:a=confirm(p)
    saved=a['signature'][2]-a['stored']
    if action=='compact' and p.exists():
        assert a['code']==sha(Path(__file__)) and signature(p)==a['signature']
        assert json.loads(meta.read_bytes())==a and saved>0
        assert sha(p)==a['raw'] and signature(p)==a['signature']
        assert sha(dst)==a['archive'] and signature(dst)[2]==a['stored']
        assert signature(p)==a['signature']
        p.unlink()
    print('HISTORY',action,a['original'],a['signature'][2],a['stored'],saved,int(p.exists()),a['raw'],flush=True)
    return saved
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('list','pack','compact','restore','check'))
    p.add_argument('--group',choices=tuple(EXTRA))
    p.add_argument('--one')
    p.add_argument('--slot',type=int,default=0);p.add_argument('--slots',type=int,default=1)
    p.add_argument('--limit',type=int,default=10000);p.add_argument('--pin')
    a=p.parse_args()
    assert __debug__ and a.slots>0 and 0<=a.slot<a.slots and a.limit>0
    assert bool(a.group)!=bool(a.one) and ROOT in Path.cwd().resolve().parents
    seq=[]
    for key in ([a.group] if a.group else list(EXTRA)):
        for path in candidates(key):
            if a.one and a.one!=str(path.relative_to(ROOT)):continue
            if path.is_file() or path.with_name(path.name+'.vrarch.json').is_file():
                safe(path);seq.append(path)
    assert seq and len(set(seq))==len(seq)
    if a.one:assert len(seq)==1
    pin=hashlib.sha256('\n'.join(str(t.relative_to(ROOT)) for t in seq).encode()).hexdigest()
    part=seq[a.slot::a.slots][:a.limit]
    if a.action=='list':
        print('LIST42',a.group,len(seq),sum(signature(t)[2] for t in seq if t.exists()),pin)
        for t in seq:print('SCOPE42',t.relative_to(ROOT),int(t.exists()))
        return
    if a.action=='compact':assert a.pin==pin and a.group
    if a.action=='restore':assert a.one
    total=sum(run(path,a.action) for path in part)
    print('CLOSED42',a.action,a.group,len(part),a.slot,total,pin,flush=True)
if __name__=='__main__':main()
