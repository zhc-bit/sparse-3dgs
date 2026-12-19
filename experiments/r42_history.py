"""CPU, exact cold storage for named development caches only. Keep all final states.
Archive is adjacent to source, with .vrarch and .vrarch.json suffixes.
Recover an original with python -B r42_history.py restore --one RELATIVE_PATH
or verify one without writing by substituting check. Only stdlib and numpy.
"""
import os,hashlib,json,sys,argparse,stat,zlib,struct,tempfile
from pathlib import Path
import numpy as np
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
MAGIC=b'VRARC01\n'
S={'32':('sparse-round32/job-13132146/32FNative',[24,37,40,106]),
   '33':('sparse-round33/job-1494311/33M',[24,37,40,106]),
   '34':('sparse-round34/job-1494311/34M',[24,37,40,106]),
   '34MT':('sparse-round34/job-1494311/34MT',[55,63,65,69,83,97])}
D=(24,37,40,106)
SEEN=(55,63,65,69,83,97)
R4='sparse-round4/audit-1119582/c4-surface/'
R6='sparse-round6/job-1221425/'
R34='sparse-round34/job-1494311/'
EXTRA={
  'sr':[(R34+'34Sr',D,'model',(1500,3500),5500)],
  'st':[(R34+'34ST',SEEN,'model',(1500,3500),5500)],
  'shared33':[('sparse-round33/job-1494311/33M',D,'models/shared_native',range(1000,6000,1000),6000)],
  'shared34':[(R34+'34M',D,'models/shared_native',range(1000,6000,1000),6000),
              (R34+'34MT',SEEN,'models/shared_native',range(1000,6000,1000),6000)],
  'i3':[(R4+'i3-matched',D,'model',range(1000,6000,1000),6000)],
  'early4':[(R4+p,D,f,(7250,),7500) for p,f in
            [('c5-mesh-target-v3','train'),('c5-prefix','prefix'),('c5-prefix','vanilla'),
             ('c5-proxy-v2','vanilla'),('c5-proxy-v2','proxy')]],
  'early6':[(R6+p,D,f,(7250,),7500) for p,f in
            [('6A','vanilla'),('6A2','prefix'),('6A3','train'),
             ('6BC/i1-a4','train'),('6BC/i1-a5','train'),('6BC/i3-a5','train'),('6BC/i3-vanilla','train'),
             ('6Split/i1-area','train'),('6Split/i1-conflict','train')]]}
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
    if group in EXTRA:
        for p,_ in pairs(group):yield p
    elif group=='4':
        d=ROOT/'sparse-round4/audit-1119582/c4-surface'
        for n in (24,37,40,106):
            for arm in ('i3-matched','c4-patch','c4-adaptive','c5-prefix'):
                for sub in (('cd-global-prefix','cd-global-vanilla','cd-local-prefix','cd-local-vanilla') if arm=='c5-prefix' else ('official',)):
                    yield d/arm/f'scan{n}'/sub/f'vis_{n:03d}_d2s.ply'
    else:
        k,scans=S[group]
        for n in scans:
            for t in (1,2,3,4,5):
                yield ROOT/k/f'scan{n}'/'models'/'native'/f'chkpnt{t}000.pth'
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
    p.add_argument('--group',choices=('4',*S,*EXTRA))
    p.add_argument('--one')
    p.add_argument('--slot',type=int,default=0);p.add_argument('--slots',type=int,default=1)
    p.add_argument('--limit',type=int,default=10000);p.add_argument('--pin')
    a=p.parse_args()
    assert __debug__ and a.slots>0 and 0<=a.slot<a.slots and a.limit>0
    assert bool(a.group)!=bool(a.one) and ROOT in Path.cwd().resolve().parents
    seq=[]
    for key in ([a.group] if a.group else ['4',*S,*EXTRA]):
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
