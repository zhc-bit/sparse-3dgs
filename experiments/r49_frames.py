"""Bit-exact cold storage for archived 45E/F generated RGB numerical arrays only.
No file replacement unless fully recoverable on disk, including NPY header bytes.
Restore with this script and the exact VRLab-relative path in its journal.
"""
from pathlib import Path
import sys,os,re,struct,hashlib,zlib,json,stat,zipfile,io,base64,collections
import numpy as np
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
J=Path(os.environ['J'])
assert __debug__ and V in J.parents and J.resolve()==J and J.name=='job-26122025'
def sha(x):return hashlib.sha256(x).hexdigest()
CODE=sha(Path(__file__).read_bytes())
def sig(f):
    x=f.lstat()
    assert stat.S_ISREG(x.st_mode) and x.st_uid==os.getuid() and x.st_nlink==1
    assert f.resolve(strict=True)==f and V in f.parents
    return [x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,stat.S_IMODE(x.st_mode)]
def eligible(f):
    if V not in f.parents:return
    t=f.relative_to(V).parts
    if len(t)<7 or tuple(t[:3])!=('sparse-round45','job-18193332','results'):return
    if not re.fullmatch('45(E1|F[0-9]+)-[a-zA-Z0-9_-]+',t[3]):return
    if t[-1] not in ('all.npy','target.npy'):return
    if any(not re.fullmatch('[a-zA-Z0-9_-]+',x) or x.lower() in ('data','truth','source','sources','input','inputs','raw','reference','calibration','groundtruth','weights','gt','external','src') for x in t[4:-1]):return
    return 'prior45frames'
def safe(d):
    assert d.resolve()==d and V in d.parents
    d.mkdir(parents=True,exist_ok=True)
    assert d.resolve()==d
    return d
def create(f,data):
    safe(f.parent)
    assert not f.is_symlink()
    tmp=f.with_name('.'+f.name+'.writing'+str(os.getpid()))
    with tmp.open('xb') as out:out.write(data);out.flush();os.fsync(out.fileno())
    try:os.link(tmp,f)
    except FileExistsError:pass
    finally:tmp.unlink()
    assert f.resolve()==f and f.read_bytes()==data
def where(f):
    t=f.relative_to(V).parts
    return V/t[0]/t[1]/'k48-frames',f.with_name(f.name+'.k48frames.json')
def encode(x):
    size=len(x)//(576*1024*3);assert size in (1,4)
    a=np.frombuffer(x,np.uint8).reshape(576,1024,3*size).transpose(2,0,1).copy()
    a[:,:,1:]-=a[:,:,:-1]
    return bytes([size])+zlib.compress(a.tobytes(),3)
def decode(y):
    size=y[0];assert size in (1,4)
    a=np.frombuffer(zlib.decompress(y[1:]),np.uint8).reshape(3*size,576,1024)
    return a.cumsum(2,dtype=np.uint8).transpose(1,2,0).copy().tobytes()
def pieces(x):
    fp=io.BytesIO(x);ver=np.lib.format.read_magic(fp)
    if ver!=(1,0):return []
    shape,order,dtype=np.lib.format.read_array_header_1_0(fp)
    if shape[1:]!=(576,1024,3) or order or dtype.str not in ['|u1','<f4']:return []
    i=fp.tell();size=dtype.itemsize*576*1024*3
    if len(x)!=i+shape[0]*size:return []
    return [x[:i]]+[x[t:t+size] for t in range(i,len(x),size)]
def part(root,h):
    assert re.fullmatch('[a-f0-9]{64}',h)
    return root/h[:2]/(h+'.k48b')
def reconstruct(f):
    root,p=where(f);sig(p);meta=json.loads(p.read_bytes())
    assert meta['relative']==str(f.relative_to(V)) and meta['program']==CODE
    segments=[]
    for d in meta['parts']:
        if isinstance(d,str):x=base64.b64decode(d,validate=True)
        else:
            h,code=d
            t=part(root,h);assert t.resolve()==t
            buf=t.read_bytes();assert sha(buf)==code
            x=decode(buf);assert sha(x)==h
        segments.append(x)
    b=b''.join(segments)
    assert len(b)==meta['sig'][2] and sha(b)==meta['sha256']
    return meta,b
def pack(f,group):
    assert eligible(f)==group
    root,p=where(f)
    if p.exists() or not f.is_file() or f.stat().st_nlink!=1:return 0
    if set(os.listxattr(f))-{'lustre.lov'}:return 0
    stamp=sig(f);x=f.read_bytes();total=len(x)
    assert total==stamp[2]
    if not x.startswith(b'\x93NUMPY'):return 0
    blocks=pieces(x)
    if not blocks or b''.join(blocks)!=x:return 0
    saved=0;entries=[];pending={};cost=0
    for b in blocks:
        if len(b)<16384:
            entries.append(base64.b64encode(b).decode('ascii'));continue
        h=sha(b);q=part(root,h)
        if q.exists():
            assert q.resolve()==q;y=q.read_bytes()
        elif h in pending:y=pending[h]
        else:
            y=encode(b);pending[h]=y;cost+=len(y)+4096
        assert b==decode(y)
        entries.append([h,sha(y)])
    data=dict(program=CODE,relative=str(f.relative_to(V)),sha256=sha(x),sig=stamp,parts=entries,group=group)
    manifest=json.dumps(data,sort_keys=True).encode()
    if cost+len(manifest)+12288>=total*.90:return 0
    for h,y in pending.items():create(part(root,h),y)
    create(p,manifest);del blocks,pending
    meta,out=reconstruct(f)
    assert out==x==f.read_bytes() and meta==data and stamp==sig(f)
    saved=total-cost-len(manifest)-12288
    book=J/'reports'/('cold-'+group+'.jsonl')
    assert book.resolve()==book
    with book.open('a') as fd:
        fd.write(json.dumps(dict(path=data['relative'],sha=data['sha256'],manifest=sha(manifest),saving=saved))+'\n')
        fd.flush();os.fsync(fd.fileno())
    assert sig(f)==stamp and p.read_bytes()==manifest
    f.unlink();assert not f.exists() and reconstruct(f)[1]==x
    return saved
def main(mode,group):
    if mode=='restore':
        p=V/group;assert eligible(p) and p.resolve()==p and not p.exists()
        m,x=reconstruct(p)
        create(p,x);os.chmod(p,m['sig'][4]);os.utime(p,ns=(m['sig'][3],)*2)
        assert sha(p.read_bytes())==m['sha256']
        print('RESTORE',p,flush=True);return
    if mode=='check':
        book=J/'reports'/('cold-'+group+'.jsonl')
        assert book.resolve()==book and re.fullmatch('[a-zA-Z0-9]+',group)
        n=0
        for l in (book.read_text().splitlines() if book.is_file() else []):
            row=json.loads(l);p=V/row['path']
            assert eligible(p)==group and row['manifest']==sha(where(p)[1].read_bytes())
            assert sha(reconstruct(p)[1])==row['sha'];n+=1
        print('CHECK',group,n);return
    assert mode in ('scan','pack')
    files=[]
    for r in (J/'reports/files48.txt').read_text().splitlines():
        if not r.endswith('.npy'):continue
        a=r.split(' ',3)
        if len(a)!=4:continue
        size,links,inode,name=a;p=V/name
        if links=='1' and name.startswith('sparse-round') and 4000000<int(size)<501000000 and eligible(p)==group:
            files.append((int(size),int(inode),p))
    print('SCOPE',group,len(files),sum(x[0] for x in files),flush=True)
    total=0;done=0
    for n,ino,p in sorted(files,reverse=True):
        if mode=='scan':continue
        if not p.exists() or p.lstat().st_ino!=ino or p.lstat().st_size!=n or p.lstat().st_nlink!=1:continue
        delta=pack(p,group)
        if delta:
            total+=delta;done+=1;print('COMPRESSED',group,done,total,delta,p.relative_to(V),flush=True)
    print('TOTAL',group,done,total,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
