"""Streaming archival of intermediate PLY exports from superseded historical controls.
Usage list|pack [class] ; check class ; restore VRLab-relative original.
Read only old evaluation products. Record each recovered original hash on disk.
"""
import os,stat,hashlib,json,struct,re,sys,zlib
from pathlib import Path
import numpy as np
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
J=Path(os.environ['J'])
assert __debug__ and J==V/'sparse-round48/job-26122025' and J.resolve()==J
CODE=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def allow(p):
    t=p.relative_to(V).parts
    if len(t)<5 or not re.fullmatch(r'(audit|job)-\d+',t[1]):return
    if not all(re.fullmatch(r'[a-zA-Z0-9+_.-]+',a) and not a.startswith('.') for a in t):return
    if any(s.lower() in ('archives','dataset','data','input','inputs','ground_truth','groundtruth','raw','calibration','dataset_source','datasets','source','reference','gt','original','checkpoints','assets','software','repos','downloads','calib','src','images','pretrained','author','external','recovery','release','ground','models') for s in t):return
    if t[0] not in ('sparse-round4','sparse-round6','sparse-round10','sparse-round32','sparse-round43'):return
    k=t[0].split('round')[1]
    if k=='4' and t[2] not in ('c4-surface','official-face-cache'):return
    if k=='6' and not re.fullmatch('dtu(-check)?|6[A-Z][a-zA-Z0-9-]*|peel|variants2|attrib',t[2]):return
    if k=='10' and t[2]!='evalcheck':return
    if k=='32' and t[2]!='32C0DTU':return
    if k=='43' and t[2]!='results':return
    if re.fullmatch(r'vis_\d+_(d2s|s2d)\.ply',t[-1]):return 'colour'
    if not any(re.fullmatch('scan[0-9]+',a) for a in t):return
    if t[-1]=='mesh-in-dtu-mm.ply':return 'scaled'
    if k=='6' and t[-1] in ('mesh.ply','shared-mesh.ply','shape-mesh.ply','budget-final.ply','alternative.ply','split-only.ply','tetra_mesh_binary_search_7.ply'):return 'grids'
    if k=='4' and t[-1] in ('mesh.ply','tetra_mesh_binary_search_7.ply'):return 'grids'
    if k=='43' and t[-1]=='surface.ply' and re.match('43[BCD]',t[3]):return 'grids'
def info(p):
    t=p.lstat()
    assert stat.S_ISREG(t.st_mode) and t.st_nlink==1 and t.st_uid==os.getuid() and V in p.parents and p.resolve(strict=True)==p
    return [t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,stat.S_IMODE(t.st_mode)]
def paths(p):return [p.with_name(p.name+a) for a in ('.k52s','.k52s.json')]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as g:
        for x in iter(lambda:g.read(2**22),b''):h.update(x)
    return h.hexdigest()
def mat(x,s):
    a=np.frombuffer(x,np.uint8).reshape(-1,s).T.copy()
    a[:,1:]-=a[:,:-1]
    return zlib.compress(a.tobytes(),1)
def encode(p,w,initial):
    with p.open('rb') as f:
        data=f.read(4096);a=data.index(b'end_header\n')+11
        assert data.startswith(b'ply\nformat binary_little_endian 1.0\n')
        n=int(re.search(rb'element vertex (\d+)',data[:a])[1])
        m=re.search(rb'element face (\d+)',data[:a]);m=int(m[1]) if m else 0
        s,r=divmod(initial[2]-a-13*m,n)
        assert not r and 12<=s<=1024 and n>0
        f.seek(a)
        h=hashlib.sha256(data[:a]);w.write(b'K52S'+struct.pack('<I',a)+data[:a])
        for num,stride in [(n,s),(m,13)]:
            while num:
                take=min(num,16*1024*1024//stride)
                x=f.read(take*stride);assert len(x)==take*stride
                h.update(x);buf=mat(x,stride)
                w.write(struct.pack('<III',stride,take,len(buf)));w.write(buf)
                num-=take
        assert not f.read(1)
    return h.hexdigest()
def chunks(packed):
    with packed.open('rb') as f:
        assert f.read(4)==b'K52S'
        k=struct.unpack('<I',f.read(4))[0];assert 0<k<4097
        yield f.read(k)
        for b in iter(lambda:f.read(12),b''):
            stride,n,l=struct.unpack('<III',b)
            assert 12<=stride<=1024 and 0<n*stride<=16*1024*1024 and l<18*1024*1024
            d=zlib.decompress(f.read(l));assert len(d)==n*stride
            a=np.frombuffer(d,np.uint8).reshape(stride,-1)
            yield np.cumsum(a,axis=1,dtype=np.uint8).T.copy().tobytes()
def verify(p,meta,compare=False,out=None):
    f,g=paths(p)
    assert allow(p)==meta['group'] and meta['path']==str(p.relative_to(V)) and CODE==meta['code']
    assert info(f)[2]==meta['archive_size'] and digest(f)==meta['archive_sha']
    h=hashlib.sha256();num=0
    src=p.open('rb') if compare else None
    try:
        for x in chunks(f):
            num+=len(x);h.update(x)
            if src:assert src.read(len(x))==x
            if out:out.write(x)
        if src:assert src.read(1)==b''
        assert num==meta['stamp'][2] and h.hexdigest()==meta['original_sha']
    finally:
        if src:src.close()
def manifest(p):
    f,g=paths(p);info(g)
    return json.loads(g.read_bytes())
def put(f,fn):
    assert f.resolve()==f and V in f.parents and not f.exists()
    tmp=f.with_name(f.name+f'.part-{os.getpid()}')
    assert not tmp.exists() and not tmp.is_symlink()
    with tmp.open('xb') as w:
        try:res=fn(w);w.flush();os.fsync(w.fileno())
        except BaseException:
            if info(tmp)[1]==os.fstat(w.fileno()).st_ino:tmp.unlink()
            raise
    os.link(tmp,f);tmp.unlink()
    return res
def pack(p):
    group=allow(p);assert group
    f,g=paths(p);st=info(p)
    if set(os.listxattr(p))-{'lustre.lov'} or g.exists() or f.exists():return 0
    try:h=put(f,lambda w:encode(p,w,st))
    except (ValueError,AssertionError,TypeError,ZeroDivisionError) as ex:
        if f.exists() or info(p)!=st:raise
        print('UNSUPPORTED',p,repr(ex),flush=True);return 0
    size=info(f)[2]
    assert info(p)==st and h==digest(p)
    row=dict(code=CODE,path=str(p.relative_to(V)),group=group,stamp=st,original_sha=h,archive_size=size,archive_sha=digest(f))
    verify(p,row,True)
    if size>=.95*st[2]:
        assert info(p)==st and digest(p)==h and info(f)[2]==size
        f.unlink();return 0
    put(g,lambda w:w.write(json.dumps(row,sort_keys=True).encode()))
    assert manifest(p)==row and info(p)==st and digest(f)==row['archive_sha']
    b=J/'reports'/('stream52-'+group+'.jsonl');assert b.resolve()==b
    with b.open('a') as h:
        h.write(json.dumps(row,sort_keys=True)+'\n');h.flush();os.fsync(h.fileno())
    assert info(p)==st and manifest(p)==row
    p.unlink()
    assert not p.exists()
    verify(p,manifest(p))
    return st[2]-size
def main(mode,group):
    if mode=='restore':
        p=V/group;assert allow(p) and p.resolve()==p and not p.exists()
        r=manifest(p)
        put(p,lambda w:verify(p,r,out=w))
        os.chmod(p,r['stamp'][4]);os.utime(p,ns=(r['stamp'][3],)*2)
        assert digest(p)==r['original_sha']
        print('RESTORED',p);return
    assert group in ('scaled','grids','colour') and mode in ('list','check','pack')
    if mode=='check':
        rows=(J/'reports'/('stream52-'+group+'.jsonl')).read_text().splitlines()
        for l in rows:
            r=json.loads(l);p=V/r['path'];assert manifest(p)==r and allow(p)==group
            verify(p,r)
        print('VERIFIED',group,len(rows),flush=True);return
    todo=[]
    for row in (J/'reports/inv52a.txt').read_text().splitlines():
        if not row.endswith('.ply') or len(row.split(' ',3))!=4:continue
        size,n,ino,rel=row.split(' ',3);p=V/rel
        if n!='1' or not rel.startswith('sparse-round') or allow(p)!=group or not p.is_file():continue
        if p.resolve()!=p or p.lstat().st_nlink!=1 or info(p)[1:3]!=[int(ino),int(size)]:continue
        todo.append((int(size),int(ino),p))
    print('SCOPE',group,len(todo),sum(u[0] for u in todo),flush=True)
    if mode=='list':return
    total=ok=0
    for n,i,p in sorted(todo):
        if info(p)[1:3]!=[i,n]:continue
        c=pack(p)
        if c:
            ok+=1;total+=c
            print('SAVED',group,ok,total,c,p.relative_to(V),flush=True)
    print('DONE',group,ok,total,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
