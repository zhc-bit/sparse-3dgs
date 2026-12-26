"""Verified, lossless compaction of old diagnostic exports. No measurements are replaced.
Usage: python r48_archive.py list|pack|check|restore [prefix] [max_input_MB] [max_count]
"""
import os,sys,json,re,struct,hashlib,zlib,stat,time
from pathlib import Path
import numpy as np
J=Path(os.environ['J'])
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
assert __debug__ and J.resolve()==J and V in J.parents and J.name.startswith('job-')
journal=J/'reports/packed.jsonl'
def digest(data):return hashlib.sha256(data).hexdigest()
def info(p):
    s=p.lstat()
    assert p.resolve(strict=True)==p and stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid() and V in p.parents
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,stat.S_IMODE(s.st_mode)]
def write(f,data):
    assert f.parent.resolve()==f.parent and V in f.parents and not f.exists()
    tmp=f.with_name(f.name+'.tmp'+str(os.getpid()))
    with tmp.open('xb') as h:h.write(data);h.flush();os.fsync(h.fileno())
    assert not f.exists()
    os.link(tmp,f);tmp.unlink()
def packmat(data,s):
    x=np.frombuffer(data,np.uint8).reshape(-1,s).T.copy()
    x[:,1:]-=x[:,:-1]
    return zlib.compress(x.tobytes(),2)
def unpackmat(buf,s):
    y=np.frombuffer(zlib.decompress(buf),np.uint8).reshape(s,-1)
    return np.cumsum(y,axis=1,dtype=np.uint8).T.copy().tobytes()
def encode(x):
    assert x.startswith(b'ply\nformat binary_little_endian 1.0\n')
    a=x.index(b'end_header\n',0,4096)+11
    header=x[:a];n=int(re.search(rb'element vertex (\d+)',header)[1])
    match=re.search(rb'element face (\d+)',header)
    m=int(match[1]) if match else 0
    stride,rem=divmod(len(x)-a-13*m,n)
    assert n>0 and not rem and 12<=stride<=1024
    b=a+n*stride
    data=[header,packmat(x[a:b],stride),packmat(x[b:],13) if m else b'']
    return b'K48A'+struct.pack('<III',a,stride,len(data[1]))+b''.join(data)
def decode(x):
    assert x[:4]==b'K48A'
    a,s,l=struct.unpack('<III',x[4:16]);b=a+16;c=b+l
    assert 0<a<=4096 and 12<=s<=1024 and c<=len(x)
    return x[16:b]+unpackmat(x[b:c],s)+(unpackmat(x[c:],13) if c<len(x) else b'')
def approved(p):
    rel=p.relative_to(V);d=p.parent
    if not re.fullmatch(r'sparse-round(2|4|6|10|16|27|32|34|39)',rel.parts[0]):return False
    if d.resolve()!=d:return False
    if re.fullmatch(r'vis_\d{3}_(d2s|s2d)\.ply',p.name):
        return (d/'metrics.json').is_file() and (d/'mesh-in-dtu-mm.ply').is_file()
    if p.name in ('trial-mesh.ply','pending-mesh.ply','trial-cloud.ply') and rel.parts[0]=='sparse-round6':
        return all((d/t).is_file() for t in ('complete.json','budget-final.pth','budget-final.ply','trial-state.pth'))
    if rel.parts[0] in ('sparse-round32','sparse-round34') and re.fullmatch(r'(middle|mid|raw|offset|paint|penalty|size|space|free)\.ply',p.name):
        return (d/'sealed.json').is_file() and p.with_suffix('.npz').is_file() and (d/'sealed.json').resolve()==d/'sealed.json'
    return False
def archive(p):
    return p.with_name(p.name+'.k48z'),p.with_name(p.name+'.k48z.json')
def process(p,action):
    assert approved(p)
    f,g=archive(p)
    if action=='pack' and not g.exists():
        sig=info(p);x=p.read_bytes();h=digest(x)
        if (p.parent/'sealed.json').is_file():
            q=json.loads((p.parent/'sealed.json').read_bytes())
            if q.get('files',{}).get(p.name)!=h:return 0
        y=encode(x)
        if len(y)>len(x)*.95:return 0
        assert x==decode(y)
        if not f.exists():write(f,y)
        info(f);assert f.read_bytes()==y and info(p)==sig and p.read_bytes()==x
        m=dict(original=str(p.relative_to(V)),stamp=sig,original_sha=h,archive_sha=digest(y),stored=len(y),code=digest(Path(__file__).read_bytes()))
        write(g,json.dumps(m,sort_keys=True).encode())
        del x,y
    info(g);info(f);m=json.loads(g.read_bytes())
    assert m['original']==str(p.relative_to(V))
    buf=f.read_bytes()
    assert digest(buf)==m['archive_sha'] and len(buf)==m['stored']
    z=decode(buf)
    assert len(z)==m['stamp'][2] and digest(z)==m['original_sha']
    if action=='restore' and not p.exists():
        write(p,z);os.chmod(p,m['stamp'][4]);os.utime(p,ns=(m['stamp'][3],)*2)
    release=0
    if p.exists():
        sig=info(p);assert p.read_bytes()==z and sig==info(p)
        if action=='pack':
            assert sig==m['stamp'] and digest(Path(__file__).read_bytes())==m['code']
            with journal.open('a') as r:r.write(json.dumps(m)+'\n');r.flush();os.fsync(r.fileno())
            assert f.read_bytes()==buf and info(p)==sig and json.loads(g.read_bytes())==m
            p.unlink()
            assert not p.exists() and digest(decode(f.read_bytes()))==m['original_sha']
            release=len(z)-len(buf)
    print(action,m['original'],len(z),len(buf),release,m['original_sha'],flush=True)
    return release
def main():
    action=sys.argv[1];assert action in ['pack','restore','check','list']
    prefix=sys.argv[2] if len(sys.argv)>2 else ''
    limit=int(sys.argv[3])*1000000 if len(sys.argv)>3 else 1100000000
    count=int(sys.argv[4]) if len(sys.argv)>4 else 5000
    src=(J/'reports/ply.txt').read_text().splitlines()
    todo=[]
    for s in src:
        n,k=s.split(' ',1);p=Path(k)
        if not k.startswith(str(V)+'/') or not str(p.relative_to(V)).startswith(prefix) or int(n)>limit:continue
        if not approved(p):continue
        if action in ('pack','list') and not p.exists():continue
        if action in ('restore','check') and not archive(p)[1].is_file():continue
        if action=='restore':assert prefix==str(p.relative_to(V))
        todo.append((int(n),p))
    todo=sorted(todo)[:count];print('scope',len(todo),sum(n for n,p in todo),flush=True)
    total=0
    for n,p in todo:
        if action=='list':print(n,p.relative_to(V))
        else:
            if action=='pack':assert info(p)[2]==n
            total+=process(p,action)
    print('OK',action,len(todo),total,flush=True)
if __name__=='__main__':main()
