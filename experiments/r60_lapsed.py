"""Verified, lossless compaction of old diagnostic exports. No measurements are replaced.
Usage: python r60_lapsed.py list|pack|check|restore [prefix] [max_input_MB] [max_count]
"""
import os,sys,json,re,struct,hashlib,zlib,stat,time
from pathlib import Path
import numpy as np
J=Path(os.environ['J'])
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
assert __debug__ and J.resolve()==J and V in J.parents and J.name.startswith('job-')
journal=J/'reports/packed-60-retired.jsonl'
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
    return zlib.compress(x.tobytes(),3)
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
# Only completed four-scene, stopped development comparisons. Never current
# references (including all R54C, R54E and R55B), the six, or the formal model.
NAMES={
 'R53B':'Restore','R53C':'Amount Local','R53D':'Global Barrier Direct',
 'R54B':'Fixed Wide Span','R55C':'Reach Product Random Local',
 'R56A':'UA AC AU CA','R56B':'Bare Exact Mass Shape','R56D':'PermN ZeroN RegN FlatN',
 'R57A':'OneSide TwoSide Equal Point','R57B':'WriteS Transfer Matched Witness','R57C':'Nearest Append ValidMix Majority',
 'R58A':'BothPairs MovedMap OtherPair SamePair','R58B':'Geometry Footprint Opposite','R58C':'Matched Single Fork'}
def approved(p):
    if (J/'results') not in p.parents or p.parent.resolve()!=p.parent or p.is_symlink():return False
    t=p.relative_to(J/'results').parts
    return (len(t)==4 and t[0] in NAMES and t[1] in ('scan24','scan37','scan40','scan106') and
            t[2] in NAMES[t[0]].split() and t[3]=='surface.ply')
def provenance(p):
    assert approved(p)
    folder=p.parents[2]
    def readloc(file,h=None):
        assert file.resolve()==file and file.is_file()
        blob=file.read_bytes()
        if h is not None:assert digest(blob)==h
        return json.loads(blob)
    n=p.parents[1].name[4:]
    lock=readloc(folder/'dev-sealed.json')
    assert set(lock)=={'24','37','40','106'}
    v=readloc(p.parents[1]/'sealed.json',lock[n])
    q=readloc(p.parent/'verified.json',v['cells'][p.parent.name])
    h=q['files']['surface.ply']
    assert q['mesh']['sha']==h
    score=folder.with_name(folder.name+'-score')/'dev/both.csv'
    assert score.resolve()==score
    import csv
    rows=[a for a in csv.DictReader(score.read_text().splitlines()) if a['scan']==n and a['tag']==p.parent.name]
    assert len(rows)==1 and rows[0]['mesh']==h
    return h
def archive(p):
    return p.with_name(p.name+'.k60rm'),p.with_name(p.name+'.k60rm.json')
def process(p,action):
    assert approved(p)
    f,g=archive(p)
    if action=='pack' and not g.exists():
        assert not p.is_symlink() and p.resolve()==p and 0<info(p)[2]<=150000000
        sig=info(p);x=p.read_bytes();h=digest(x)
        if set(os.listxattr(p))-{'lustre.lov'}:return 0
        assert h==provenance(p)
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
    assert len(z)==m['stamp'][2] and digest(z)==m['original_sha']==provenance(p)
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
    assert J==V/'sparse-round48/job-26122025' and journal.resolve()==journal
    if action=='pack':
        assert int((J/'logs/60duB.log').read_text().split()[0])+490000000<1024000000000 and (J/'logs/60duB.rc').read_text().strip()=='0'
    src=[]
    inos={}
    for line in (J/'reports/inv60raw.txt').read_text().splitlines():
        if line.endswith('.ply') and len(line.split(' ',3))==4:
            n,links,inode,rel=line.split(' ',3);inos[str(V/rel)]=int(inode)
            if links=='1' and n.isdigit() and rel.startswith('sparse-round'):src.append(n+' '+str(V/rel))
    todo=[]
    for s in src:
        n,k=s.split(' ',1);p=Path(k)
        if not k.startswith(str(V)+'/') or not str(p.relative_to(V)).startswith(prefix) or int(n)>limit:continue
        if p.name!='surface.ply' or not approved(p):continue
        if action in ("list","pack") and archive(p)[1].exists():continue
        if action in ('pack','list') and not p.exists():continue
        if action in ('restore','check') and not archive(p)[1].is_file():continue
        if action=='restore':assert prefix==str(p.relative_to(V))
        todo.append((int(n),p))
    todo=sorted(todo)[:count];print('scope',len(todo),sum(n for n,p in todo),flush=True)
    total=0
    if action=='pack':
        for n,p in todo:assert 0<n<79000000 and provenance(p)
    for n,p in todo:
        if action=='list':print(n,p.relative_to(V))
        else:
            if action=='pack' and (p.stat().st_size>150000000 or p.lstat().st_nlink!=1 or p.lstat().st_ino!=inos[str(p)] or info(p)[2]!=n):continue
            try:total+=process(p,action)
            except (AssertionError,ValueError) as exc:
                if action!='pack' or not p.exists() or archive(p)[1].exists():raise
                print('SKIP',p.name,str(exc)[:120],flush=True)
    print('OK',action,len(todo),total,flush=True)
if __name__=='__main__':main()
