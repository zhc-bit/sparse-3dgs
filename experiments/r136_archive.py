"""Reversibly store only explicitly retired controls on development scenes.
Locked experiment records and original metric tables stay at their paths.
No access to formal models, active references, raw data or other scenes."""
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
PINS={'R70A':'d3fb46610831d54cf65969fb8e42c08e90ac416e307b11bcf85d6015cb70edf9',
'R80A':'11f135e01c0046f36c5d577514355b974aca1ef7447583e6a5f9d9b9b4196895',
'R83A':'92aecdba7ff4d20ec5a53b13b2ca2ea4784a6c186845a02f481f27abcf0cebbf',
'R87A':'604988f915ce58eff36f092a28b69dde430b5e7e29c3fc3954d7dd3633617d35',
'R91A':'f3f9d005504a5cebe8154f16fd70d908f1daf2de0fb2589bc14a86b6c6719fc2'}
NAMES={'R70A':'SurfaceCheck SelfTarget','R80A':'Conditional ZeroMiss Cover','R83A':'Once Balanced','R87A':'RaiseOnly SameAmount RayKeep','R91A':'Sensor SensorMass'}
assert J==V/'sparse-round48/job-26122025'
LEDGER={J/'results'/tag/f'scan{n}'/arm/'surface.ply' for tag in NAMES for arm in NAMES[tag].split() for n in (24,37,40,106)}
assert len(LEDGER)==48
digest=sha
def approved(p):
    if (J/'results') not in p.parents or p.parent.resolve()!=p.parent or p.is_symlink():return False
    t=p.relative_to(J/'results').parts
    return (len(t)==4 and t[0] in NAMES and t[1] in ('scan24','scan37','scan40','scan106') and
            t[2] in NAMES[t[0]].split() and t[3]=='surface.ply')
def provenance(f):
    p=f.with_name("surface.ply")
    assert approved(p)
    folder=p.parents[2]
    def readloc(file,h=None):
        assert file.resolve()==file and file.is_file()
        blob=file.read_bytes()
        if h is not None:assert digest(blob)==h
        return json.loads(blob)
    n=p.parents[1].name[4:]
    lock=readloc(folder/'dev-sealed.json',PINS[folder.name])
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
    assert p in LEDGER
    if f.name=='angles.bin':
        field=readloc(p.with_name('field.json'),q['files']['field.json'])
        assert field['files'][f.name]==q['files'][f.name] and field['count']==1016064
    return q['files'][f.name]
def eligible(f):
    p=f.with_name('surface.ply')
    return 'stopped136' if f.name in ['angles.bin','geometry.npz','surface.ply'] and p in LEDGER and approved(p) else None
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
    return V/t[0]/t[1]/'k136a-blocks',f.with_name(f.name+'.k136an.json')
def packmat(data,s):
    x=np.frombuffer(data,np.uint8).reshape(-1,s).T.copy()
    x[:,1:]-=x[:,:-1]
    return zlib.compress(x.tobytes(),3)
def unpackmat(buf,s):
    y=np.frombuffer(zlib.decompress(buf),np.uint8).reshape(s,-1)
    return np.cumsum(y,axis=1,dtype=np.uint8).T.copy().tobytes()
def encode_ply(x):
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
def decode_ply(x):
    assert x[:4]==b'K48A'
    a,s,l=struct.unpack('<III',x[4:16]);b=a+16;c=b+l
    assert 0<a<=4096 and 12<=s<=1024 and c<=len(x)
    return x[16:b]+unpackmat(x[b:c],s)+(unpackmat(x[c:],13) if c<len(x) else b'')

def encode(x):
    # Preserve numeric bit patterns, including infinities, signed zero and NaNs.
    if x.startswith(b'ply\n'):return b'P'+encode_ply(x)
    if not x.startswith(b'\x93NUMPY') and len(x)>13000000:
        t=len(x)%12
        a=np.frombuffer(x,np.uint8,offset=t).reshape(-1,12).T.copy()
        return b'A'+bytes([t])+x[:t]+zlib.compress(a.tobytes(),3)
    try:
        fp=io.BytesIO(x);v=np.lib.format.read_magic(fp)
        shape,order,dtype=(np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(fp)
        pos=fp.tell();stride=dtype.itemsize
        if dtype.hasobject or stride not in [2,4,8] or (len(x)-pos)%stride or len(x)<65536:raise ValueError()
    except (ValueError,IndexError,EOFError,TypeError):return b'R'+zlib.compress(x,1)
    if len(shape)>1 and shape[-1] in (2,3,4) and not order:stride*=shape[-1]
    a=np.frombuffer(x,np.uint8,offset=pos).reshape(-1,stride).T.copy()
    # Independent byte planes. Subtract neighboring high bytes where smooth.
    if a.shape[1]>1:
        a[-1:,1:]-=a[-1:,:-1]
    return b'N'+struct.pack('<II',pos,stride)+x[:pos]+zlib.compress(a.tobytes(),2)
def decode(y):
    if y[:1]==b'P':return decode_ply(y[1:])
    if y[:1]==b'A':
        t=2+y[1];return y[2:t]+np.frombuffer(zlib.decompress(y[t:]),np.uint8).reshape(12,-1).T.copy().tobytes()
    if y[:1]==b'R':return zlib.decompress(y[1:])
    assert y[:1]==b'N'
    pos,s=struct.unpack('<II',y[1:9]);off=9+pos
    assert 0<pos<65536 and s in [2,4,6,8,12,16,24,32]
    a=np.frombuffer(zlib.decompress(y[off:]),np.uint8).reshape(s,-1).copy()
    a[-1]=a[-1].cumsum(dtype=np.uint8)
    return y[9:off]+a.T.copy().tobytes()
def pieces(x):
    with zipfile.ZipFile(io.BytesIO(x)) as z:
        entries=sorted(z.infolist(),key=lambda e:e.header_offset)
    if not entries or len(entries)>800:return []
    out=[];prev=0
    for t in entries:
        o=t.header_offset;start=o+30+sum(struct.unpack('<HH',x[o+26:o+30]))
        if t.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED) or t.flag_bits & 1:return []
        if start>prev:out.append(x[prev:start])
        prev=start+t.compress_size
        assert o<start<=prev<=len(x)
        if start<prev:out.append(x[start:prev])
    if prev<len(x):out.append(x[prev:])
    return out
def part(root,h):
    assert re.fullmatch('[a-f0-9]{64}',h)
    return root/h[:2]/(h+'.k136ab')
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
    if any(f.with_name(f.name+a).exists() for a in ('.k48n.json','.k51n.json','.k52n.json')):return 0
    if set(os.listxattr(f))-{'lustre.lov'}:return 0
    stamp=sig(f);x=f.read_bytes();total=len(x)
    assert total==stamp[2] and total<90000000 and sha(x)==provenance(f)
    if f.name in ('angles.bin','surface.ply'):
        if not 1000000<len(x)<90000000:return 0
        blocks=[x]
    else:
        if not x.startswith(b'PK'):return 0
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
    if cost+len(manifest)+12288>=total*.95:return 0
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
        m,x=reconstruct(p);assert sha(x)==provenance(p)
        create(p,x);os.chmod(p,m['sig'][4]);os.utime(p,ns=(m['sig'][3],)*2)
        assert sha(p.read_bytes())==m['sha256']
        print('RESTORE',p,flush=True);return
    if mode=='check':
        assert group=='stopped136'
        book=J/'reports'/('cold-'+group+'.jsonl')
        assert book.resolve()==book and re.fullmatch('[a-zA-Z0-9]+',group)
        n=0
        for l in book.read_text().splitlines():
            row=json.loads(l);p=V/row['path']
            assert eligible(p)==group and row['manifest']==sha(where(p)[1].read_bytes())
            assert sha(reconstruct(p)[1])==row['sha']==provenance(p);n+=1
        print('CHECK',group,n);return
    assert mode in ('scan','pack')
    assert group=='stopped136' and mode in ('scan','pack')
    before=int((J/'logs/132duA.log').read_text().split()[0])
    assert before+370000000+560000000+109000000+250000000<1024000000000
    total=0;count=0
    for f in [p.with_name(n) for n in ['surface.ply','geometry.npz','angles.bin'] for p in sorted(LEDGER) if p.with_name(n).is_file() or where(p.with_name(n))[1].exists()]:
        assert eligible(f)==group
        if not f.exists():
            assert reconstruct(f)[0]['sha256']==provenance(f)
            continue
        if f.stat().st_nlink!=1:continue
        stamp=sig(f)
        if mode=='scan':
            assert sha(f.read_bytes())==provenance(f)
            total+=stamp[2];count+=1
        else:
            gain=pack(f,group)
            if gain:
                count+=1;total+=gain
                print('COLD',count,total,gain,f,flush=True)
    print('TOTAL',mode,group,count,total,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
