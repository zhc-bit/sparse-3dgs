"""Reversible storage for selected superseded numerical controls.
Each array payload stored once per historical job. All ZIP/NPY header bytes and
footers preserved. No changes to retained CPU/GPU code, source material,
reconstruction references, old measurements, masks, model weights or logs.
Usage scan|pack GROUP; check GROUP; restore VRLab-relative-original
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
    rel=f.relative_to(V);t=rel.parts
    if len(t)<5 or not re.fullmatch('sparse-round([4-9]|[12][0-9]|3[0-9]|4[0-6])',t[0]):return
    if not re.fullmatch(r'(job|audit)-\d+',t[1]) or not re.fullmatch(r'[a-zA-Z0-9_.+/-]+',str(rel)) or '..' in t:return
    if f.suffix!='.npz' or any(u.startswith(('.', 'env-', 'hf-', 'torch-','conda','venv')) or u.lower() in ('data','raw','datasets','input','inputs','truth','gt','source','sources','external','reference','weights','images','image','eval-dtu','downloads','calibration','recovery','dtu_mesh_eval','src','model','original','pretrained','models','checkpoints','config','official','baselines','proofs','real') for u in t):return
    if f.name.startswith(('gt','GT','input','camera','depth_map','mask','truth','source','evidence','prior','anchor','poses','calib')):return
    n=int(t[0].split('round')[1])
    if n==43 and t[2]=='results' and re.match('43[BCD]',t[3]) and re.fullmatch(r'(step\d+|[a-zA-Z0-9]+24|SH[123]|color|geometry|field)\.npz',f.name):return 'colour43'
    if n==44 and t[2] in ('mip3','mip5') and f.name in ('SH1.npz','SH3.npz','field.npz','geometry.npz','color.npz','step24.npz'):return 'mip'
    if n==46 and t[2]=='results' and re.match('46(A-|B-field|B-reallocate|C-|D-clock|G-|H-once|I-|J-compact|M[0-9A-Z-])',t[3]) and f.name in ('SH1.npz','SH3.npz','field.npz','geometry.npz','color.npz','state.npz','step24.npz','median.npz'):return 'controls46'
    if 4<=n<=27 and re.match(r'(\d|e2-surface-v2|metrics|follow-up|controls|continuation-|results|diagnostic)',t[2]) and re.fullmatch(r'(assembled|render|assembled-state|state|maps|traces|hits|replay|candidates|proposal|snapshot|visible|field|trial|scored|layers|correction|readout|volume|point|match|fused|transport|aux|colors|samples|output|displaced|seen|support|draft|rays|grid|block|selection)([-_a-zA-Z0-9]*)\.npz',f.name):return 'early'
    if 28<=n<=40 and re.match(r'(\d|results|diagnostic)',t[2]) and re.fullmatch(r'(state|Atlas|Cross|Unsigned|Free|Middle|mid|pose|paired|global|control|support|visibility|hits|penalty|paint|Fake|wrong|space|local|plain|shift|joint|rawfield|tuned|candidate|field|alternate|draft|solution|readout|smooth|fused|trial|size|coarse|fine|response|debug|interval|motion|sample|branch|variant|early|fit|proposal|adjust|probe|neighbour|cycle|replay|trace)([_a-zA-Z0-9-]*)\.npz',f.name,re.I):return 'controls'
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
    return V/t[0]/t[1]/'k48-parts',f.with_name(f.name+'.k48n.json')
def encode(x):
    # Preserve numeric bit patterns, including infinities, signed zero and NaNs.
    try:
        fp=io.BytesIO(x);v=np.lib.format.read_magic(fp)
        shape,order,dtype=(np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(fp)
        pos=fp.tell();stride=dtype.itemsize
        if dtype.hasobject or stride not in [2,4,8] or (len(x)-pos)%stride or len(x)<65536:raise ValueError()
    except (ValueError,IndexError,EOFError,TypeError):return b'R'+zlib.compress(x,1)
    a=np.frombuffer(x,np.uint8,offset=pos).reshape(-1,stride).T.copy()
    # Independent byte planes. Subtract neighboring high bytes where smooth.
    if a.shape[1]>1:
        a[-1:,1:]-=a[-1:,:-1]
    return b'N'+struct.pack('<II',pos,stride)+x[:pos]+zlib.compress(a.tobytes(),2)
def decode(y):
    if y[:1]==b'R':return zlib.decompress(y[1:])
    assert y[:1]==b'N'
    pos,s=struct.unpack('<II',y[1:9]);off=9+pos
    assert 0<pos<65536 and s in [2,4,8]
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
        if t.compress_type!=zipfile.ZIP_STORED or t.flag_bits & 1:return []
        if start>prev:out.append(x[prev:start])
        prev=start+t.compress_size
        assert o<start<=prev<=len(x)
        if start<prev:out.append(x[start:prev])
    if prev<len(x):out.append(x[prev:])
    return out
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
        for l in book.read_text().splitlines():
            row=json.loads(l);p=V/row['path']
            assert eligible(p)==group and row['manifest']==sha(where(p)[1].read_bytes())
            assert sha(reconstruct(p)[1])==row['sha'];n+=1
        print('CHECK',group,n);return
    assert mode in ('scan','pack')
    files=[]
    for r in (J/'reports/files48.txt').read_text().splitlines():
        if not r.endswith('.npz'):continue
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
