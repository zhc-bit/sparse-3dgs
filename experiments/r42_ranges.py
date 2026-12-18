"""Verify, remove or reconstruct only the verified range-download duplicates
of the complete CamI2V checkpoint from E1. Never write to the checkpoint.
In cam.parts, run python -B recover_ranges.py restore to recreate every range.
"""
import argparse,os,stat,time,json,hashlib,tempfile
from pathlib import Path
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
HERE=ROOT/'sparse-e1-20261208/models'
PART=HERE/'cam.parts'
MODEL=HERE/'256_cami2v.pt'
FULL=5742264858
SHA='d2535497c3079465a139264e4f6a099d9603f5df1d8714f0220b59d55bb267a9'
LENGTH=1<<21
COUNT=(FULL+LENGTH-1)//LENGTH
NAMES={f'{i:06d}' for i in range(COUNT)}
PROOF=PART/'recovery_ranges.json'
SCRIPT=PART/'recover_ranges.py'
def check():
    assert __debug__ and COUNT==2739 and PART.resolve(strict=True)==PART
    assert HERE.resolve(strict=True)==HERE and ROOT in HERE.parents
    assert PART.is_dir() and os.getuid()==MODEL.stat().st_uid==PART.stat().st_uid
    assert not set(os.listdir(PART))-(NAMES|{SCRIPT.name,PROOF.name})
def info(p):
    assert p.resolve(strict=True)==p and ROOT in p.parents
    st=p.lstat()
    assert stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1
    return [st.st_size,st.st_dev,st.st_ino,st.st_mtime_ns,stat.S_IMODE(st.st_mode),st.st_gid]
def sha(p):
    meta=info(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<22),b''):h.update(b)
    assert info(p)==meta
    return h.hexdigest()
def install(dest,payload,mode=0o600,stamp=None):
    assert dest.parent==PART==PART.resolve(strict=True) and not dest.exists() and not dest.is_symlink()
    assert dest in (PROOF,SCRIPT) or dest.name in NAMES
    with tempfile.NamedTemporaryFile(dir=PART,delete=False,prefix='.range-',suffix='.partial') as f:
        tmp=Path(f.name);assert f.write(payload)==len(payload)
        f.flush();os.fchmod(f.fileno(),mode);os.fsync(f.fileno())
    if stamp is not None:os.utime(tmp,ns=(stamp,stamp))
    assert tmp.read_bytes()==payload
    os.link(tmp,dest);tmp.unlink()
    assert info(dest)[0]==len(payload)
def flush():
    fd=os.open(str(PART),os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def verify_path(i):
    z=PART/f'{i:06d}';assert z.name in NAMES and z.parent==PART and z.resolve()==z
    return z
def iterate():
    prev=info(MODEL);assert prev[0]==FULL
    h=hashlib.sha256()
    with MODEL.open('rb') as g:
        for i in range(COUNT):
            block=g.read(LENGTH);assert len(block)==min(FULL-LENGTH*i,LENGTH)
            h.update(block)
            yield i,verify_path(i),block,hashlib.sha256(block).hexdigest()
        assert g.read(1)==b''
    assert h.hexdigest()==SHA and info(MODEL)==prev
def compare(f,b):
    meta=info(f);assert meta[0]==len(b) and meta[4]==0o600
    assert f.read_bytes()==b and info(f)==meta
    return meta
def plan():
    m=info(MODEL);items=[]
    for i,z,b,h in iterate():
        attrs=compare(z,b)
        assert attrs[5]==m[5]
        items.append(dict(name=z.name,segment=h,offset=i*LENGTH,original=attrs))
    assert len(items)==COUNT and info(MODEL)==m
    source=Path(__file__).resolve()
    if not SCRIPT.exists():install(SCRIPT,source.read_bytes())
    assert sha(SCRIPT)==sha(source)
    data=dict(source=str(MODEL),sha256=SHA,state=m,script=sha(SCRIPT),ranges=items,
              command=['python','-B',str(SCRIPT),'restore'])
    payload=(json.dumps(data,indent=1,sort_keys=True)+'\n').encode('utf8')
    if not PROOF.exists():install(PROOF,payload)
    assert sha(PROOF)==hashlib.sha256(payload).hexdigest()
    flush();print('RANGE1-PROOF',COUNT,FULL,sha(PROOF),flush=True)
def verified():
    data=json.loads(PROOF.read_bytes())
    assert data['source']==str(MODEL) and data['sha256']==SHA and sha(MODEL)==SHA
    assert sha(SCRIPT)==sha(Path(__file__).resolve())==data['script']
    assert len(data['ranges'])==COUNT
    return data
def run(action,seal):
    check()
    if action=='plan':return plan()
    code=sha(PROOF);manifest=verified();n=used=0
    m=info(MODEL)
    if action=='release':
        assert code==seal and m==manifest['state']
        assert manifest['script']==sha(Path(__file__).resolve())
    for i,z,b,h in iterate():
        r=manifest['ranges'][i]
        assert z.name==r['name'] and r['segment']==h and r['offset']==i*LENGTH
        if action=='release' and z.exists():
            # No directories, links, changed paths, shared inodes, unusual attributes,
            # unexpected file permissions, mismatching bytes or unfrozen source.
            assert info(MODEL)==m and PART.resolve(strict=True)==PART
            assert not set(os.listxattr(z))-{'trusted.lov','lustre.lov'}
            assert compare(z,b)==r['original']
            assert z==verify_path(i) and info(z)==r['original']
            z.unlink()
            n+=1;used+=len(b)
        elif action=='restore' and not z.exists():
            install(z,b,r['original'][4],r['original'][3]);compare(z,b)
            n+=1;used+=len(b)
        elif z.exists():compare(z,b)
        else:assert not z.is_symlink()
        if (i+1)%500==0:print('RANGE1-PROGRESS',action,i+1,n,flush=True)
    flush();check()
    left=len(set(os.listdir(PART))&NAMES)
    assert info(MODEL)==m and sha(PROOF)==code and sha(SCRIPT)==manifest['script']
    if action=='release':assert left==0 and sha(MODEL)==SHA
    if action=='restore':assert left==COUNT
    print('RANGE1',action,COUNT,n,used,left,code,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['plan','verify','release','restore'])
    p.add_argument('--seal');q=p.parse_args();run(q.action,q.seal)
