"""Reversible duplicate coalescing for static historical outputs only.
Read-only experiment receipts may still be used at all original paths.
Usage r48_dedup.py audit|link|check <batch> <min_bytes> [max_bytes]
      r48_dedup.py unshare <batch> <relative path>
Only byte-identical, user-owned single-link regular files of identical mode, gid,
device and SHA, under completed old experiments. No images, inputs, environments,
datasets, mounts, weights, camera records, scripts, or active work.
"""
import os,sys,stat,time,hashlib,json,re,collections
from pathlib import Path
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
J=Path(os.environ['J'])
assert __debug__ and V in J.parents and J.resolve()==J
mode,label=sys.argv[1:3]
assert re.fullmatch('[a-zA-Z0-9]+',label) and mode in ('audit','link','check','unshare')
journal=J/'reports'/('dedup-'+label+'.jsonl')
def custom(p):
    # lustre.lov belongs to the filesystem and describes the inode layout.
    # All user, security and ACL attributes remain explicit exclusions.
    return set(os.listxattr(p))-{'lustre.lov'}
def candidate(s):
    t=Path(s);a=t.parts
    if not re.fullmatch('sparse-round([1-9]|[1-3][0-9]|4[0-6])',a[0]) or len(a)<4:return False
    if not re.fullmatch(r'(job|audit)-[0-9]+',a[1]):return False
    if not re.fullmatch(r'[A-Za-z0-9_.+/-]+',s) or '..' in a or t.is_absolute():return False
    if t.suffix not in ('.npz','.npy','.pt','.pth','.bin','.zip','.vrarch','.png'):return False
    if any(x.lower() in ('data','src','datasets','original','raw','inputs','test','input','checkpoints','cache','weights','calibration','vendor','checkpoints_cache','truth','external','images','image','cameras','models_cache','archives','resources','checkpoints-raft','env','tools','pretrained','recovery','downloads') or x.lower().startswith(('env-','cache-','conda','venv','hf-','torch-','.','model-weights')) for x in a[2:]):return False
    if t.suffix in ('.pt','.pth','.bin') and not (t.name.startswith(('chkpnt','latest.','budget-','trial-','angles.bin','model_step','state.'))):return False
    if t.suffix=='.png' and 'results' not in a:return False
    return re.match(r'(\d|reports$|results$|e2|metrics|controls|diagnostic|mip|knn-verify|output|fit|continuation|follow-up|resume)',a[2]) is not None
def stamp(p):
    t=p.lstat()
    assert os.getuid()==t.st_uid and p.resolve(strict=True)==p and V in p.parents and stat.S_ISREG(t.st_mode)
    assert candidate(str(p.relative_to(V)))
    return [t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_gid,stat.S_IMODE(t.st_mode),t.st_nlink]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def sample(p):
    s=p.stat().st_size
    with p.open('rb') as f:
        h=hashlib.sha256()
        for q in (0,s//2,s-16384):
            f.seek(q);h.update(f.read(16384))
    return h.hexdigest()
def journal_record(v):
    assert journal.resolve()==journal
    with journal.open('a') as fd:
        fd.write(json.dumps(v,sort_keys=True)+'\n');fd.flush();os.fsync(fd.fileno())
def replace(a,b,aa,bb,h):
    assert aa[0]==bb[0] and aa[1]!=bb[1] and aa[2]==bb[2] and aa[4:6]==bb[4:6] and bb[-1]==1
    assert aa==stamp(a) and bb==stamp(b) and not custom(a) and not custom(b)
    tmp=b.with_name('.48link-'+str(os.getpid())+'-'+str(bb[1]))
    assert not tmp.exists() and not tmp.is_symlink()
    os.link(a,tmp)
    try:
        assert os.path.samefile(a,tmp) and digest(tmp)==digest(b)==h and stamp(b)==bb and stamp(a)[:-1]==aa[:-1]
        val=dict(copy=str(a.relative_to(V)),duplicate=str(b.relative_to(V)),bytes=bb[2],original=bb,sha256=h,source=aa,code=digest(Path(__file__)))
        journal_record(val)
        os.replace(tmp,b)
        assert os.path.samefile(a,b) and stamp(b)[:-1]==aa[:-1] and digest(b)==h
    finally:
        if tmp.exists() and os.path.samefile(a,tmp):tmp.unlink()
def verify():
    rows=[json.loads(x) for x in journal.read_text().splitlines()]
    for r in rows:
        if mode=='unshare' and r['duplicate']!=sys.argv[3]:continue
        a=V/r['copy'];b=V/r['duplicate']
        x,y=stamp(a),stamp(b)
        assert digest(a)==digest(b)==r['sha256'] and y[2]==r['bytes']
        if mode=='unshare':
            if not os.path.samefile(a,b):return
            temp=b.with_name('.48restore-'+str(os.getpid()))
            with a.open('rb') as f,temp.open('xb') as g:
                for part in iter(lambda:f.read(4<<20),b''):g.write(part)
                g.flush();os.fsync(g.fileno())
            os.chmod(temp,r['original'][5]);os.utime(temp,ns=(r['original'][3],)*2)
            assert digest(temp)==r['sha256'] and stamp(a)==x and stamp(b)==y
            os.replace(temp,b)
            assert not os.path.samefile(a,b) and digest(b)==r['sha256']
            print('RESTORED',b);return
    assert mode=='check'
    print('VERIFIED',len(rows),sum(r['bytes'] for r in rows))
def main():
    if mode in ('check','unshare'):return verify()
    lo=int(sys.argv[3]);hi=int(sys.argv[4]) if len(sys.argv)>4 else 2000000000
    buckets=collections.defaultdict(list)
    for line in (J/'reports/files48.txt').read_text().splitlines():
        if len(line.split(' ',3))!=4:continue
        n,links,inode,s=line.split(' ',3)
        if n.isdigit() and lo<=int(n)<hi and links=='1' and candidate(s):buckets[int(n)].append((V/s,int(inode)))
    saved=0;count=0
    for n,files in sorted(buckets.items(),reverse=True):
        if len(files)<2:continue
        groups=collections.defaultdict(list)
        for p,ino in files:
            if not p.exists():continue
            st=stamp(p)
            if st[-1]!=1 or st[1]!=ino or st[2]!=n or custom(p):continue
            groups[st[0],st[4],st[5],sample(p)].append((p,st))
        for pairs in groups.values():
            if len(pairs)<2:continue
            match={}
            for p,st in sorted(pairs):
                h=digest(p);assert stamp(p)==st
                if h not in match:match[h]=p;continue
                a=match[h]
                if mode=='link':replace(a,p,stamp(a),st,h)
                count+=1;saved+=n
                print(mode,count,n,saved,str(p.relative_to(V)),h,flush=True)
    print('DONE',mode,count,saved,flush=True)
if __name__=='__main__':main()
