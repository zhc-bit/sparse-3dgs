"""Byte-identical deduplication confined to completed R42 SfM copies.

Only enumerated, independent, read-only-after-fit inputs are eligible. No
edits to earlier experiments or to any log, receipt, model or output mesh.
A hash-pinned plan must be reviewed before applying or restoring links.
"""
import os,sys,json,hashlib,shutil,uuid,stat,argparse,collections,time
from pathlib import Path
R=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
W=Path(os.environ['W'])
assert __debug__ and W==R/'sparse-round42/job-18193332' and W==W.resolve(strict=True)
ROOT=W/'reports/storage'
SCENES={'dev':(24,37,40,106),'seen':(55,63,65,69,83,97)}
NAMES=['points.ply','sparse/0/points3D.txt','sparse/0/points3D.bin','sparse/0/points3D.ply',
    'sparse/0/images.txt','sparse/0/images.bin']+[f'{folder}/{v:06d}.{ext}' for folder,ext in [
    ('images','png'),('pointmaps','json')] for v in (22,25,28)]
def safe(p):
    assert W in p.parents and p.resolve(strict=True)==p and stat.S_ISREG(p.lstat().st_mode)
    return p
def sha(p):
    h=hashlib.sha256()
    with safe(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def same(a,b):
    with safe(a).open('rb') as f,safe(b).open('rb') as g:
        while True:
            x=f.read(2**20);y=g.read(2**20)
            if x!=y:return False
            if not x:return True
def store(p,q):
    assert ROOT==ROOT.resolve() and W in ROOT.parents and p.parent==ROOT
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert read(p)==q
    else:
        with p.open('x') as f:json.dump(q,f,sort_keys=True,indent=2);f.flush();os.fsync(f.fileno())
    return sha(p)
def read(p):return json.loads(safe(p).read_text())
def describe(p):
    s=safe(p).stat()
    assert not set(os.listxattr(p))-{'system.posix_acl_access','lustre.lov','trusted.lov'}
    acl={k:os.getxattr(p,k).hex() for k in os.listxattr(p) if k=='system.posix_acl_access'}
    return dict(path=str(p.relative_to(W)),hash=sha(p),size=s.st_size,blocks=s.st_blocks,mtime=s.st_mtime_ns,
                mode=s.st_mode,uid=s.st_uid,gid=s.st_gid,ino=s.st_ino,dev=s.st_dev,acl=acl)
def paths(n,split):
    assert n in SCENES[split]
    home=W/'results' if split=='dev' else W/'results/42E'
    d=home/'42C'/f'scan{n}'
    assert d==d.resolve(strict=True)
    for k in ('M0','M1'):
        safe(d/k/'alignment.json')
        if split=='dev':
            safe(d/'models'/k/'r42-done.json');safe(d/'final_meshes'/k/'r42-done.json')
        else:
            for flag in ['native','prior-'+k,'compare','train-'+k,'grid']:
                safe(home/'logs'/f'scan{n}'/flag/'verified.json')
    for name in NAMES:
        yield [d/v/name for v in ('shared','M0','M1') if (d/v/name).exists()]
def make_plan(split):
    rows=[]
    for n in SCENES[split]:
        for group in paths(n,split):
            by=collections.defaultdict(list)
            for f in group:
                meta=describe(f)
                if f.stat().st_nlink!=1:continue
                by[tuple(str(meta[k]) for k in ['dev','hash','size','mode','uid','gid','acl'])].append(meta)
            for g in by.values():
                if len(g)<2:continue
                for y in g[1:]:
                    assert same(W/g[0]['path'],W/y['path'])
                rows.append(g)
    assert rows
    return dict(groups=rows,split=split,script=sha(Path(__file__)),candidates=sum(len(g)-1 for g in rows),
                estimate=sum(d['blocks']*512 for g in rows for d in g[1:]))
def check(f,v):
    assert f==W/v['path'] and sha(f)==v['hash']
    s=f.stat();assert (s.st_mode,s.st_size,s.st_uid,s.st_gid,s.st_dev)==(v['mode'],v['size'],v['uid'],v['gid'],v['dev'])
def execute(m,action):
    allpaths={p for n in SCENES[m['split']] for group in paths(n,m['split']) for p in group}
    assert all(W/x['path'] in allpaths for g in m['groups'] for x in g)
    count=saved=0
    for g in m['groups']:
        ref=W/g[0]['path'];check(ref,g[0]);assert ref.stat().st_ino==g[0]['ino']
        for item in g[1:]:
            dst=W/item['path'];check(dst,item)
            assert same(ref,dst)
            if (action=='apply')!=dst.samefile(ref):
                tmp=dst.with_name('.r42-validated-'+uuid.uuid4().hex)
                assert not tmp.exists() and not tmp.is_symlink()
                if action=='apply':
                    assert dst.stat().st_nlink==1 and describe(dst)==item
                    os.link(ref,tmp,follow_symlinks=False)
                else:
                    assert dst.samefile(ref)
                    with tmp.open('xb') as out,dst.open('rb') as inp:
                        shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
                    shutil.copystat(ref,tmp)
                    os.utime(tmp,ns=(ref.stat().st_atime_ns,item['mtime']))
                assert sha(tmp)==item['hash'] and same(tmp,dst)
                assert tmp.stat().st_mode==dst.stat().st_mode and tmp.stat().st_uid==dst.stat().st_uid and tmp.stat().st_gid==dst.stat().st_gid
                check(dst,item);os.replace(tmp,dst)
            check(dst,item);assert dst.samefile(ref)==(action=='apply')
            count+=1;saved+=item['blocks']*512
        check(ref,g[0])
        assert ref.stat().st_nlink==(len(g) if action=='apply' else 1)
    assert (count,saved)==(m['candidates'],m['estimate'])
    return dict(operation=action,copies=count,logical_bytes_released=saved if action=='apply' else 0,all_bytes_verified=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['plan','apply','restore'])
    p.add_argument('split',choices=list(SCENES));p.add_argument('--digest')
    o=p.parse_args();f=ROOT/(o.split+'-twins.json')
    if o.operation=='plan':
        z=make_plan(o.split);h=store(f,z)
        print('PLAN42',o.split,len(z['groups']),z['candidates'],z['estimate'],flush=True);print(h,flush=True)
    else:
        assert o.digest==sha(f);q=read(f)
        assert q['split']==o.split and q['script']==sha(Path(__file__))
        if o.operation=='apply':assert not (ROOT/(o.split+'-restore.json')).exists()
        meta=execute(q,o.operation);meta['plan']=o.digest;h=store(ROOT/(o.split+'-'+o.operation+'.json'),meta)
        print('TWINS42',meta['operation'],meta['copies'],meta['logical_bytes_released'],meta['all_bytes_verified'],flush=True);print(h)
if __name__=='__main__':main()
