"""R34X. Evaluation-only, immutable training receipts before any additional view.
No input reconstruction module imports this file. Original four views are reused by hash.
"""
from .r34_photo import *
from .r32_acquire import REVISION,ARCHIVES,RangeReader,selected_info,acquire,atomic_json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse, tempfile, subprocess, re, hashlib, os, zipfile, json,io as buffer
SIDE=(23,24,26,27)
ALL=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47)
OTHER=tuple(v for v in ALL if v not in SIDE)
assert len(set(ALL))==25 and len(OTHER)==21 and not set(ALL).intersection(SOURCES)
def map34x(ns):
    f='34E' if ns==DEV else '34ET';g='34A' if ns==DEV else '34T'
    m='34M' if ns==DEV else '34MT';c='34Sr' if ns==DEV else '34ST'
    bank={'native':(m,'native',m+'Full'),'shared':(m,'shared',m+'Full'),'s2':(c,'s2',c+'Full'),
          'middle':(f+'Photo','middle',f+'Full'),'forwrgb':(f+'Light','forwrgb',f+'Full'),
          'bothrgb':(f+'Light','bothrgb',f+'Full'),'rawsensor':(g+'Light','bothrgb',g+'Full')}
    if ns==DEV:bank.update(Band=('34Gr','Band','34GrFull'),Risk1=('34WF','Risk1','34WFFull'),
                           Risk4=('34WF','Risk4','34WFFull'))
    return {k:list(v) for k,v in bank.items()}
def target(ns):
    assert ns in [DEV,TRANSFER]
    return scoped(home()/'audit'/('span_dev' if ns==DEV else 'span_transfer'))
def ready(ns):
    b=map34x(ns);stages=sorted(set(x[0] for x in b.values()))
    for s in stages+(['34TSeal','34UVSeal'] if ns==TRANSFER else []):
        assert (home()/('meta/'+s+'.rc')).read_text().strip()=='0',s
    locks={s:freeze(s,ns) for s in stages}
    if ns==TRANSFER:
        main=io.read(home()/'34TSeal/frozen.json');aux=io.read(home()/'34UVSeal/frozen.json')
        assert main['scenes']==aux['scenes']==list(ns)
        for k in stages:
            if k!='34ST':assert locks[k]==main['stages'][k]
    return dict(scenes=list(ns),arms=b,models=locks,views=list(ALL))
def fix(f,x):
    if f.exists():assert io.read(f)==x
    else:atomic_json(f,x)
def asset(d,n,k,v):
    assert n in SPLIT and v in OTHER and k in ['image','mask']
    name=f'{v:06d}.png' if k=='image' else f'{v:03d}.png'
    f=scoped(d/f'scan{n}'/k/name)
    assert d in f.parents
    f.parent.mkdir(parents=True,exist_ok=True)
    m=f.with_suffix('.json');path=f'{REVISION}/scan{n}/{k}/{name}'
    if m.exists():
        doc=io.read(m);assert doc['path']==path and doc['view']==v and doc['scan']==n
        io.verified(f,doc['sha256']);return doc
    host='hf-mirror.com'
    url=f'https://{host}/datasets/turandai/gaussian-surfels-dtu/resolve/{path}'
    cmd=['curl','-q','-fsS','--connect-timeout','10','--max-time','65','--proto','=https','--proto-redir','=https']
    for i in range(3):
        tmp=None
        try:
            head=subprocess.check_output(cmd+['-I',url],text=True,stderr=subprocess.DEVNULL)
            data={key.strip().lower():val.strip().strip('"') for key,val in (r.split(':',1) for r in head.splitlines() if ':' in r)}
            size=int(data['x-linked-size']);h=data['x-linked-etag']
            assert re.fullmatch('[0-9a-f]{64}',h) and data['x-repo-commit']==REVISION and 600<size<16000000
            if not f.exists():
                with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as t:tmp=Path(t.name)
                subprocess.run(cmd+['--max-filesize',str(size),'-L',url,'-o',str(tmp)],check=True,stderr=subprocess.DEVNULL)
                assert tmp.stat().st_size==size
                io.verified(tmp,h);os.replace(tmp,f)
            io.verified(f,h)
            a=cv2.imread(str(f),cv2.IMREAD_UNCHANGED)
            assert a.dtype==np.uint8 and a.shape[:2]==(1200,1600)
            doc=dict(scan=n,view=v,path=path,sha256=h,bytes=size,host=host)
            fix(m,doc);print('IMAGE',n,v,k,i,h[:12],flush=True)
            return doc
        except Exception as e:print('MISS',n,v,k,i,type(e).__name__,getattr(e,'returncode',None),flush=True)
        finally:
            if tmp is not None:tmp.unlink(missing_ok=True)
    return None

class ReadOnce:
    # ZipExtFile.read(-1) pulls the compressed stream of this one member.
    def __init__(self,z):self.z=z
    def open(self,info):
        with self.z.open(info) as f:
            return buffer.BytesIO(f.read())
def depths_ext(d,n):
    ref=io.read(scoped(folder('R2')/'data/frozen-surface-truth/scan24/truth.json'))
    dest=scoped(d/f'scan{n}/depth');dest.mkdir(exist_ok=True,parents=True)
    tag=dest/'index.json'
    if tag.exists():
        doc=io.read(tag);assert doc['scan']==n and doc['signature']==ref['zip_directory_sha256']
        assert set(map(int,doc['members']))==set(OTHER)
        for x in doc['members'].values():io.verified(scoped(dest/x['file']),x['sha256'])
        return doc
    with ExitStack() as stack:
        stream=stack.enter_context(RangeReader(ARCHIVES['depth']))
        z=stack.enter_context(zipfile.ZipFile(stream))
        items=[(i.filename,i.file_size,i.compress_size,i.CRC) for i in z.infolist()]
        sig=hashlib.sha256(json.dumps(items,separators=(',',':')).encode()).hexdigest()
        assert ref['zip_directory_sha256']==sig and ref['archive']==ARCHIVES['depth']
        doc=dict(scan=n,signature=sig,members={})
        for v in OTHER:
            info=selected_info(z,n,v);name=f'depth_map_{v:04d}.pfm'
            assert 0<info.compress_size<=info.file_size+4096
            path=dest/name
            x=acquire(ReadOnce(z),info,path,path)
            r=dict(file=name,**{k:x[k] for k in ['sha256','bytes','crc32','entry']})
            fix(path.with_suffix('.json'),r);doc['members'][str(v)]=r
            print('DEPTH',n,v,r['sha256'][:12],flush=True)
    fix(tag,doc);return doc
def run(ns,kind):
    import fcntl
    d=target(ns);d.mkdir(exist_ok=True,parents=True)
    with (d/'prepare.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        q=ready(ns);fix(d/'eligibility.json',q)
    if kind=='image':
        keys=[(n,k,v) for v in OTHER for n in ns for k in ('image','mask')]
        with ThreadPoolExecutor(max_workers=4) as pool:entries=list(pool.map(lambda t:asset(d,*t),keys))
    elif kind=='depth':
        with ThreadPoolExecutor(max_workers=3) as pool:entries=list(pool.map(lambda n:depths_ext(d,n),ns))
    print('STAGED',kind,sum(v is not None for v in entries),len(entries),flush=True)
    if not all(entries):raise RuntimeError('missing evaluation files')
    f=d/(kind+'.json');fix(f,entries)
    print('LOCKED',kind,io.sha(f),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--transfer',action='store_true')
    p.add_argument('--kind',choices=['image','depth'],required=True)
    a=p.parse_args();run(TRANSFER if a.transfer else DEV,a.kind)