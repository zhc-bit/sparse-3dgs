"""Shared transport for independent R43 groups. No read of targets or other scene IDs."""
from pathlib import Path
import sys,os,hashlib,json,csv,time
from contextlib import contextmanager
from tempfile import NamedTemporaryFile

DEV=(24,37,40,106)
INPUTS=(22,25,28)
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
def base(r=43):
    p=Path(os.environ['W' if r==42 else 'W'+str(r)])
    if p.parent.parent!=ROOT or p.parent.name!=f'sparse-round{r}' or p!=p.resolve(strict=True):
        raise RuntimeError('Unsafe round root')
    return p
def checked(p):
    if ROOT not in p.parents or p.resolve()!=p:raise ValueError(p)
    return p
def sha(p):
    h=hashlib.sha256()
    with checked(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def match(p,h):
    if sha(p)!=h:raise ValueError(f'Wrong checksum: {p}')
    return p
def read(p,h=None):
    if h is not None:match(p,h)
    return json.loads(checked(p).read_bytes())
def metadata(*submodules):
    here=Path(__file__).resolve()
    assert __debug__ and here.parents[2].parent in (base(),base(42))
    return dict(commit=checked(here.parents[1]/'source-commit.txt').read_text().strip(),
        code={Path(p).name:sha(Path(p).resolve()) for p in [__file__,*submodules]})
@contextmanager
def produce(p,mode='wb'):
    # Link and unlink a same-directory temporary only after a successful close.
    # Existing output must already be bitwise identical (resume after interrupted seal).
    checked(p).parent.mkdir(parents=True,exist_ok=True)
    kwargs={} if 'b' in mode else dict(encoding='utf-8',newline='')
    with NamedTemporaryFile(mode=mode,dir=p.parent,prefix='.'+p.name+'-',delete=False,**kwargs) as out:
        tmp=Path(out.name)
        try:
            yield out
            out.flush();os.fsync(out.fileno());out.close()
            if p.exists():match(p,sha(tmp))
            else:os.link(tmp,p)
        finally:
            checked(tmp).unlink(missing_ok=True)
def put(p,q):
    with produce(p,'w') as f:json.dump(q,f,allow_nan=False,sort_keys=True,indent=2)
def table(p,rows):
    assert rows
    with produce(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in rows for k in q)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def seal(d,request,files,**other):
    receipt=dict(request=request,files={str(f.relative_to(d)):sha(f) for f in files},**other)
    put(d/'verified.json',receipt)
    return receipt
def verify(d,request=None):
    v=read(d/'verified.json')
    if request is not None and v['request']!=request:raise ValueError(f'Request changed in {d}')
    for s,h in v['files'].items():
        if '..' in Path(s).parts or Path(s).is_absolute():raise ValueError(s)
        match(d/s,h)
    return v
def path(group,n,key):
    assert n in DEV and key.replace('-','').replace('_','').isalnum() and group.replace('-','').isalnum()
    return checked(base()/'results'/group/f'scan{n}'/key)
def locator(n,a):
    assert n in DEV and a in ('K','Native')
    r=base(42)/'results'
    return r/('42A/independent' if a=='K' else '42B/main/Native')/f'scan{n}/K'
def parent(n,a):
    d=locator(n,a)
    v=read(d/'complete.json')
    assert v['name']==f'scan{n}' and v['mode']=='K' and v['video']==0 and v['field']['count']==1016064
    assert v['field']['sha']==v['files']['field.npz']
    return d,v
def human_time():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')
