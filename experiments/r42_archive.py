"""Seal reviewable material after re-reading fixed R42 receipts. CPU only.

Large original binaries remain in place. The SHA list in the bundle links them
to the archived small files. No mount traversal, user home, caches or symlinks.
The timing audit accepts completed per-arm blocks, never partial estimates.
"""
from pathlib import Path
import argparse,csv,hashlib,io,json,os,re,tarfile,time,math
from collections import Counter

BASE=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
W=Path(os.environ['W'])
assert __debug__ and W.resolve(strict=True)==W and W.parent.parent==BASE and W.parent.name=='sparse-round42'
R=W/'results'
scans=(24,37,40,106)
kinds=('K','Native','Corrected','Masked','Fit696','Both696','HighNone','HighMirror')
methods=('M0','M1')
allarms=kinds+methods
geoarms=kinds+tuple(m+'-'+x for m in methods for x in ('prior','chart','grid','official'))
cache={}
def safe(p):
    assert W in p.parents and p==p.resolve(strict=True) and p.is_file(),p
    return p
def hexd(p):
    safe(p)
    h=hashlib.sha256()
    with p.open('rb') as f:
        while True:
            a=f.read(1<<20)
            if not a:break
            h.update(a)
    return h.hexdigest()
def read(p):
    return json.loads(safe(p).read_bytes())
def verify(p,h):
    assert re.fullmatch('[0-9a-f]{64}',h),(p,h)
    if p not in cache:
        size=safe(p).stat().st_size
        cache[p]=[hexd(p),size]
        if size>1000000:time.sleep(min(size/100000000,.45))
    assert cache[p][0]==h,(p,h,cache[p])
    return p
def chain(p,field='files'):
    x=read(p)
    for s,h in x[field].items():
        assert not Path(s).is_absolute() and '..' not in Path(s).parts,s
        verify(p.parent/s,h)
    return x
def table(rows):
    w=io.StringIO(newline='')
    t=csv.DictWriter(w,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
    t.writeheader();t.writerows(rows)
    return w.getvalue().encode()
def kdir(f,key):
    if key=='K':return R/'42A/independent'/f/'K'
    kind='mask2' if key=='Masked' else 'main' if key in ('Native','Corrected') else 'density'
    return R/'42B'/kind/key/f/'K'
def materials(f,key):
    c=R/'42C'/f
    if key in kinds:
        d=kdir(f,key);r=chain(d/'complete.json')
        assert r['name']==f and r['video']==0
        assert r['mesh']['sha']==r['files']['surface.ply'] and r['field']['sha']==r['files']['field.npz']
        return r['field']['sha'],{key:r['mesh']['sha']}
    d=c/'models'/key;model,=chain(d/'r42-done.json','artifacts')['artifacts'].values()
    d=c/'final_meshes'/key;official,=chain(d/'r42-done.json','artifacts')['artifacts'].values()
    d=c/'common_grid'/key;grid=read(d/'mesh.json')['sha'];verify(d/'surface.ply',grid)
    shapes={key+'-grid':grid,key+'-official':official}
    for stage in ('prior','chart'):
        label=key+'-'+stage;d=c/'audit';shapes[label]=read(d/'source-mesh.json')['meshes'][label]['sha']
        verify(d/(label+'.ply'),shapes[label])
    return model,shapes
def quality():
    pictures=[];surfaces=[];tot=0
    for n in scans:
        f=f'scan{n}';meshes={};models={};cameras=None
        for a in allarms:
            models[a],shapes=materials(f,a);meshes.update(shapes)
            d=R/'views42'/f/a
            v=chain(d/'verified.json')
            assert v['views']==25 and v['request']['scan']==n and v['request']['arm']==a
            assert v['request']['model']==models[a] and v['request']['K']==models['K']
            used=set()
            for b,h in v['files'].items():
                if not b.endswith('/verified.json'):continue
                p=d/b;x=chain(p);j=x['view']
                assert b==f'v{j:02d}/verified.json' and j not in used and x['request']==v['request']
                assert set(x['files'])=={'rgb.png','error.png','id.png'} and set(x['sha'])=={'rgb','id','z','alpha'}
                used.add(j)
                pictures.append(dict(scan=n,arm=a,view=j,model=models[a],receipt=h,**x['sha']))
            assert len(used)==25 and not (used&{22,25,28})
            if cameras is None:cameras=used
            assert used==cameras
        assert set(meshes)==set(geoarms)
        print('IMAGES_VERIFIED',n,len(pictures),len(cache),flush=True)
        for a,h in meshes.items():
            d=R/'score42'/f/a;rec=d/'region.json';pack=d/'scratch-pack.json'
            info=chain(rec);q=info['request'];assert q['seed']==23 and q['scan']==n and q['arm']==a and q['mesh']==h
            assert len(info['rows'])==9
            s=read(pack);verify(rec,s['region']);verify(d/'scratch-pack.npz',s['payload'])
            assert h==s['input'] and s['bytes']>s['compressed'] and len(s['sha'])==3
            assert s['compressed']==(d/'scratch-pack.npz').stat().st_size
            base=(R/('42A' if a=='K' else '42B')/'dtu'/f/a if a in kinds[:4] else d)
            verify(base/'output/dtueval-trace.json',info['trace'])
            tot+=s['bytes']-s['compressed']
            surfaces.append(dict(scan=n,arm=a,mesh=h,region=s['region'],trace=info['trace'],pack=hexd(pack),payload=s['payload']))
        print('MESHES_VERIFIED',n,len(surfaces),tot,flush=True)
    assert len(pictures)==1000 and len(surfaces)==64
    return {'audit/images.csv':table(pictures),'audit/surfaces.csv':table(surfaces)}
def timing(groups):
    clocks=[];seen={};hosts={};sigs={}
    for n,a,tag in groups:
        assert n in scans and a in ('K','Native','M0','M1') and tag.isalnum()
        for c in (1,2,3):
            j=f'{tag}-{n}-{a}-c{c}';d=R/'42D/paired'/j
            f=d/'monitor.json';v=chain(f,'receipts');req=v['request']
            assert req==read(d/'launch.json') and v['exclusive'] and v['errors']==0
            assert (req['tag'],req['scan'],req['arm'],req['cold'])==(j,n,a,c)
            g='0' if n in (24,40) else '1'
            assert req['gpu']==g and hosts.setdefault(g,req['hardware'])==req['hardware']
            assert sigs.setdefault(a,(req['commit'],req['worker'],req['monitor']))==(req['commit'],req['worker'],req['monitor'])
            assert len(v['records'])==(4 if c==3 else 1)
            for k,row in enumerate(v['records']):
                sub=row['part'];assert sub==('cold' if not k else 'warm'+str(k))
                r=read(d/sub/'verified.json');e=r['events'];o=r['result'];u=r['request']
                assert r['request']==read(d/sub/'request.json') and e==read(d/sub/'events.json')
                assert not u['front'] and u['scan']==n and u['arm']==a and u['repeat']==k
                assert u['input']==seen.setdefault(n,u['input']) and u['seed']==601 and u['module']==req['worker']
                assert u['device']==g and u['source']==req['commit']
                assert o['points']==row['points']>0 and o['vertices']==row['vertices']>0
                assert row['exclusive'] and row['samples']>=2 and row['device_MiB']>0
                assert row['field']==e['field']['elapsed']<row['common']==e['common']['elapsed']<r['elapsed']
                last=0;stages={}
                for name,x in sorted(e.items(),key=lambda item:item[1]['elapsed']):
                    assert name==x['stage'] and last<=x['elapsed']
                    stages['sec_'+name]=x['elapsed']-last;last=x['elapsed']
                if a in methods:
                    assert o['native_vertices']>0 and row['official']>row['field']
                    assert math.isclose(row['official'],row['field']+stages['sec_official'],abs_tol=1e-7)
                else:assert o['points']==1016064 and row['official'] is None
                clocks.append(dict(scan=n,arm=a,batch=j,sample='w'+str(k) if k else 'c'+str(c),
                    gpu=g,source=req['commit'],monitor=hexd(f),model=o['model'],mesh=o['mesh'],
                    native_vertices=o.get('native_vertices'),**row,**stages))
        print('TIMING_VERIFIED',n,a,len(clocks),flush=True)
    return {'audit/clock.csv':table(clocks)}

def meta(scope):
    which=scope=='timing'
    for parent in [W/'logs',W/'reports',R]:
        for path,dirs,files in os.walk(parent,followlinks=False):
            folder=Path(path)
            dirs[:]=[d for d in dirs if d not in ('ptx','native','__pycache__','.git') and not (folder/d).is_symlink()]
            if parent==R:
                if folder==R:
                    if which:dirs[:]=['42D']
                if folder==R/'42D':
                    dirs[:]=['paired'] if which else [d for d in dirs if d!='paired']
            for name in files:
                p=folder/name
                if p.is_symlink() or name in ('operations.log',):continue
                if parent==W/'logs':
                    q=p.with_suffix('.rc')
                    if not q.is_file():continue
                    timing_log=name.startswith(('42D-Full','42D-Pair','42D-check','42D-pilot'))
                    if which!=timing_log:continue
                if parent==W/'reports' and which!=('realA-' in name or 'realM-' in name):continue
                if p.suffix in ('.json','.csv','.txt','.log','.rc','.sh','.yml','.yaml') or name=='cfg_args':
                    if p.stat().st_size<12*1024**2:yield safe(p)
    for p in sorted(W.glob('*.manifest')):yield safe(p)
    for d in sorted((W/'src').iterdir()):
        if not re.fullmatch(r'[0-9a-f]{9}',d.name) or not d.is_dir() or d.is_symlink():continue
        if (d/'source-commit.txt').is_file():yield safe(d/'source-commit.txt')
        for p in sorted((d/'experiments').glob('r42*.py')):
            if not p.is_symlink():yield safe(p)

def snapshot(scope,label,extras):
    dest=W/'milestones'
    assert re.fullmatch('[0-9a-zA-Z-]+',label) and dest==dest.resolve()
    dest.mkdir(exist_ok=True)
    name=f'round42-{scope}-{label}'
    out=dest/(name+'.tar.gz');tmp=out.with_suffix('.part');lst=dest/(name+'.sha256')
    assert not out.exists() and not lst.exists() and not tmp.exists()
    manifest={};codes={}
    def pack(z,k,b):
        assert k not in manifest and not k.startswith('/') and '..' not in Path(k).parts
        f=tarfile.TarInfo(k);f.size=len(b);f.mode=0o440
        z.addfile(f,io.BytesIO(b));manifest[k]=[hashlib.sha256(b).hexdigest(),len(b)]
    with tarfile.open(tmp,'x:gz',compresslevel=4) as z:
        for p in sorted(set(meta(scope))):
            name=p.relative_to(W).as_posix();b=p.read_bytes()
            if p in cache:assert cache[p]==[hashlib.sha256(b).hexdigest(),len(b)]
            if name.endswith('.py'):
                h=hashlib.sha256(b).hexdigest();codes[name]=h;name='programs/'+h+'.py'
                if name in manifest:continue
            pack(z,name,b)
        for k,b in extras.items():pack(z,k,b)
        pack(z,'audit/code-map.json',json.dumps(codes,sort_keys=True).encode())
        refs={p.relative_to(W).as_posix():v for p,v in cache.items()}
        pack(z,'audit/verified-inputs.json',json.dumps(refs,sort_keys=True).encode())
        pack(z,'audit/contents.json',json.dumps(manifest,sort_keys=True).encode())
    with tarfile.open(tmp,'r:gz') as z:
        readback={}
        for u in z:
            assert u.isfile() and u.name not in readback
            b=z.extractfile(u).read()
            readback[u.name]=[hashlib.sha256(b).hexdigest(),len(b)]
        assert readback==manifest
    os.link(tmp,out);tmp.unlink()
    with lst.open('x') as g:g.write(hexd(out)+'  '+out.name+'\n')
    print('SEALED42',out,len(manifest),len(cache),sum(x[1] for x in cache.values()),out.stat().st_size,hexd(out))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('scope',choices=['quality','timing']);a.add_argument('label')
    a.add_argument('--m-tag',default='realM')
    opt=a.parse_args()
    if opt.scope=='quality':result=quality()
    else:
        result=timing([(n,m,'realA' if m in kinds else opt.m_tag) for n in scans for m in ('K','Native','M0','M1')])
    snapshot(opt.scope,opt.label,result)
