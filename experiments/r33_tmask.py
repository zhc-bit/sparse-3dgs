"""33T. Supplemental silhouette audit ONLY after all tested reconstructions are frozen. Check the LFS pointer and revision before following the download."""
from .r32_acquire import *
from .r33_optical import home,freeze
import subprocess
HOLD=(23,24,26,27)
assert not set(HOLD).intersection(SOURCES)
def fetch2(key):
    n,v=key;assert n in SPLIT and v in HOLD;d=scoped(home()/f"audit/transfermasks/scan{n}");d.mkdir(exist_ok=True,parents=True);f=d/f'{v:03d}.png';m=d/f'{v:03d}.json'
    path=f'{REVISION}/scan{n}/mask/{f.name}'
    if m.exists():
        h=io.read(m);assert h['path']==path;io.verified(f,h['sha256'])
        return h
    host='hf-mirror.com';url=f'https://{host}/datasets/turandai/gaussian-surfels-dtu/resolve/{path}'
    cmd=['curl','-q','-fsS','--connect-timeout','10','--max-time','75','--proto','=https','--proto-redir','=https']
    for trial in range(3):
        tmp=None
        try:
            x=subprocess.check_output(cmd+['-I',url],text=True,stderr=subprocess.DEVNULL)
            headers={k.strip().lower():value.strip().strip('"') for k,value in (r.split(':',1) for r in x.splitlines() if ':' in r)}
            size=int(headers['x-linked-size']);digest=headers['x-linked-etag']
            assert headers['x-repo-commit']==REVISION and re.fullmatch('[0-9a-f]{64}',digest) and 600<size<6000000
            if not f.exists():
                with tempfile.NamedTemporaryFile(dir=d,delete=False) as f0:tmp=Path(f0.name)
                subprocess.run(cmd+['--max-filesize',str(size),'-L',url,'-o',str(tmp)],check=True,stderr=subprocess.DEVNULL)
                assert tmp.stat().st_size==size
                io.verified(tmp,digest);os.replace(tmp,f)
            io.verified(f,digest)
            h=dict(scan=n,view=v,path=path,sha256=digest,bytes=size,pointer_host=host,host=host,transport='pinned-linked')
            atomic_json(m,h);print('MASK',n,v,trial,digest[:12],flush=True)
            return h
        except Exception as e:print('MISS',n,v,trial,type(e).__name__,getattr(e,'returncode',None),flush=True)
        finally:
            if tmp:tmp.unlink(missing_ok=True)
    return None
if __name__=='__main__':
    assert (home()/'33TSeal/frozen.json').is_file()
    for s in ['33TJoint','33TLight','33TAdd']:freeze(s,TRANSFER)
    tasks=[(n,v) for n in TRANSFER for v in HOLD]
    with ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(fetch2,tasks))
    print('STAGED',sum(x is not None for x in out),len(tasks),flush=True)
    if not all(out):raise RuntimeError('incomplete')
    for rec in out:
        n,v=rec['scan'],rec['view']
        im=cv2.imread(str(home()/f'audit/transfermasks/scan{n}/{v:03d}.png'),cv2.IMREAD_UNCHANGED)
        print('IMAGE',n,v,im.shape,im.dtype,int(im.min()),int(im.max()),round(float((im>127).mean()),4),flush=True)
    atomic_json(home()/'audit'/'transfermasks'/'source.json',out)
