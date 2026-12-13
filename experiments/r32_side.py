"""Secondary transport. Check the LFS pointer and revision before following the download."""
from .r32_acquire import *
import subprocess
def fetch2(key):
    n,v=key;d=folder32(n);f=d/f'{v:06d}.png';m=d/f'{v:06d}.json'
    path=f'{REVISION}/scan{n}/image/{f.name}'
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
            assert headers['x-repo-commit']==REVISION and re.fullmatch('[0-9a-f]{64}',digest) and 100000<size<16000000
            if not f.exists():
                with tempfile.NamedTemporaryFile(dir=d,delete=False) as f0:tmp=Path(f0.name)
                subprocess.run(cmd+['--max-filesize',str(size),'-L',url,'-o',str(tmp)],check=True,stderr=subprocess.DEVNULL)
                assert tmp.stat().st_size==size
                io.verified(tmp,digest);os.replace(tmp,f)
            io.verified(f,digest)
            h=dict(scan=n,view=v,path=path,sha256=digest,bytes=size,pointer_host=host,host=host,transport='pinned-linked')
            atomic_json(m,h);print('RGB',n,v,trial,digest[:12],flush=True)
            return h
        except Exception as e:print('MISS',n,v,trial,type(e).__name__,getattr(e,'returncode',None),flush=True)
        finally:
            if tmp:tmp.unlink(missing_ok=True)
    return None
if __name__=='__main__':
    tasks=[(n,v) for n in TRANSFER for v in SIDES]
    with ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(fetch2,tasks))
    print('STAGED',sum(x is not None for x in out),len(tasks),flush=True)
    if not all(out):raise RuntimeError('incomplete')
    atomic_json(home()/'audit'/'side.json',out)
