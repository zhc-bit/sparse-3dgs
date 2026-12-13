"""Offline staging of locked evaluation-only members. Do not import from reconstruction.
Replay upstream SHA256 for RGB and the pinned ZIP central directory for metric depth.
"""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import zipfile,re,json,tempfile,urllib.request,shutil
from .r32_sources import *
from .heldout_surface_truth import selected_info,acquire,RangeReader,ARCHIVES,atomic_json
from .dtu import REVISION,DEPTH_CRC
SIDES=(23,24,26,27)
HOSTS=('hf-mirror.com','huggingface.co')
def folder32(n):
    assert n in TRANSFER
    p=home()/f'audit/scan{n}';p.mkdir(exist_ok=True,parents=True);return p
def depth():
    ref=io.read(folder('R2')/'data/frozen-surface-truth/scan24/truth.json')
    with ExitStack() as stack:
        stream=stack.enter_context(RangeReader(ARCHIVES['depth']))
        a=stack.enter_context(zipfile.ZipFile(stream))
        items=[(i.filename,i.file_size,i.compress_size,i.CRC) for i in a.infolist()]
        sig=hashlib.sha256(json.dumps(items,separators=(',',':')).encode()).hexdigest()
        assert ref['zip_directory_sha256']==sig and ref['archive']==ARCHIVES['depth']
        print('ZIP',len(items),sig,flush=True)
        for n in TRANSFER:
            d=folder32(n);file=d/'depth.json';seen=io.read(file) if file.exists() else {}
            assert not seen or (seen['scan']==n and seen['signature']==sig)
            known=seen.get('members',{})
            for v in range(22,29):
                item=selected_info(a,n,v);key=str(v);name=f'depth_map_{v:04d}.pfm'
                if v==25:assert item.CRC==DEPTH_CRC[n]
                if key in known:io.verified(d/name,known[key]['sha256'])
                else:
                    src=folder('R2')/f'e2/data/audit/scan{n}_{v}.pfm'
                    m=acquire(a,item,d/name,src);known[key]=dict(file=name,**m)
                    atomic_json(file,dict(scan=n,signature=sig,members=known))
                print('DEPTH',n,v,known[key]['source'],known[key]['sha256'][:12],flush=True)
        assert all(len(io.read(folder32(n)/'depth.json')['members'])==7 for n in TRANSFER)
def fetch(key):
    n,v=key;d=folder32(n);file=d/f'{v:06d}.png';meta=d/f'{v:06d}.json'
    path=f'{REVISION}/scan{n}/image/{file.name}'
    if meta.exists():
        h=io.read(meta);assert h['path']==path;io.verified(file,h['sha256'])
        return h
    def address(host,mode):return f'https://{host}/datasets/turandai/gaussian-surfels-dtu/{mode}/{path}'
    def request(host,mode,limit):
        with urllib.request.urlopen(address(host,mode),timeout=38) as r:
            if r.status!=200:raise OSError(str(r.status))
            block=r.read(limit+1);assert len(block)<=limit
            return block
    for host in HOSTS:
        try:
            pointer=request(host,'raw',4096).decode('ascii')
            digest=re.search(r'oid sha256:([a-f0-9]{64})',pointer).group(1)
            count=int(re.search(r'size ([0-9]+)',pointer).group(1))
            assert 100000<count<16000000
            break
        except Exception as e:print('POINTER',host,n,v,type(e).__name__,flush=True)
    else:return None
    for cdn in HOSTS:
        try:
            if not file.exists():
                block=request(cdn,'resolve',count)
                assert len(block)==count and hashlib.sha256(block).hexdigest()==digest
                with tempfile.NamedTemporaryFile(dir=d,delete=False) as f:
                    f.write(block);tmp=Path(f.name)
                os.replace(tmp,file)
            io.verified(file,digest)
            h=dict(scan=n,view=v,path=path,sha256=digest,bytes=count,pointer_host=host,host=cdn)
            atomic_json(meta,h);print('RGB',n,v,host,cdn,digest[:12],flush=True)
            return h
        except Exception as e:print('RGBRETRY',cdn,n,v,type(e).__name__,flush=True)
    return None
def photos():
    tasks=[(n,v) for n in TRANSFER for v in SIDES]
    with ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(fetch,tasks))
    print('STAGED',sum(x is not None for x in out),len(tasks),flush=True)
    if not all(out):raise RuntimeError('missing selected RGB files')
    atomic_json(home()/'audit'/'side.json',out)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['rgb','z'],required=True)
    p=a.parse_args();(photos if p.stage=='rgb' else depth)()
