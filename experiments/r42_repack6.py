"""Exact storage migration for verified R6 D2S temp visualizations only.
Each proof identifies its single original by path, inode, mtime, content
digest, V1 receipt and V2 decoder. Plan mode is read-only on R6.
"""
from . import r42_lossless as v,r42_cacheproof as c,r42_portable as port
from pathlib import Path
import json,os,sys,subprocess,argparse,tempfile,shutil

def read(p):return json.loads(v.checked(p).read_bytes())
def check(arm,n,allow_archived=False):
    p,z,r,m,b,rec=v.context(arm,n);q=rec['v1']
    assert not p.is_symlink() and not p.exists() and not z.is_symlink()
    verified=read(b/'verified.json');payload=read(b/'payload.json')
    assert q['archive']==verified['archive']==str(z)
    assert verified['full_compare'] is True and payload['inputs']==rec
    assert verified['hashes']==[q['compressed'],q['sha256'],rec['points']]
    assert verified['payload']==payload['digest']==v.sha(v.checked(b/'payload.npz'))
    assert verified['receipt']==v.sha(b/'payload.json')
    assert verified['delta']==q['packed_bytes']-payload['size']>0
    assert payload['decoder']==v.sha(Path(v.__file__)) and payload['tool']==v.sha(Path(c.__file__))
    assert payload['decoder']=='115ffc9a01ed4c35b42d1917e543318c5cb75ea7516d13e6c8afa2630590673a'
    if z.exists():
        assert v.sig(z)==verified['stamp'] and verified['stamp'][0]==q['packed_bytes']
    else:assert allow_archived
    dest=p.with_suffix('.ply.packed-v2');assert dest.resolve()==dest
    plan=dict(arm=arm,scan=n,proof=v.sha(b/'verified.json'),receipt=rec['receipt'],source=str(z),
        dest=str(dest),size=q['packed_bytes'],payload_bytes=payload['size'],net=verified['delta'],hashes=verified['hashes'])
    return plan,(p,z,r,m,b,rec,dest)

def entries(label):
    if label=='pilot':return [('strong-local32',24)]
    # A preselected fixed tranche, independent of evaluation metrics and of validation speed.
    assert label=='large'
    files=[]
    for slot in range(3):
        path=v.W/'reports'/f'42R-Proof6set{slot}.lst'
        lines=v.checked(path).read_text().splitlines();assert len(lines)==19
        for x in lines:
            size,arm,scan=x.split();files.append((int(size),arm,int(scan)))
    assert len(files)==57 and sum(x[0] for x in files)==40893632864
    assert len(set((a,n) for _,a,n in files))==57
    rows=[(arm,n) for size,arm,n in sorted(files,reverse=True)[:24]]
    assert all(n in (40,106) for _,n in rows)
    return rows
def manifest(label):
    return v.BACKUP/('plan-'+label+'.json')
def program():
    return {p.name:v.sha(v.checked(p)) for p in map(Path,[__file__,v.__file__,c.__file__,port.__file__])}
def plan(label):
    jobs=[check(a,n)[0] for a,n in entries(label)]
    total=sum(q['size'] for q in jobs)
    savings=sum(q['net'] for q in jobs)
    assert savings>total*.90
    obj=dict(members=jobs,label=label,code=program(),compressed=total,saving=savings)
    name=manifest(label);c.store(name,obj)
    print('PLAN6',label,len(jobs),total,savings,v.sha(name),flush=True)
    for item in jobs:print('ITEM6',item['arm'],item['scan'],item['size'],item['payload_bytes'],item['proof'][:12])
def writeonce(dst,src):
    assert dst.parent.resolve(strict=True)==dst.parent and v.R6 in dst.parents
    if not dst.exists():
        assert not dst.is_symlink()
        with v.temp(dst) as h:
            tmp=Path(h.name)
            if isinstance(src,bytes):h.write(src)
            else:
                with v.checked(src).open('rb') as f:shutil.copyfileobj(f,h)
            h.flush();os.fsync(h.fileno())
        v.safeinstall(tmp,dst)
    v.sig(dst)
    if isinstance(src,bytes):assert dst.read_bytes()==src
    else:assert v.sha(dst)==v.sha(src)
def publish(b,dest):
    assert dest==dest.resolve() and v.R6 in dest.parents and dest.name.endswith('_d2s.ply.packed-v2')
    dest.mkdir(exist_ok=True);items={}
    for src,name in [(b/'payload.npz','payload.npz'),(b/'payload.json','payload.json'),(b/'verified.json','verified.json'),
              (Path(v.__file__),'r42_lossless.py'),(Path(port.__file__),'recover.py')]:
        writeonce(dest/name,src);items[name]=v.sha(dest/name)
    data=dict(files=items,command=['python','-B',str(dest/'recover.py'),'--restore'],
          optional_ply='add --ply to restore the uncompressed PLY too',
          dependencies='Keep the original mesh-in-dtu-mm.ply, metrics, trace and v1 receipt. This folder is the primary cache.')
    writeonce(dest/'archive.json',(json.dumps(data,sort_keys=True,indent=2)+'\n').encode())
    return v.sha(dest/'archive.json')
def demo(z,m,dest,rec):
    q=rec['v1']
    with tempfile.TemporaryDirectory(dir=v.BACKUP) as td:
        u=Path(td)/'round_trip.packed-v1'
        with u.open('xb') as out,z.open('rb') as orig:
            v.extract(dest,m,rec,out,orig);out.flush();os.fsync(out.fileno())
        assert v.sha(u)==q['compressed'] and v.verify(u)==(q['sha256'],q['bytes'])
        with z.open('rb') as orig,u.open('rb') as copy:
            while True:
                first=orig.read(1<<20)
                assert first==copy.read(1<<20)
                if not first:break
        print('DEMO6',q['packed_bytes'],q['bytes'],q['compressed'],q['sha256'],flush=True)
def execute(label,digest,action,slot,slots):
    path=manifest(label);obj=read(path)
    assert len(digest)==64 and digest==v.sha(path) and obj['code']==program()
    assert obj['label']==label and entries(label)==[(q['arm'],q['scan']) for q in obj['members']]
    assert 0<=slot<slots<=3 and (action=='stage' or action=='exchange' and label=='large')
    if action=='exchange':
        trial=read(v.BACKUP/'strong-local32/scan24/prepared.json')
        assert trial['demo'] and trial['code']==program() and trial['plan']==v.sha(manifest('pilot'))
    count=0;total=0
    for entry in obj['members'][slot::slots]:
        arm,n=entry['arm'],entry['scan']
        same,(p,z,r,m,b,rec,dest)=check(arm,n,True)
        assert entry==same
        prepared=b/'prepared.json';finished=b/'exchanged.json'
        if finished.exists():
            assert not z.exists() and read(finished)['entry']==entry and read(finished)['plan']==digest
            port.inspect(dest);continue
        archive=publish(b,dest)
        expected=dict(entry=entry,plan=digest,archive=archive,code=program(),demo=(label=='pilot'))
        if action=='stage':
            assert z.is_file() and v.sha(z)==entry['hashes'][0]
            assert port.inspect(dest)==(p,z,m,rec)
            if label=='pilot':
                subprocess.run([sys.executable,'-B',str(dest/'recover.py')],check=True)
                demo(z,m,dest,rec)
            c.store(prepared,expected)
            print('STAGE6',arm,n,archive,flush=True)
        else:
            assert read(prepared)==expected and port.inspect(dest)==(p,z,m,rec)
            if z.exists():
                # Independent process at the final location proves full streaming equality with z in place.
                subprocess.run([sys.executable,'-B',str(dest/'recover.py')],check=True)
                assert v.sha(z)==entry['hashes'][0] and v.sha(path)==digest
                assert port.inspect(dest)==(p,z,m,rec) and v.sha(dest/'archive.json')==archive
                assert check(arm,n)[0]==entry and read(prepared)==expected
                assert z==v.R6/arm/f'scan{n}/output/vis_{n:03d}_d2s.ply.packed-v1'
                assert v.sig(z)==read(b/'verified.json')['stamp'] and not p.exists()
                z.unlink()
                fd=os.open(str(z.parent),os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
            assert not z.exists() and port.inspect(dest)==(p,z,m,rec)
            c.store(finished,expected)
            print('EXCHANGED6',arm,n,entry['size'],entry['payload_bytes'],archive,flush=True)
        count+=1;total+=entry['net']
    print('SUMMARY6',label,action,slot,count,total,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['plan','stage','exchange'])
    ap.add_argument('--label',required=True,choices=['pilot','large']);ap.add_argument('--digest')
    ap.add_argument('--slots',type=int,default=1);ap.add_argument('--slot',type=int,default=0)
    a=ap.parse_args();assert __debug__ and Path(os.environ['W']).resolve(strict=True)==v.W
    if a.action=='plan':plan(a.label)
    else:execute(a.label,a.digest,a.action,a.slot,a.slots)
