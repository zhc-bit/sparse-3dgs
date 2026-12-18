"""Second R6 tranche, 29 verified visualization caches, no evaluation data changes."""
from . import r42_repack6 as old
from .r42_repack6 import v,c,port,check,publish,read,manifest
from pathlib import Path
import os,sys,subprocess,argparse

def entries(label):
    assert label=='remaining'
    prior=manifest('large')
    assert v.sha(prior)=='2d5c79569f8cf6b0974991cedd13c32f4d5df8f3cac643f6ca02cb3ca41a7836'
    initial=read(prior)
    assert initial['code']==old.program() and len(initial['members'])==24
    excluded={('A0',37),('A0',24),('I3',24),('strong-local32',24)}
    for q in initial['members']:
        a,n=q['arm'],q['scan']
        assert read(v.BACKUP/a/f'scan{n}/exchanged.json')['entry']==q
        assert (a,n) not in excluded
        excluded.add((a,n))
    assert len(excluded)==28
    files=[]
    for slot in range(3):
        path=v.W/'reports'/f'42R-Proof6set{slot}.lst'
        lines=v.checked(path).read_text().splitlines();assert len(lines)==19
        for x in lines:
            size,arm,scan=x.split();files.append((int(size),arm,int(scan)))
    assert len(files)==57 and sum(x[0] for x in files)==40893632864
    rows=[(arm,n) for size,arm,n in sorted(files,reverse=True) if (arm,n) not in excluded]
    assert len(set(rows))==len(rows)==29
    return rows
def program():
    return dict(old.program(),**{Path(__file__).name:v.sha(v.checked(Path(__file__)))})
def plan(label):
    jobs=[check(a,n)[0] for a,n in entries(label)]
    total=sum(q['size'] for q in jobs)
    savings=sum(q['net'] for q in jobs)
    assert total==39854912973-25410578296-224337934 and savings>total*.90
    assert total-savings==753425531-391485385-8647732
    obj=dict(members=jobs,label=label,code=program(),compressed=total,saving=savings)
    name=manifest(label);c.store(name,obj)
    print('PLAN6',label,len(jobs),total,savings,v.sha(name),flush=True)
    for item in jobs:print('ITEM6',item['arm'],item['scan'],item['size'],item['payload_bytes'],item['proof'][:12])
def execute(label,digest,action,slot,slots):
    path=manifest(label);obj=read(path)
    assert len(digest)==64 and digest==v.sha(path) and obj['code']==program()
    assert obj['label']==label and entries(label)==[(q['arm'],q['scan']) for q in obj['members']]
    assert 0<=slot<slots<=2 and action in ('stage','exchange') and label=='remaining'
    if action=='exchange':
        trial=read(v.BACKUP/'strong-local32/scan24/prepared.json')
        assert trial['demo'] and trial['code']==old.program() and trial['plan']==v.sha(manifest('pilot'))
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
        expected=dict(entry=entry,plan=digest,archive=archive,code=program(),demo=False)
        if action=='stage':
            assert z.is_file() and v.sha(z)==entry['hashes'][0]
            assert port.inspect(dest)==(p,z,m,rec)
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
    ap.add_argument('--label',required=True,choices=['remaining']);ap.add_argument('--digest')
    ap.add_argument('--slots',type=int,default=1);ap.add_argument('--slot',type=int,default=0)
    a=ap.parse_args();assert __debug__ and Path(os.environ['W']).resolve(strict=True)==v.W
    if a.action=='plan':plan(a.label)
    else:execute(a.label,a.digest,a.action,a.slot,a.slots)
