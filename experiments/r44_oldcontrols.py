"""Lossless cold storage for a fixed set of 192 nonfinal development ablation meshes.
Keep all input/final meshes, arrays, measurements, manifests and every untouched scene in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN={"29B1Mesh":["flip0","flip1","flip2","flip3","flip4","perm0","perm1","perm2","perm3","perm4","random0","random1","random2","random3","random4","zero0","zero1","zero2","zero3","zero4"],"29B2Mesh":["bias0","bias1","fineflip0","fineflip1","fineperm0","fineperm1","minus0","minus1","photoflip0","photoflip1","plus0","plus1","signlow0","signlow1","zero0","zero1"],"28C7Mesh":["adapterflip","adaptershuffle","anti","half","halfabsolute","inverseabs","moved","nativeflip","nativeshuffle","randomarea","repeat","shuffleabs"]}
KEEP={"29B1Mesh":["init","raw0","raw1","raw2","raw3","raw4","std"],"29B2Mesh":["fine0","fine1","init","low0","low1","photo0","photo1","raw0","raw1","std"],"28C7Mesh":["absolute","adapter","adaptjoint","alloverlap","alltimes","baseline","cover","increments","init","initabsolute","movedguard","native","nativeraw","offsetpair","prioronly","quiet","rawpair","simple","std"]}
SLOTS=tuple((k,n) for k in PLAN for n in (24,37,40,106))
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold28-29-controls"
def src(t):
    assert t in PLAN
    return ROOT/("sparse-round"+t[:2])/"job-13132146"
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    assert q["stage"]==t[:-4] and q["scan"]==n and q["source"] and q["code"]
    bank=q["bank"];keys=PLAN[t]
    assert set(bank)==set(keys)|set(KEEP[t]) and not set(keys)&set(KEEP[t])
    files={}
    for k,v in bank.items():
        p=C.safe(d/(k+".ply"))
        assert v["path"]==str(p) and v["faces"]>0 and v["vertices"]>0 and re.fullmatch("[0-9a-f]{64}",v["sha"])
        if k in keys:files[k+".ply"]=v["sha"]
        else:assert p.is_file()
    assert set(files)=={k+".ply" for k in keys}
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="799234c87fcc84d213ed17299b8ebbfa3ba1d68d9f882f0bb9b013aaf5f09476"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==192 and sum(x['bytes'] for x in r)==9621799948
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==192
        for i in slots:
            assert r[i]==verify(i)
            if q.action=='release':
                assert sha(p)==q.seal and r[i]==verify(i,release=True)
                assert r[i]==verify(i,False)
        print('ARCHIVE_PASS',q.action,sha(p),sum(r[i]['recovered'] for i in slots),flush=True)
    if q.action=='restore':
        assert q.slots and len(slots)==1 and q.one and sha(p)==q.seal
        i=slots[0];r=json.loads(p.read_bytes());assert r[i]==verify(i)
        verify(i,restore=q.one)
if __name__=='__main__':
    with patch.object(G,"scope",scope):main()
