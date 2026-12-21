"""Lossless cold storage for a fixed set of 64 auxiliary R27 ablation meshes.
Keep all input/final meshes, arrays, measurements, manifests and every untouched scene in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN={"27B0Mesh":["atother","atrisk","fixedalltwo","fixedcenter","fixedwarpsoft","lowalltwo","lowcenter","lowdirect","lowwarpsoft","onlyjoint","permute","softdirect","unstable","warpone","warptwo","wider"]}
SLOTS=tuple([(t,n) for t in PLAN for n in (24,37,40,106)])
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold-27-aux-1"
def src(t):
    assert t in PLAN
    return ROOT/("sparse-round"+t[:2])/"job-13132146"
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    keys=PLAN[t]
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    assert q["scan"]==n and q["stage"]=="27B0" and len(set(keys))==len(keys)==16
    bank=q["bank"];assert set(keys)<set(bank) and len(bank)==36
    files={k+".ply":bank[k]["sha"] for k in keys}
    for k in keys:
        assert bank[k]["path"]==str(d/(k+".ply")) and re.fullmatch(r"[a-f0-9]{64}",bank[k]["sha"])
        assert not (d.parent/"dtu"/k).exists()
    for k in ("raw","plain","prior","direct"):
        path=C.safe(d/(k+".ply"));assert path.name not in files and str(path)==bank[k]["path"] and path.is_file()
        assert sha(path)==bank[k]["sha"]
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="603f50077f6586417510b1cb600581a19664f8e359686970c6c547b7bfd54411"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==64 and sum(x['bytes'] for x in r)==3206150940
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==64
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
