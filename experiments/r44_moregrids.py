"""Lossless cold storage for a fixed set of 136 nonfinal development ablation meshes.
Keep all input/final meshes, arrays, measurements, manifests and every untouched scene in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN={"34BWideGrid":["equal","owner","pivot"],"34D25Grid":["exchange","mass","opacity","random"],"34D75Grid":["exchange","mass","opacity","random"],"34GrGrid":["Band","Chart","Mass","Only","Shift","Unit"],"34KGrid":["Nrandom","Srandom"],"34L25Grid":["cover","localmass","ordered"],"34L75Grid":["cover","localmass","ordered"],"34PBGrid":["LocalFix","LocalFit","Reflect","Single","SmallFit","WideFit"],"34QBGrid":["DAMean","DAReflect","Early"]}
SLOTS=tuple((k,n) for k in PLAN for n in (24,37,40,106))
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold34-more-grid"
def src(t):
    assert t in PLAN
    return ROOT/("sparse-round"+t[:2])/"job-1494311"
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    keys=PLAN[t]
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    arms=q["arms"]
    assert all(isinstance(z,str) for z in arms) and len(set(arms))==len(arms)
    assert q["scan"]==n and q["stage"]==t and set(keys)<=set(arms)
    files={k+".ply":q["files"][k+".ply"] for k in keys}
    assert all(re.fullmatch(r"[a-f0-9]{64}",h) for h in files.values())
    for k in keys:assert sha(C.safe(d/(k+".npz")))==q["files"][k+".npz"]
    keep={"34BWideGrid":["certified","effective"],"34D25Grid":["regular","joint"],"34D75Grid":["regular","joint"],"34GrGrid":["Peak","Multi"],"34KGrid":["Nstrat","Sstrat"],"34L25Grid":["uniform"],"34L75Grid":["uniform"],"34PBGrid":["FieldFix","FieldFit"],"34QBGrid":["Late","DASelf"]}[t]
    for k in keep:
        path=C.safe(d/(k+".ply"));assert path.name not in files and path.is_file()
    for k,h in q["files"].items():
        if k.endswith(".ply") and k not in files:assert C.safe(d/k).is_file()
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="1b6769dbd8f0dc8e77ac2433094030513cc2d77836baaefd889c69cf43b5fc4f"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==136 and sum(x['bytes'] for x in r)==6657356318
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==136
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
