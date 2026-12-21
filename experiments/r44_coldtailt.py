"""Lossless cold storage for a fixed set of 30 nonfinal R40 ablation meshes.
Keep all input/final meshes, arrays, measurements, manifests and every untouched scene in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN={"40E":["Block","Random","Self"],"40ET":["Block","Random","Self"]}
SLOTS=tuple([(t,n) for t in PLAN for n in ((24,37,40,106) if t=="40E" else (55,63,65,69,83,97))])
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold-40-aux-1"
def src(t):
    assert t in PLAN
    return ROOT/("sparse-round"+t[:2])/"job-1494311"
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    keys=PLAN[t]
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    assert q["scan"]==n and q.get("stage",t)==t and len(set(keys))==len(keys)
    assert all(k+"-grid.json" in q["files"] and k+"/output/dtueval-trace.json" in q["files"] and k+".ply" in q["files"] for k in keys)
    files={k+".ply":q["files"][k+".ply"] for k in keys}
    assert all(re.fullmatch(r"[a-f0-9]{64}",h) for h in files.values())
    for k in keys:
        for f in (k+"-grid.json",k+"/output/dtueval-trace.json"):assert sha(C.safe(d/f))==q["files"][f]
    keep={"40E":["Base","Conditional","Expected","Up"],"40ET":["Base","Conditional","Expected","Up"]}[t]
    for k in keep:
        path=C.safe(d/(k+".ply"));assert path.name not in files and path.is_file()
    for k in keep:assert sha(C.safe(d/(k+".ply")))==q["files"][k+".ply"]
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="b0aafced2c70e3d88d3c02563def0e2f046c4ddad69b310852c00eb4326366af"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==30 and sum(x['bytes'] for x in r)==1502289919
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==30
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
