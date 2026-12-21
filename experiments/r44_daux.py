"""Reversibly archive only selected R32DAdd auxiliary development meshes for six previously used scenes.
The primary benefit and cover paths plus all arrays, source products, proofs and evaluations stay in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
KEYS=["cheap_cover_copy","exposure_post","fixed_copy","fixed_post","gross_post","interp_post","near_post","reverse_post","skip_post","spread_post","tie_cover_copy","tie_cover_inference","tie_cover_post","valid_copy"]
SLOTS=tuple(("32DAdd",n) for n in (55,63,65,69,83,97))
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold32D-aux"
def src(t):
    assert t=="32DAdd"
    return ROOT/"sparse-round32/job-13132146"
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    assert q["stage"]==t and q["scan"]==n and q["inputs"] and q["code"]
    bank=q["files"]
    allkeys={key[:-4] for key in bank if key.endswith(".ply")}
    missing={55:{"skip_post"},97:{"exposure_post","fixed_copy","fixed_post"}}.get(n,set())
    assert allkeys<=set(q["arms"]) and set(KEYS)-allkeys==missing
    keep={"55":["benefit_blocks","benefit_copy","benefit_inference","benefit_post","cover_copy","cover_inference","cover_post","expect_benefit_post","tie_benefit_blocks","tie_benefit_conf","tie_benefit_copy","tie_benefit_inference","tie_benefit_post","tie_benefit_shuffle"],"63":["benefit_blocks","benefit_inference","benefit_post","cover_copy","cover_inference","cover_post","tie_benefit_blocks","tie_benefit_conf","tie_benefit_copy","tie_benefit_inference","tie_benefit_post","tie_benefit_shuffle"],"65":["benefit_blocks","benefit_copy","benefit_inference","benefit_post","cover_copy","cover_inference","cover_post","expect_benefit_post","tie_benefit_blocks","tie_benefit_conf","tie_benefit_copy","tie_benefit_inference","tie_benefit_post","tie_benefit_shuffle"],"69":["benefit_inference","cover_copy","cover_inference","cover_post","expect_benefit_post","tie_benefit_blocks","tie_benefit_conf","tie_benefit_copy","tie_benefit_inference","tie_benefit_post","tie_benefit_shuffle"],"83":["benefit_blocks","benefit_copy","benefit_inference","benefit_post","cover_copy","cover_inference","cover_post","expect_benefit_post","tie_benefit_blocks","tie_benefit_conf","tie_benefit_copy","tie_benefit_inference","tie_benefit_post","tie_benefit_shuffle"],"97":["benefit_blocks","benefit_copy","benefit_inference","benefit_post","cover_copy","cover_inference","cover_post","expect_benefit_post","tie_benefit_blocks","tie_benefit_conf","tie_benefit_copy","tie_benefit_inference","tie_benefit_post","tie_benefit_shuffle"]}[str(n)]
    assert set(keep)==allkeys-set(KEYS) and all((d/(k+".ply")).is_file() for k in keep)
    files={}
    for k in sorted(allkeys):
        name=k+".ply";p=C.safe(d/name)
        assert re.fullmatch("[0-9a-f]{64}",bank[name])
        if k in KEYS:
            assert sha(C.safe(d/(k+".npz")))==bank[k+".npz"]
            files[name]=bank[name]
        else:assert p.is_file() and not p.is_symlink()
    assert set(files)=={k+".ply" for k in KEYS if k not in missing}
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="e8f8209c9fed3e217d4fe96097633f321266eec3ffa82de4b0d008b1eda0c03b"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==80 and sum(x['bytes'] for x in r)==4112774816
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==80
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
