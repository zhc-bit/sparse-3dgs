"""Lossless cold storage for a fixed set of 150 nonfinal development ablation meshes.
Keep all input/final meshes, arrays, measurements, manifests and every untouched scene in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN={"29E1":["prioronly_away","prioronly_clear","prioronly_wrongcolor","prioronly_stable1","prioronly_stable2","prioronly_stable3","prioronly_stable4","rawpair_away","rawpair_clear","rawpair_wrongcolor","rawpair_stable1","rawpair_stable2","rawpair_stable3","rawpair_stable4","simple_away","simple_clear","simple_wrongcolor","simple_stable1","simple_stable2","simple_stable3","simple_stable4"],"31C3":["balance_copy","balance_tradecopy","balance_uniform","balance_image7","balance_resize","balance_nearest","prior_copy","prior_tradecopy","prior_uniform","prior_image7","prior_resize","prior_nearest","uniformvis_copy","uniformvis_tradecopy","uniformvis_uniform","uniformvis_image7","uniformvis_resize","uniformvis_nearest"]}
SLOTS=tuple((k,n) for k in PLAN for n in (24,37,40,106))
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold29-31-controls"
def src(t):
    assert t in PLAN
    return ROOT/("sparse-round"+t[:2])/"job-13132146"
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    assert q["scan"]==n and q["code"] and q["states"]
    spec=q["files"];keys=PLAN[t];files={}
    missing=set(k+".ply" for k in keys)-set(spec)
    assert missing==({k+"_stable4.ply" for k in ("prioronly","rawpair","simple")} if (t,n)==("29E1",40) else
        {k+"_nearest.ply" for k in ("balance","prior","uniformvis")} if (t,n)==("31C3",106) else set())
    for k in keys:
        name=k+".ply"
        if name in missing:continue
        assert re.fullmatch("[0-9a-f]{64}",spec[name]) and k+".npz" in spec
        assert sha(C.safe(d/(k+".npz")))==spec[k+".npz"]
        files[name]=spec[name]
    for k in set(spec)-set(files):
        if k.endswith(".ply"):
            p=C.safe(d/k)
            assert p.is_file() and not p.is_symlink()
    assert len(files)==len(keys)-len(missing)
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="8386027e9980b3a904a775702e11bbea8249b49fa92a2ce6004d07746b9e00b5"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==150 and sum(x['bytes'] for x in r)==7570599979
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==150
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
