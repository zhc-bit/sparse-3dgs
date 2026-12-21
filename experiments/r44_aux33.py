"""Lossless cold storage for a fixed set of 212 nonfinal development ablation meshes.
Keep all input/final meshes, arrays, measurements, manifests and every untouched scene in place.
"""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN={"33AGrid":["shuffle","global","half","tiny","broad","tile","random","quarter"],"33C0Grid":["cover","single","multi","center","shuffle","mean"],"33C1Grid":["midp","nativecovp"],"33C2Grid":["floor","dual","avg","perm","ctr"],"33C2bGrid":["lctr"],"33D1Grid":["split","cycle","triple","simple","reverse","added"],"33D2Grid":["orient","radius","linear","diffuse","bend","finite"],"33D3Grid":["recheck","forward","split","simpler","large","noopt","append","center","slope"],"33F1Grid":["close","risk","active","random"],"33TJointGrid":["recheck","forward","noopt","center"]}
SLOTS=tuple((k,n) for k in PLAN for n in ((55,63,65,69,83,97) if k=="33TJointGrid" else (24,37,40,106)))
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold33-aux"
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
    assert q["inputs"] and set(q["files"])=={k+".ply" for k in arms}
    keep={"33AGrid":["middle","split"],"33C0Grid":["thin"],"33C1Grid":["nativep","thinpaint"],"33C2Grid":["area","vis"],"33C2bGrid":["light","lvis"],"33D1Grid":["open","raw","known"],"33D2Grid":["xyz","transport"],"33D3Grid":["direct","old","jointly"],"33F1Grid":["full","guard","strict"],"33TJointGrid":["direct","old","jointly"]}[t]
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
    assert dig(json.dumps(refs).encode())=="2524b4ba2ba8d6e25dd2906263709e48a30823dc71142cad9bed7b8443fbe2ee"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==212 and sum(x['bytes'] for x in r)==10542049549
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==212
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
