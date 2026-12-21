"""Store reversible copies of selected R32-33 development controls. Retain main reconstructions and receipts."""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN=[["32C3Grid",[24,37,40,106],"crossfree crossjoint crossmiddle direct fixed free joint measured mid middle offset penalty repeat size space within","crossfree crossjoint crossmiddle direct offset penalty repeat size space within"],["32DSolve",[55,63,65,69,83,97],"fixed free joint measured mid middle offset penalty raw size space","offset penalty size space"],["33H",[24,37,40,106],"append0 append10 diffuse0 diffuse10 direct0 direct10 forward0 forward10 jointly0 jointly10 middle0 middle10 native0 native10 noopt0 noopt10 raw0 raw10 recheck0 recheck10 shared0 shared10","direct0 direct10 forward0 forward10 noopt0 noopt10 recheck0 recheck10"],["33TH",[55,63,65,69,83,97],"center0 center10 direct0 direct10 forward0 forward10 jointly0 jointly10 middle0 middle10 native0 native10 noopt0 noopt10 recheck0 recheck10 shared0 shared10","center0 center10 direct0 direct10 forward0 forward10 noopt0 noopt10 recheck0 recheck10"]]
SLOTS=tuple((t,n) for t,ns,_,_ in PLAN for n in ns)
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold32-33-aux"
def src(t):
    assert t in {r[0] for r in PLAN}
    return ROOT/("sparse-round32/job-13132146" if t.startswith("32") else "sparse-round33/job-1494311")
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=src(t)/t/f"scan{n}"
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/"sealed.json");q=json.loads(orig.read_bytes())
    assert q["stage"]==t and q["scan"]==n and q["inputs"] and q["code"]
    row,=[v for v in PLAN if v[0]==t];chosen=set(row[3].split());bank=q["files"]
    allkeys=set(row[2].split())
    assert chosen<allkeys=={key[:-4] for key in bank if key.endswith(".ply")}
    assert allkeys<={v[0] if isinstance(v,list) else v for v in q["arms"]}
    if t.startswith("33"):
        assert {"middle0","middle10","native0","native10","shared0","shared10","jointly0","jointly10"}<=allkeys-chosen
        assert sha(C.safe(d/"area.csv"))==bank["area.csv"]
    else:assert {"joint","free","fixed","measured","mid","middle"}<=allkeys-chosen
    files={}
    for k in sorted(allkeys):
        name=k+".ply";p=C.safe(d/name)
        assert re.fullmatch("[0-9a-f]{64}",bank[name])
        if k in chosen:
            if t.startswith("32"):assert sha(C.safe(d/(k+".npz")))==bank[k+".npz"]
            files[name]=bank[name]
        else:assert p.is_file() and not p.is_symlink()
    assert set(files)=={k+".ply" for k in chosen}
    own(HOME);label=t+"-"+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+".zip")),C.safe(HOME/(label+".json"))
pack,verify,test=G.pack,G.verify,G.test
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(src(t)/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="8f605f9b340e81972cd3de12f2a2df2549df910c2a82b589cc996a9e9868ea5f"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==156 and sum(x['bytes'] for x in r)==5916255446
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==156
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
