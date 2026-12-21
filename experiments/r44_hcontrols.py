"""Store reversible copies of selected R32 H development controls. Retain main reconstructions and receipts."""
from . import r44_coldgrid as G
from .r44_coldgrid import C,Path,sha,own,put,dump,dig,raw,convert,json,re,argparse
from unittest.mock import patch
PLAN=[["32Hdev",[24,37,40,106],"mid0 mid10 middle0 middle10 native0 native10 shared0 shared10 within0 within10","mid0 mid10 within0 within10"],["32Htransfer",[55,63,65,69,83,97],"mid0 mid10 middle0 middle10 native0 native10 shared0 shared10 within0 within10 origN0 origN10 origM0 origM10 origS0 origS10","mid0 mid10 within0 within10 origN0 origN10 origM0 origM10 origS0 origS10"]]
SLOTS=tuple((t,n) for t,ns,_,_ in PLAN for n in ns)
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold32-H-controls"
def src(t):
    assert t in {r[0] for r in PLAN}
    return ROOT/"sparse-round32/job-13132146"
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
    if t in ("32Htransfer","32Hdev"):
        assert {"middle0","middle10","native0","native10","shared0","shared10"}<=allkeys-chosen
        assert sha(C.safe(d/"area.csv"))==bank["area.csv"]
    else:raise AssertionError(t)
    files={}
    for k in sorted(allkeys):
        name=k+".ply";p=C.safe(d/name)
        assert re.fullmatch("[0-9a-f]{64}",bank[name])
        if k in chosen:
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
    assert dig(json.dumps(refs).encode())=="363dfc19e8d026931ff6b389fcf782ca32bea4ff5a6136a354e85652b0d26312"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==76 and sum(x['bytes'] for x in r)==3010163171
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==76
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
