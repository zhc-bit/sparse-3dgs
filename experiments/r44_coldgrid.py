"""34. Seven older grid ablations. Preserve original and final meshes, weights and all signed measurements.
Only work on the explicitly registered development + previously seen groups.
"""
from . import r44_cold as C
from pathlib import Path
import hashlib,os,json,re,zipfile,argparse,stat,sys
import numpy as np
STAGE=("34AFixedGrid","34AWideGrid","34EFixedGrid","34EWideGrid","34ResolvedGrid","34TResolvedGrid","34TWideGrid")
KEYS=("center","direct","forward","noopt","recheck")
SLOTS=tuple((k,n) for k in STAGE for n in ((55,63,65,69,83,97) if k.startswith("34T") else (24,37,40,106)))
ROOT=C.ROOT
FROM=ROOT/'sparse-round34/job-1494311'
HOME=ROOT/'sparse-round44/job-18193332/reports/cold34-grid'
sha=C.sha
def dump(v):return json.dumps(v,sort_keys=True,separators=(',',':')).encode()
def dig(b):return hashlib.sha256(b).hexdigest()
def own(p):
    if not p.exists():p.mkdir()
    assert p.is_dir() and p.resolve()==p and ROOT in p.parents
def put(p,z):
    if p.exists():
        assert C.safe(p).read_bytes()==dump(z)
    else:C.publish(p,lambda f:f.write(dump(z)))
def scope(i):
    assert __debug__ and 0<=i<len(SLOTS)
    t,n=SLOTS[i];d=FROM/t/f'scan{n}'
    assert d.resolve(strict=True)==d and ROOT in d.parents and d.is_dir()
    orig=C.safe(d/'sealed.json');z=json.loads(orig.read_bytes())
    assert z['scan']==n and z['stage']==t
    assert set(KEYS)<=set(z["arms"])
    files={k+".ply":z["files"][k+".ply"] for k in KEYS}
    assert all(re.fullmatch(r"[a-f0-9]{64}",x) for x in files.values())
    for k in KEYS:assert sha(C.safe(d/(k+".npz")))==z["files"][k+".npz"]
    for k,h in z["files"].items():
        if k.endswith(".ply") and k not in files:
            assert k[:-4] in z["arms"] and C.safe(d/k).is_file() and not (d/k).is_symlink()
    assert all(k in z["files"] for k in ("middle.ply","raw.ply","jointly.ply"))
    own(HOME);label=t+'-'+str(n)
    return d,dict(slot=i,stage=t,scan=n,files=files,receipt=sha(orig)),C.safe(HOME/(label+'.zip')),C.safe(HOME/(label+'.json'))
def raw(d,src,k):
    assert k in src['files'];p=C.safe(d/k)
    stamp=C.signature(p);assert 100000<stamp[2]<250000000
    u=p.read_bytes();assert len(u)==stamp[2] and dig(u)==src['files'][k] and C.signature(p)==stamp
    return u,stamp
def split(raw):
    a=raw.index(b'end_header\n')+11
    assert a<2048 and raw.startswith(b'ply\nformat binary_little_endian 1.0\n')
    n=int(re.search(b'element vertex ([0-9]+)',raw[:a])[1])
    m=int(re.search(b'element face ([0-9]+)',raw[:a])[1])
    v=a+n*24
    assert n>0 and m>0 and v+m*13==len(raw)
    return (raw[:a],raw[a:v],raw[v:])
def segment(x,w,back):
    b=np.frombuffer(x,np.uint8)
    if not back:
        y=b.reshape(-1,w).T.copy()
        y[:,1:]=y[:,1:]-y[:,:-1]
        return y.tobytes()
    z=np.add.accumulate(b.reshape(w,-1),axis=1,dtype=np.uint8)
    return z.T.tobytes()
def convert(u,back=False):
    a,b,c=split(u)
    return a+segment(b,24,back)+segment(c,13,back)
def create(d,src,out):
    records={}
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        z.writestr('source.json',dump(src))
        for k in sorted(src['files']):
            u,stamp=raw(d,src,k);records[k]=stamp
            a=convert(u);assert convert(a,True)==u
            z.writestr(k,a)
        z.writestr('stamps.json',dump(records))
    return records
def pack(i):
    d,s,out,meta=scope(i)
    assert all((d/k).is_file() for k in s['files'])
    if not out.exists():
        assert not meta.exists()
        records=C.publish(out,lambda f:create(d,s,f))
    else:
        with zipfile.ZipFile(out) as z:
            assert z.read('source.json')==dump(s)
            records=json.loads(z.read('stamps.json'))
    src=sum(x[2] for x in records.values());size=C.signature(out)[2]
    assert size<src
    info=dict(source=s,mode='layout-byte-delta-v1',signature=records,original=src,size=size,archive=sha(out))
    put(meta,info)
    return verify(i,expect=True)
def verify(i,expect=None,restore='',release=False):
    d,s,out,meta=scope(i);m=json.loads(meta.read_bytes())
    assert m['source']==s and m['mode']=='layout-byte-delta-v1'
    assert C.signature(out)[2]==m['size'] and sha(out)==m['archive']
    assert set(m['signature'])==set(s['files']) and (not restore or restore in s['files'])
    src=0;left=0
    with zipfile.ZipFile(out) as z:
        assert z.read('source.json')==dump(s) and z.read('stamps.json')==dump(m['signature'])
        assert sorted(z.namelist())==sorted([*s['files'],'source.json','stamps.json'])
        for k,h in sorted(s['files'].items()):
            stamp=m['signature'][k];p=C.safe(d/k);src+=stamp[2]
            assert z.getinfo(k).file_size==stamp[2]
            a=z.read(k)
            u=convert(a,True)
            assert dig(u)==h and len(u)==stamp[2] and src<=m['original']
            if expect is not None:assert p.exists()==expect
            if p.exists():
                assert sha(p)==h and C.signature(p)[2]==stamp[2]
                if release:
                    assert not restore and C.signature(p)==stamp and sha(d/'sealed.json')==s['receipt']
                    assert p.parent==d and p.name==k and p.resolve(strict=True)==p
                    p.unlink()
            if restore==k and not p.exists():
                C.publish(p,lambda f:f.write(u));os.chmod(p,stamp[4]);assert sha(p)==h
            left+=int(p.exists())
    assert src==m['original']
    if release:assert not left
    a=dict(slot=i,reference=sha(meta),archive=m['archive'],members=len(s['files']),bytes=src,
        packed=m['size'],recovered=src-m['size'])
    print('GRID34_ARCHIVE',i,len(s['files']),left,src,m['size'],src-m['size'],flush=True)
    return a
def test(i):
    d,s,p,m=scope(i);x=None;before=0
    for k in sorted(s['files']):
        u,_=raw(d,s,k);before+=len(u)
        assert convert(convert(u),True)==u
    print('GRID34_SCOPE',i,len(s['files']),before,flush=True)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('scope','pack','verify','release','check','restore'))
    a.add_argument('--slots',nargs='+',type=int,choices=range(len(SLOTS)));a.add_argument('--seal');a.add_argument('--one')
    q=a.parse_args();assert __debug__ and ROOT.resolve()==ROOT
    refs=[[t,n,sha(C.safe(FROM/t/f'scan{n}'/'sealed.json'))] for t,n in SLOTS]
    assert dig(json.dumps(refs).encode())=="54c735ed6fcb6c5336280d48a7907d72acd354785f8a0aa3bc436c20e897d38a"
    slots=q.slots or list(range(len(SLOTS)));assert len(set(slots))==len(slots)
    own(HOME);p=HOME/'manifest.json';C.safe(p)
    if q.action=='scope':
        for i in slots:test(i)
    if q.action=='pack':
        for i in slots:pack(i)
    if q.action=='verify':
        assert not q.slots
        r=[verify(i,True) for i in slots]
        assert sum(x['members'] for x in r)==160 and sum(x['bytes'] for x in r)==7960042397
        put(p,r);print('ARCHIVE_SEAL',sha(p),sum(x['recovered'] for x in r),flush=True)
    if q.action in ('release','check'):
        assert q.seal and sha(p)==q.seal
        r=json.loads(p.read_bytes())
        assert len(r)==len(SLOTS) and sum(x['members'] for x in r)==160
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
if __name__=='__main__':main()
