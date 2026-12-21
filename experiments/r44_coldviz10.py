"""Lossless storage for just the 28 R10 evaluation D-to-S coloured point visualizations.
No model, mesh, statistic, input, S-to-D or other experiment file is a candidate.
"""
from . import r44_cold as C
from pathlib import Path
import argparse,json,hashlib,os
DIR=C.ROOT/'sparse-round10/job-1221425/10A/dtu'
def entries():
    return [DIR/name/f'scan{n}'/'output'/f'vis_{n:03d}_d2s.ply'
            for name in ('grey_mid','low','reflect_mid','ring','union','wide','wide_mid') for n in C.D]
def record(p):
    assert p in entries() and DIR.resolve()==DIR
    x=p.parent;rel=str(p.relative_to(C.ROOT))
    for q in ('metrics.json','dtueval-trace.json','mesh-in-dtu-mm.ply'):
        assert C.safe(x/q).is_file() and (x/q).stat().st_size>0
    dst,meta=C.names(p)
    if p.exists():
        sig=C.signature(p)
        with p.open('rb') as f:
            head=[]
            for _ in range(30):
                line=f.readline(150);head.append(line)
                if line==b'end_header\n':break
        assert head[0]==b'ply\n' and head[1]==b'format binary_little_endian 1.0\n' and head[-1]==b'end_header\n'
        assert head[3].startswith(b'element vertex ') and len(head)==11
        assert head[4:10]==[('property '+x+'\n').encode() for x in ('double x','double y','double z','uchar red','uchar green','uchar blue')]
        assert sig[2]==sum(map(len,head))+27*int(head[3].split()[-1]) and 50_000_000<sig[2]<2_000_000_000
    else:
        assert C.safe(dst).is_file() and C.safe(meta).is_file()
        q=json.loads(meta.read_bytes());assert q['original']==rel
        sig=q['signature']
    return [rel,sig[2],sig[3],C.sha(x/'metrics.json'),C.sha(x/'dtueval-trace.json'),C.sha(x/'mesh-in-dtu-mm.ply')]
def main():
    assert __debug__ and Path.cwd().resolve().is_relative_to(C.ROOT)
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['list','compact','check','restore'])
    p.add_argument('--slot',type=int,default=0);p.add_argument('--slots',type=int,default=1)
    p.add_argument('--pin');p.add_argument('--one')
    a=p.parse_args();seq=entries();assert len(set(seq))==28
    assert DIR.resolve()==DIR and C.D==(24,37,40,106)
    field=[record(p) for p in seq]
    assert sum(t[1] for t in field)==9030923428
    pin=hashlib.sha256(json.dumps(field).encode()).hexdigest()
    print('R10_CANDIDATES',pin,len(field),sum(x[1] for x in field),C.sha(Path(C.__file__)),flush=True)
    if a.action=='list':
        for q in field:print('SCOPE10',q[0],q[1])
        return
    assert a.pin==pin and 0<=a.slot<a.slots<=2
    group=seq[a.slot::a.slots]
    if a.action=='restore':
        assert a.one and C.ROOT/a.one in group
        group=[C.ROOT/a.one]
    else:assert not a.one
    total=0
    for q in group:
        assert record(q)==field[seq.index(q)]
        total+=C.run(q,a.action)
        if a.action=="compact":
            assert not q.exists()
            C.confirm(q)
        assert record(q)==field[seq.index(q)]
    print('R10_VERIFIED',pin,a.action,a.slot,len(group),total,flush=True)
if __name__=='__main__':main()
