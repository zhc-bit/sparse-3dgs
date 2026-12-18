"""Read-only verification by default. Located beside the R6 output's v1 receipt.
Run python -B recover.py --restore to recreate the exact original v1 cache.
Use --restore --ply to also unpack its PLY. Nothing is overwritten.
"""
import argparse,json,os
from pathlib import Path
if __package__:
    from . import r42_lossless as v
else:
    import r42_lossless as v

def inspect(b):
    assert __debug__ and v.R6.resolve(strict=True)==v.R6 and b==b.resolve(strict=True)
    assert b.parent.name=='output' and b.parent.parent.name in ('scan24','scan37','scan40','scan106')
    n=int(b.parent.parent.name[4:])
    assert b.name==f'vis_{n:03d}_d2s.ply.packed-v2'
    p=b.parent/f'vis_{n:03d}_d2s.ply';z,r=v.validate(p)
    manifest=json.loads(v.checked(b/'archive.json').read_text())
    assert set(manifest['files'])=={'payload.npz','payload.json','verified.json','r42_lossless.py','recover.py'}
    for name,digest in manifest['files'].items():assert v.sha(v.checked(b/name))==digest
    assert manifest['files']['r42_lossless.py']==v.sha(v.checked(Path(v.__file__)))
    assert manifest['files']['recover.py']==v.sha(v.checked(Path(__file__)))
    a=json.loads((b/'payload.json').read_text());rec=a['inputs'];met=rec['v1']
    assert rec['scan']==n and rec['arm']==p.parents[2].name
    assert rec['receipt']==v.sha(v.checked(r)) and json.loads(r.read_text())==met
    assert met['source']==str(p) and met['archive']==str(z) and met['original_trace']==v.sha(v.checked(p.parent/'dtueval-trace.json'))
    m=v.checked(p.parent/'mesh-in-dtu-mm.ply')
    assert rec['mm_path']==str(m) and v.sha(m)==rec['mesh']
    assert a['decoder']==manifest['files']['r42_lossless.py'] and a['digest']==manifest['files']['payload.npz']
    assert rec['recipe']==v.SAMPLER
    proof=json.loads((b/'verified.json').read_text())
    assert proof['payload']==a['digest'] and proof['receipt']==v.sha(b/'payload.json') and proof['full_compare'] is True
    assert proof['hashes']==[met['compressed'],met['sha256'],rec['points']]
    return p,z,m,rec

def run(b,restore=False,ply=False):
    p,z,m,rec=inspect(b);q=rec['v1']
    if z.exists():
        with v.checked(z).open('rb') as f:v.extract(b,m,rec,against=f)
        assert v.sha(z)==q['compressed']
    elif restore:
        assert not z.is_symlink()
        with v.temp(z) as handle:
            u=Path(handle.name)
            v.extract(b,m,rec,output=handle);handle.flush();os.fsync(handle.fileno())
        assert v.sha(u)==q['compressed'] and v.verify(u)==(q['sha256'],q['bytes'])
        v.safeinstall(u,z)
    else:v.extract(b,m,rec)
    if ply:
        assert restore
        if p.exists():assert v.sha(v.checked(p))==q['sha256']
        else:v.restore(p)
    print('PORTABLE6',rec['arm'],rec['scan'],q['compressed'],q['sha256'],z.exists(),p.exists(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--restore',action='store_true');ap.add_argument('--ply',action='store_true')
    a=ap.parse_args();run(Path(__file__).resolve().parent,a.restore,a.ply)
