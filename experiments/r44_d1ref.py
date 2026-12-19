"""D1-only privileged depth diagnostic. Never imported by the RGB branch."""
import numpy as np
from . import r43_record as rec
def privileged(n,root,ids):
    assert ids in [(46,42),(47,43)] and n in rec.DEV
    rows=[];proof={}
    for v in ids:
        path=rec.checked(root/f'scan{n}/depth'/f'depth_map_{v:04d}.pfm')
        doc=rec.read(path.with_suffix('.json'))
        assert doc['file']==path.name
        rec.match(path,doc['sha256']);proof[str(v)]=doc['sha256']
        with path.open('rb') as fp:
            assert fp.readline().strip()==b'Pf' and fp.readline().split()==[b'1600',b'1200'] and float(fp.readline().strip())==-1.
            raw=np.fromfile(fp,dtype='<f4')
        depth=raw.reshape(1200,1600)[::-1].copy()
        assert np.isfinite(depth).all()
        rows.append(depth)
    return np.stack(rows),proof
