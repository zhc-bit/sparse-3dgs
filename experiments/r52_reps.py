"""Optional 15-scan K5 cold repetition coverage. No change to the three-view model."""
import sys
import r52_factor as F
import r52_lock as A
from pathlib import Path
from unittest.mock import patch
from r52_factor import Z,R,J
def run(rep):
    pin=F.verify();A.confirm()
    assert rep in (2,3)
    assert A.K.ALL==Z.ALL and A.K.SIX==Z.SIX
    ns=A.EXTRA[::-1] if rep==2 else A.EXTRA
    assert len(ns)==9 and set(ns)==set(Z.ALL)-set(Z.SIX)
    A.select(rep)
    d=A.K.OUT
    R.put(d/'supplement.json',dict(plan=pin,program=R.sha(Path(__file__)),worker=R.sha(A.HERE),scans=list(ns),rep=rep,
       note='Only extend the parent dispatch allowlist. Each child still runs the exact original locked fresh process.'))
    for n in ns:
        f=d/f'seal-{n}.json'
        if f.exists():
            assert R.read(f)==A.K.inspect(n)
            continue
        with patch.object(A.K,'SIX',Z.ALL):A.once(n,rep)
        assert R.read(f)==A.K.inspect(n)
    assert A.K.SIX==Z.SIX
    out={str(n):R.sha(d/f'seal-{n}.json') for n in Z.ALL}
    R.put(d/'replicated.json',out);print('K52_REPEATS',rep,len(out),R.sha(d/'replicated.json'),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
