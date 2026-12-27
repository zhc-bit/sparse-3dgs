"""Resume sealed 168 by using the R52 evaluation bank root for only the five R47 camera sets."""
from pathlib import Path
from unittest.mock import patch
from experiments import r43_record as R
import sys,os
J=Path(os.environ['J'])
assert R.ROOT in J.parents and J.resolve()==J
src=J/'src/aaba17c2732d9ee0e93c98ab9f03b63b6de7f5b0'
R.match(src/'r168_score15.py','c955a419a7c7bcf43312035c5156fb1e22e324c5f200e89d13bd9476267a02be')
sys.path.insert(0,str(src))
import r168_score15 as C
assert C.P=='c955a419a7c7bcf43312035c5156fb1e22e324c5f200e89d13bd9476267a02be' and C.ROOT==J/'reports/168'/C.P[:12]
E=C.E.A.E
bank=E.bank
def bank52(n):
    assert E.TRUTH.parent==R.ROOT/'sparse-round47/job-18193332'
    assert E.IN==E.TRUTH.parent/'data' and E.L.BASE==J
    with patch.object(E.L,'BASE',E.TRUTH.parent):
        return bank(n)
if __name__=='__main__':
    arm=sys.argv[1]
    with patch.object(E,'bank',bank52):
        C.step(arm)
    assert E.L.BASE==J
    R.put(C.ROOT/arm/'resume.json',dict(scores=R.sha(C.ROOT/arm/'scores.json'),bank_root=str(E.TRUTH.parent),wrapper=R.sha(Path(__file__)),core=C.P))
