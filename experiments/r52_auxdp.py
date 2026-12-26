"""52B. Native DP extra nine scenes; inspect and verify the released camera model.
Only the external auditor's six-scene routing and the cluster-count assertion for
37 are expanded. Author launch strings and all author code are unchanged.
"""
import os,sys,hashlib,json,inspect
from pathlib import Path
from unittest.mock import patch
sys.path[0:0]=[os.environ['SRC52'],os.environ['DP52']]
import r52_dpsource as sources,r52_dp as timer
q=timer.q
def go(n,mode):
    assert n in sources.EXTRA and mode in ('check','build')
    assert timer.sha(Path(sources.__file__))=='07b34cc77cb955c6cac811b786643d9a794008545ec1d07b8aa77469725e4878'
    assert timer.sha(Path(q.__file__))=='397dba8633c3f195a4d0c2cec5387d55730c26bbace6e9677cc762d4047ee0ca'
    assert timer.sha(timer.LOCK)==sources.PIN
    src=inspect.getsource(q.commands)
    assert src.count('(55,63,97)')==1
    fn=src.replace('(55,63,97)','(37,55,63,97)')
    methods={}
    exec(compile(fn,'r46_dpauthor.extra-nine-verifier','exec'),q.__dict__,methods)
    def get(m):
        assert m==n
        z=sources.verify(n)
        receipt=sources.ROOT/f'verified/scan{n}.json'
        x=timer.read(receipt)
        assert x['inputs']==z and x['manifest']==sources.H and x['scan']==n
        return z
    with patch.object(q,'SIX',sources.EXTRA),patch.object(q,'DATA',sources.ROOT/'small_overlap'),patch.object(q,'commands',methods['commands']),patch.object(q,'inputs',get):
        meta,s,m,y,d,old=timer.setup(n,1)
        expected=4 if n==37 else 1
        args=meta['extraction']
        assert args[args.index('--num_cluster')+1]==str(expected)
        assert set(p.name for p in (s/'images').glob('*.png'))=={'0022.png','0025.png','0028.png'}
        detail=dict(timer=timer.sha(Path(timer.__file__)),wrapper=timer.sha(Path(__file__)),source=timer.sha(Path(sources.__file__)),
            release=sources.H,check=hashlib.sha256(fn.encode()).hexdigest(),scan=n,meta=meta,clusters=expected)
        timer.put(timer.HOME/f'extra-request/scan{n}.json',detail)
        print('DP_EXTRA',n,expected,len(meta['release']),flush=True)
        if mode=='build':timer.main(n,1,'build')
if __name__=='__main__':
    if sys.argv[1]=='check':
        for n in sources.EXTRA:go(n,'check')
    else:go(int(sys.argv[1]),'build')
