"""Use exactly the original ETH3D sources and gauge for the one frozen strong baseline.
No views or sample selection based on scores. Re-run motion after each initialization.
"""
from pathlib import Path
from unittest.mock import patch
import sys
import r49_build as G,r49_init as I
from r49_init import J,R,read,sha
ROOT=J/'results/49CETH'
VERSION=sha(Path(__file__).resolve())
def main(mode):
    key=I.ROOT/'decision.json';sel=read(key);arm=sel['strong'];assert not sel['D8'] and arm in I.STRONG
    if mode=='init':
        I.main('eth',arm);return
    if mode=='build':
        import r48_eth as T
        T.X.check()
        orig=G.buildcell
        def checked(trip,w,req,tag,out):
            cfg=T.X.state(req['scan'])[0]
            assert cfg['unit']>0 and cfg['profile']==req['profile']
            r=dict(req,unit=cfg['unit'],transfer=VERSION,decision=sha(key),inputs=cfg['names'][:3])
            return orig(trip,w,r,tag,out)
        with patch.object(G,'buildcell',checked):G.main('eth','49A','49CETH')
        R.put(ROOT/'sealed.json',read(ROOT/'eth-sealed.json'));return
    if mode=='score':
        import r48_ethread as E
        E.execute(ROOT,[arm,'D7'],[(arm,'D7')]);return
    if mode=='report':
        import r48_stats as A
        d=ROOT.parent/'49CETH-score';f=d/'scene.csv';src=read(d/'sealed.json')
        assert sha(f)==src['summary'] and src['input']==sha(ROOT/'sealed.json')
        for n,s in src['proof'].items():R.match(d/n/'verified.json',s);R.verify(d/n)
        a=A.table(f);rows=[]
        for n in src['proof']:
            metric=lambda j,b,k:float(next(r for r in a if r['scene']==n and r['arm']==j and r['part']==b)[k])
            diff=lambda b,k:metric('D7',b,k)-metric(arm,b,k)
            row=dict(scene=n,parent=arm,near=diff('near','hit5'),all5=diff('all','hit5'),psnr=diff('all','psnr'),coverage=diff('all','valid'),cap=diff('all','cap20'))
            rows.append(row);print('TRANSFER',n,*[round(row[k],6) for k in ('near','all5','psnr','coverage','cap')])
        s=A.stats([r['near'] for r in rows]);psnr=A.avg(r['psnr'] for r in rows)
        ok=s['mean']>=.2 and s['wins']>=5 and s['loo_low']>0 and psnr>=-.02
        out=J/'reports/49ETH'
        R.table(out/'paired.csv',rows);R.put(out/'test.json',dict(arm=arm,**s,all_psnr=psnr,passed=ok))
        R.seal(out,dict(version=VERSION,score=sha(d/'sealed.json'),decision=sha(key)),[out/'paired.csv',out/'test.json'])
        print('ETH_GATE',arm,s['mean'],s['wins'],s['loo_low'],psnr,ok,flush=True)
        return
    raise ValueError(mode)
if __name__=='__main__':main(sys.argv[1])
