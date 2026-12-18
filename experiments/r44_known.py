"""Calibrated RGB for the Known controls only. Receipts for all other branches use observed RGB.
No geometry, class annotation or expected depth is sent to a matching process.
"""
from pathlib import Path
import argparse,json,csv,numpy as np
from . import r44_stereo as M, r44_window as W, r44_deeper as C
from .r44_tiltscore import locked
ORD=('Legacy','000','001','110','111')
OLD={'a-fit':'f26163faedff13c369affa6f2c63630b7846e0ce070dcc01da888a5f8545c6ec',
'a-check':'b2f804c7d317bf9cf3609fc6bee9078fe04a6dbb56e361433f42b81dead2968a',
'b-fit':'dc5b84ae012b9217dd6ae816bc4d5094d664d715d1fcd3f498a226ccd9c3d4c2',
'b-check':'76987a83ed7390ab61d7a1e9729bd56cef696ae326e56c641b0d98dd2320523e',
'c-fit':'27bbafdc31936ff042f33427a0cdc9a9ace66f60b31005dbede3df753e77e3c2',
'c-check':'9e4266cc0406f0ddf159eeb01c3ea21a5786c3f7c123bf3153933f861b53376a'}
def checked(p,h):
    M.ensure(p);assert M.sha(p)==h
    return json.loads(p.read_bytes())
def main():
    p=argparse.ArgumentParser()
    p.add_argument('dir',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=M.ensure(a.dir.resolve());out=M.ensure(a.out.resolve(),False)
    assert out.parent==root
    tilt=root/'tilt-v1';book=checked(tilt/'readout-run1.json','3e10150626a6f1280b34533d754ed138dda2510e0fe656cbd2bab9c75499ac8a')
    rec=checked(root/'photojob-v1/check.json','04dc4f0886986a1545222ad800bc18f0f2b132aefe8344204c6962269053c864')
    stages={phase:{} for phase in ('fit','check')}
    for tag in ORD:
        if tag=='Legacy':
            base=root/'world-v1';meta=checked(base/'sealed.json','3529a4c929468507ad83a5dc611fe0903aa60957806a9159168600b516032e1c')
            loc={k:root/({'a':'stereo','b':'window','c':'deeper'}[k[0]]+'-'+k[2:]+'-v1') for k in OLD}
            ledger={k:{'a':M,'b':W,'c':C}[k[0]].locked(loc[k],h,k[2:]) for k,h in OLD.items()}
        else:
            name='shift' if tag=='111' else 'clean'
            code=tilt/name;meta=checked(code/'sealed.json',book['inputs'][name])
            if tag in ('000','111'):source=tilt/(name+'-run1');base=code;ref=book['receipts'][name]
            else:source=root/'photojob-v1'/tag;base=root/'photometric-v1'/tag;ref=rec['cases'][tag]
            loc={k:source/k for k in OLD};ledger=locked(source,ref)
        seeds={}
        if tag in ('110','111'):
            assert M.sha(code/'pairs.csv')==meta['pairs']
            with (code/'pairs.csv').open() as f:
                for row in csv.DictReader(f):
                    for k in ('present','empty'):seeds[row[k]]=int(row['seed'])
        for phase,role,first in [('fit','donor',3),('check','check',5)]:
            items={}
            for key in sorted(ledger['a-fit']['cases']):
                f=base/role/(key+'.npz')
                assert M.sha(f)==ledger['a-'+phase]['cases'][key][role]
                files={'observed':f,'known':f}
                if seeds:
                    img=C.read(f);x=img['rgb']
                    for j in range(2):
                        rng=np.random.default_rng([seeds[key],1924,j+first])
                        gain=rng.uniform(.98,1.02);b=rng.uniform(-2,2,3)
                        x[j]=np.rint((x[j]-b)/gain).clip(0,255).astype('u1')
                    dest=out/tag/role/f.name;dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('xb') as stream:np.savez(stream,**img)
                    files['known']=dest
                for component in ['b-'+phase,'c-'+phase]:
                    file=loc[component]/f.name
                    assert M.sha(file)==ledger[component]['cases'][key]['file'];files[component]=file
                items[key]={k:[str(p.relative_to(root)),M.sha(p)] for k,p in files.items()}
            assert len(items)==96;stages[phase][tag]=items
    for phase,groups in stages.items():
        dest=out/(phase+'.json');M.put(dest,dict(code=M.sha(Path(__file__)),phase=phase,inputs=groups))
        print('INPUT44F',phase,len(groups),M.sha(dest))
if __name__=='__main__':main()
