"""D2e fixed-factor rendering intervention. No discovery or testing of new thresholds.
Render only the two matched donor and two verification inputs of each world.
The matching processes never import this module or see the input manifest.
"""
from pathlib import Path
import numpy as np
import argparse,csv,json,itertools
from . import r44_stereo as S
from . import r44_deeper as C

LEVELS=tuple('%d%d%d'%bits for bits in itertools.product(range(2),repeat=3))
def variant(img,seed,first):
    assert img.dtype==np.uint8 and len(img)==2 and first in (3,5)
    output={key:np.empty_like(img) for key in LEVELS}
    for j,x in enumerate(img):
        rng=np.random.default_rng([seed,1924,j+first])
        g=rng.uniform(.98,1.02);b=rng.uniform(-2.,2.,3);n=rng.normal(0.,1.,size=x.shape)
        for k in LEVELS:
            y=(g if k[0]=='1' else 1.)*x+(b if k[1]=='1' else 0.)+(n if k[2]=='1' else 0.)
            output[k][j]=np.rint(y).clip(0,255).astype('u1')
    return output

def inputs(data,lock,digest,out):
    assert lock.parent==data and S.sha(lock)==digest
    record=json.loads(lock.read_bytes());meta=[];pairs=[]
    for group in ['clean','shift']:
        src=data/group;assert S.sha(src/'sealed.json')==record['inputs'][group]
        f=json.loads((src/'sealed.json').read_bytes());meta.append(f)
        assert S.sha(src/'pairs.csv')==f['pairs']
        with (src/'pairs.csv').open(encoding='utf8') as stream:pairs.append(list(csv.DictReader(stream)))
    assert len(pairs[0])==len(pairs[1])==48
    output=dict(program=S.sha(Path(__file__)),previous=digest,order='gain,channel bias,noise',cases={})
    for k in LEVELS[1:-1]:
        for role in ('donor','check'):(out/k/role).mkdir(parents=True)
    for u,v in zip(*pairs):
        assert all(u[k]==v[k] for k in ('pair','level','g','t','seed','source_equal','source_leak','overlap'))
        for label in ('present','empty'):
            key,alt=u[label],v[label]
            assert key not in output['cases']
            output['cases'][key]=dict(shift=alt,files={k:{} for k in LEVELS[1:-1]})
            for role,first in [('donor',3),('check',5)]:
                raw=data/'clean'/role/(key+'.npz');stress=data/'shift'/role/(alt+'.npz')
                assert S.sha(raw)==meta[0]['cases'][key]['files'][role]
                assert S.sha(stress)==meta[1]['cases'][alt]['files'][role]
                x=C.read(raw);y=C.read(stress)
                images=variant(x.pop('rgb'),int(u['seed']),first)
                assert np.array_equal(images['111'],y.pop('rgb'))
                assert np.array_equal(images['000'],C.read(raw)['rgb'])
                assert set(x)==set(y)=={'C','R','K'} and all(np.array_equal(x[j],y[j]) for j in x)
                for k in LEVELS[1:-1]:
                    dst=out/k/role/(key+'.npz')
                    np.savez(dst,rgb=images[k],**x)
                    output['cases'][key]['files'][k][role]=S.sha(dst)
    assert len(output['cases'])==96
    f=out/'images.json';S.put(f,output)
    print('FACTORS44',96,6,2,S.sha(f))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--digest',required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();src=S.ensure(a.prior.resolve())
    inputs(src.parent,src,a.digest,S.ensure(a.out.resolve(),False))
