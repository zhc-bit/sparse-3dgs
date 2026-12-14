"""Separate compatibility test. A manifest contains exactly three poses and RGB paths.
The reconstruction process takes only these manifests and not its source dataset.
"""
from .r41_state import *
from .r32_sources import raw
from .r41_triplet import rawsha,read_inputs
from .r34_points import read
def prepare(n,folder0):
    K,E,paths,hs=raw(n,SOURCES);name='scan'+str(n)
    m=dict(name=name,units='m',aperture='matched',photos=[
          dict(K=k.tolist(),w2c=e.tolist(),file=f,sha256=h) for k,e,f,h in zip(K,E,paths,hs[1:])])
    d=folder0/'inputs';d.mkdir(exist_ok=True,parents=True);p=d/(name+'.json')
    if not p.exists():io.put(p,m)
    assert io.read(p)==m and read_inputs(p)[0]==name
    print('INPUT41',name,io.sha(p),flush=True)
def verify(n,d,model):
    a=d/'exports'/('scan'+str(n))/model
    p=a/'complete.json';q=io.read(p)
    assert q['mode']==model and q['name']=='scan'+str(n)
    for k,h in q['files'].items():io.verified(scoped(a/k),h)
    io.verified(d/'inputs'/('scan'+str(n)+'.json'),q['identity']['manifest'])
    ref=root39(n,model);w=get39(n,ref+'Input','evidence')
    for k,h in q['inputs'].items():assert h==rawsha(w[k]),(n,model,k)
    x=read(a/'field.npz');y=read(sealed39(n,ref,branch41(model)+'.npz'))
    delta=np.abs(x['xyz'].astype('f8')-y['xyz'])*1000
    assert np.isfinite(delta).all()
    with np.load(a/'median.npz',allow_pickle=False) as u:
        z=u['z'].astype('f8')
    assert z.shape==(3,504,672) and np.isfinite(z).all()
    return dict(scan=n,model=model,seconds=q['total_s'],field_seconds=q['field_s'],peak=q['peak'],
        input_keys=len(q['inputs']),mae_xyz_mm=delta.mean(),p99_xyz_mm=np.percentile(delta,99),
        vertices=q['mesh']['vertices'],faces=q['mesh']['faces'],field_sha=q['field']['sha'],
        mesh_sha=q['mesh']['sha'],result=io.sha(p),ancestor=receipt39(n,ref)[2])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--check',choices=['K','N'])
    a=p.parse_args();d=scoped(a.root);assert folder('R41') in d.parents
    if not a.check:
        for n in a.scan:prepare(n,d)
    else:
        q=[verify(n,d,a.check) for n in a.scan]
        name=d/('recheck-'+a.check+'-'+'-'.join(map(str,a.scan))+'.csv')
        assert not name.exists();table(name,q)
        for r in q:print('CHECK41',r['model'],r['scan'],r['input_keys'],r['mae_xyz_mm'],r['seconds'],flush=True)
