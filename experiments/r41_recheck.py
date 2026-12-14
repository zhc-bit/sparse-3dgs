"""Evaluate the delivered models via the public one-file renderer and exported mesh.
The deployment camera archive is intentionally not replaced with a benchmark template.
"""
from .r41_state import *
from .r41_formal import home,safe,score,check
from .r34_fov import target,ready,bank34,measure,msha
from . import r34_points as pts
def compact41(d,k,seed):
    assert home() in d.parents and d.parent.name.startswith('41') and k.replace('_','').isalnum()
    p=d/k/'output';root=home()/'handoff'/'recovery'
    root.mkdir(exist_ok=True)
    assert safe.scope(p)==p and safe.scope(root)==root
    name=safe.key(p);ledger=root/(name+'.json');done=root/(name+'.done')
    if done.exists():
        assert safe.load(done)['ledger']==safe.sha(ledger)
        return name,safe.load(done)['released']
    val=folder('R10')/'evalcheck/25da7d0/scan24/validation.json'
    v=safe.load(val);assert v['exact'] is True
    meta=safe.check(p,p.parent/'verified.json',v['adapter'],safe.sha(val))
    assert meta['seed']==seed
    n=meta['scan'];fs=safe.names(n)
    assert fs==['mesh-in-dtu-mm.ply',f'vis_{n:03d}_d2s.ply',f'vis_{n:03d}_s2d.ply']
    proof='32RestoreReproT' if n in TRANSFER else '32RestoreRepro'
    assert safe.plain(safe.PREV/f'meta/{proof}.rc').read_text().strip()=='0'
    assert safe.plain(safe.PREV/f'logs/{proof}.log').read_text().rstrip().endswith('EXACT')
    paths=[p/x for x in fs]
    if ledger.exists():
        q=safe.load(ledger)
        assert all(q[t]==y for t,y in meta.items())
    else:
        q=dict(**meta,sha={x.name:safe.sha(x) for x in paths},stat={x.name:safe.signature(x) for x in paths},
            sample=proof,restore='python -B -m experiments.r41_recheck --restore '+name)
        safe.log(ledger,q)
    assert safe.load(ledger)==q
    for x in paths:
        if x.exists():
            assert safe.scope(x)==x and x.parent==p and safe.signature(x)==q['stat'][x.name]
            assert safe.sha(x)==q['sha'][x.name]
    for x in paths:
        if x.exists():
            assert safe.scope(x)==x and x.parent==p and safe.signature(x)==q['stat'][x.name]
            x.unlink()
    assert all(not x.exists() for x in paths)
    released=sum(y[2] for y in q['stat'].values())
    safe.log(done,dict(ledger=safe.sha(ledger),released=released,finished=time.time()))
    return name,released
def restore41(name):
    assert len(name)==64 and all(i in '0123456789abcdef' for i in name)
    root=home()/'handoff'/'recovery';q=safe.load(root/(name+'.json'))
    assert safe.key(q['output'])==name
    dest=root/('replay-'+name);dest.mkdir()
    score(q['scan'],q['mesh'],dest,q['seed'])
    assert safe.sha(dest/'metrics.json')==q['metrics']
    v=safe.load(dest/'dtueval-trace.json')
    for k,h in q['fingerprints'].items():assert v[k]==h
    for k,h in q['sha'].items():assert safe.sha(dest/k)==h
    print('EXACT',name,flush=True)

@torch.no_grad()
def eval_export(n,ns,tag):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    home0=home()/'handoff';a=home0/'exports'/f'scan{n}';d=scoped(home0/tag/f'scan{n}')
    d.mkdir(exist_ok=True,parents=True)
    seal=d/'verified.json'
    lock={k:io.sha(a/k/'complete.json') for k in ['K','N']}
    if seal.exists():
        u=io.read(seal);assert u['lock']==lock and u['code']==io.sha(Path(__file__))
        for t,h in u['files'].items():io.verified(d/t,h)
        return
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,ns,root)
    files={};rows=[];shots=[];traces=[]
    for key in ['K','N']:
        folder0=a/key;q=io.read(folder0/'complete.json')
        assert q['name']==f'scan{n}' and q['mode']==key
        for rel,h in q['files'].items():io.verified(scoped(folder0/rel),h)
        assert receipt39(n,root39(n,key+'E'))[1]['proof']==proof
        obj=pts.cuda(pts.read(folder0/'field.npz'))
        with np.load(folder0/'median.npz',allow_pickle=False) as ref:
            for i in range(3):
                with np.load(folder0/f'camera{i}.npz',allow_pickle=False) as cam:
                    assert np.array_equal(ref['K'][i],cam['K']) and np.array_equal(ref['E'][i],cam['w2c'])
                    h,w=map(int,cam['hw']);t=pts.rays(obj,cam['K'],cam['w2c'],h,w)
                    assert np.array_equal(arr(t['z']),ref['z'][i])
        for v,k,e,im,y,sets in bank:
            t0=time.monotonic()
            r=pts.rays(obj,k,e,1200,1600)
            torch.cuda.synchronize();dt=time.monotonic()-t0
            traces.append(dict(scan=n,arm=key,camera=v,median=msha(r['z']),rgb=msha(r['rgb']),alpha=msha(r['alpha'])))
            for f in measure(n,key,v,dt,r['rgb'],r['z'],r['alpha'],im,y,sets):
                f.update(miss_rate=f['miss']/f['n'],good_rate=f['within5']/f['n'])
                shots.append(f)
        table(d/'views.csv',shots);table(d/'traces.csv',traces)
        print('SENSOR41',n,key,len(traces),flush=True)
        mesh=q['mesh']
        assert mesh['path']==str(folder0/'surface.ply') and q['files']['surface.ply']==mesh['sha']
        v=check(n,key,mesh,d,23);ledger,freed=compact41(d,key,23)
        for suffix in ['verified.json','score.rc','score.log','trace.json','output/metrics.json','output/dtueval-trace.json']:
            files[key+'/'+suffix]=io.sha(d/key/suffix)
        fields={b:v[b] for b in 'keep mean cap20 F1 F5 d2s_keep s2d_keep'.split()}
        u=[f for f in shots if f['part']=='fg' and f['arm']==key];assert len(u)==25
        fields.update({b:float(np.mean([f[b] for f in u])) for b in 'L5 L200 psnr ssim miss_rate good_rate'.split()})
        rows.append(dict(scan=n,arm=key,mesh=mesh['sha'],seed=23,ledger=ledger,released=freed,**fields))
        print('DTU41DELIVERY',n,key,fields['keep'],fields['L5'],fields['psnr'],flush=True)
        table(d/'formal.csv',rows)
    for item in ['formal.csv','views.csv','traces.csv']:files[item]=io.sha(d/item)
    assert len(rows)==2 and len(shots)==100 and len(traces)==50
    io.put(seal,dict(scan=n,manifest=hh,lock=lock,files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-start))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=SPLIT);p.add_argument('--out');p.add_argument('--restore')
    a=p.parse_args()
    if a.restore:restore41(a.restore)
    else:
        assert a.out in ['41Delivery','41DeliveryT']
        ns=TRANSFER if a.out.endswith('T') else DEV
        assert set(a.scan)<=set(ns)
        torch.set_num_threads(2);cv2.setNumThreads(1)
        for n in a.scan:eval_export(n,ns,a.out)
