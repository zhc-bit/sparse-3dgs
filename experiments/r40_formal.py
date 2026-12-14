"""R40E. Frozen common-grid DTU evaluation. Keep the source mesh, metric ledger and a verified replay recipe.
Only the three deterministic DTU visualisation intermediates are released after a trace/score check.
"""
from .r40_state import *
from . import r34_formal as history, r34_cache as safe, r7_mesh
from .r34_formal import dataset,DS,verify,ev,audit,Engine,patch
from .r32_fit import grid
import sys, subprocess
def home():return folder('R40')
def score(n,m,path,seed):
    a=argparse.Namespace(scan=n,mesh=scoped(m),dataset=dataset(n),out=scoped(path),workers=2,seed=seed,
        reference=None,validated_by=folder('R10')/'evalcheck/25da7d0/scan24',
        eval_script=folder('R2')/'src/dtu-eval/eval.py')
    assert home() in a.out.parents and a.mesh!=a.out and a.dataset not in a.out.parents
    with ev.stability.writer(a.out):ev.score(a)
def check(n,k,mesh,d,seed):
    a=d/k;a.mkdir(exist_ok=True,parents=True);p=a/'output'
    m=io.verified(scoped(mesh['path']),mesh['sha']);t=time.monotonic()
    if (a/'trace.json').exists():
        g=io.read(a/'trace.json');assert g['mesh']==mesh and g['seed']==seed
    if not (a/'score.rc').exists():
        cmd=[sys.executable,'-B','-u','-m','experiments.r40_formal','--one','--scan',str(n),
             '--mesh',str(m),'--out',str(p),'--seed',str(seed)]
        io.put(a/'trace.json',dict(command=cmd,mesh=mesh,seed=seed))
        with (a/'score.log').open('ab') as log:job=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        (a/'score.rc').write_text(str(job.returncode)+'\n')
    if int((a/'score.rc').read_text())!=0:
        print((a/'score.log').read_text()[-1300:],flush=True);raise RuntimeError(a)
    if not (a/'verified.json').exists():
        with patch.object(audit,'folder',lambda key:DS(n) if key=='R3' else folder(key)):
            audit.risk(n,k,p,a,Engine('cuda',a))
    return verify(n,k,mesh,d,seed)
def compact40(d,k,seed):
    assert home() in d.parents and d.parent.name.startswith('40') and k.replace('_','').isalnum()
    p=d/k/'output';root=home()/'recovery'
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
            sample=proof,restore='python -B -m experiments.r40_formal --restore '+name)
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
def restore40(name):
    assert len(name)==64 and all(i in '0123456789abcdef' for i in name)
    root=home()/'recovery';q=safe.load(root/(name+'.json'))
    assert safe.key(q['output'])==name
    dest=root/('replay-'+name);dest.mkdir()
    score(q['scan'],q['mesh'],dest,q['seed'])
    assert safe.sha(dest/'metrics.json')==q['metrics']
    v=safe.load(dest/'dtueval-trace.json')
    for k,h in q['fingerprints'].items():assert v[k]==h
    for k,h in q['sha'].items():assert safe.sha(dest/k)==h
    print('EXACT',name,flush=True)
def evaluate40(n,stage,src,keys,lock,seed):
    if saved40(n,stage,lock,keys):return
    precise();torch.cuda.reset_peak_memory_stats()
    d=out40(n,stage);files={};rows=[];bank={};t=time.monotonic();freed=0
    for k in keys:
        assert k.isalnum();start=time.monotonic()
        w=get40(n,src,k);mesh=d/(k+'.ply');stamp=d/(k+'-grid.json')
        if stamp.exists():
            m=io.read(stamp);assert m['lock']==lock
            meta=m['mesh'];io.verified(mesh,meta['sha'])
        else:
            meta=r7_mesh.write_mesh(mesh,grid(w,w['z']))
            io.put(stamp,dict(lock=lock,mesh=meta))
        files[stamp.name]=io.sha(stamp);files[mesh.name]=meta['sha']
        bank[k]=meta;r=check(n,k,meta,d,seed)
        for suffix in ['verified.json','score.rc','score.log','trace.json','output/metrics.json','output/dtueval-trace.json']:
            files[k+'/'+suffix]=io.sha(d/k/suffix)
        name,count=compact40(d,k,seed);freed+=count
        x={b:r[b] for b in 'keep mean cap20 cap50 F1 F2 F5 F10 d2s_keep s2d_keep d2s_mean s2d_mean d2s_bad s2d_bad'.split()}
        rows.append(dict(scan=n,arm=k,mesh=meta['sha'],seed=seed,verified=files[k+'/verified.json'],ledger=name,
            released=count,seconds=time.monotonic()-start,**x))
        table(d/'formal.csv',rows)
        print('DTU40',n,k,*[round(x[b],6) for b in ('keep','mean','cap20','F1','F5')],count,round(time.monotonic()-start,1),flush=True)
    finish40(n,stage,d,files,__file__,t,src=src,lock=lock,arms=keys,bank=bank,seed=seed,released=freed,type='grid')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=SPLIT)
    p.add_argument('--src');p.add_argument('--out');p.add_argument('--restore')
    p.add_argument('--one',action='store_true');p.add_argument('--mesh');p.add_argument('--seed',type=int,default=23)
    a=p.parse_args();assert a.seed==23
    if a.restore:restore40(a.restore)
    elif a.one:
        assert len(a.scan)==1;score(a.scan[0],a.mesh,a.out,a.seed)
    else:
        ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
        keys=receipt40(ns[0],a.src)[1]['arms'];lock=freeze40([a.src],ns)
        for n in a.scan:evaluate40(n,a.out,a.src,keys,lock,a.seed)
