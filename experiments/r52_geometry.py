"""DTU same-seed 23 measurement. No geometry modification, no fit or selection.
r46_fifteen_eval uses 'K5' as its internal metre-space reader slot. The
report tag and the verified input digest identify the actual evaluated mesh.
"""
import gc,time,sys,math
from pathlib import Path
from unittest.mock import patch
from r52_seal import *
BASE=O/'geometry'
PROG=sha(Path(__file__))
GROUPS=('native','matched','repeat','factor')
def group(tag):
    if tag in F.TAGS+['D7','D0','D3']:return 'factor'
    if tag.startswith('K5-r'):return 'repeat'
    if tag in ('K5','K5Center'):return 'native'
    return 'matched'
def cases(name):
    assert name in GROUPS
    dtu=gate()[0]['dtu']
    return [(n,t) for n in ALL for t in sorted(dtu[str(n)]['meshes']) if group(t)==name]
def old(H,n,tag,h):
    if group(tag)!='factor' or n in F.FIVE or n in SIX and tag=='D0':return None
    stage='48B' if tag in F.TAGS else '49C'
    subset='dev' if n in F.DEV else 'six'
    d=J/f'results/{stage}-score'/subset/tag/f'fixed23/scan{n}/K5'
    if not (d/'proof.json').exists():return None
    q=H.A.prove(d)
    req=read(d/'request.json');row=read(d/'output/metrics.json')
    p,v,seal=F.ablation(n,tag)
    assert req['seal']==seal and req['seed']==23 and req['mesh']==q['mesh']==row['inputs']['mesh']==h
    assert req['scan']==q['scan']==n and row['inputs']['seed']==23 and row['inputs']['metres_to_mm']==1000.
    if req['code']!=sha(H.A.E.HERE):return None
    assert req['truth']==H.A.E.ground(n) and abs(q['keep']-row['chamfer_mm'])<1e-10
    return q,d
def once(n,t,H):
    A=H.A;E=A.E
    src,rec=get(n,t);pin=gate()[1]
    root=BASE/t
    dst=root/f'summary/scan{n}'
    req=dict(tag=t,scan=n,gate=pin,mesh=rec,runner=PROG,reader=sha(Path(H.__file__)),metric=sha(E.HERE),seed=23,unit='m')
    if (dst/'verified.json').is_file():
        v=R.verify(dst,req);return read(dst/'row.json')
    saved=old(H,n,t,rec['sha'])
    start=time.monotonic()
    if saved is not None:
        row,d=saved;origin='verified prior'
    else:
        meta=dict(scan=n,mesh=rec['sha'])
        A.route(root,{n:(meta,src.parent)},pin)
        def pick(i,h):
            assert n==i and h==pin
            return meta,src.parent
        def mesh(i,h,arm):
            assert i==n and h==pin and arm=='K5'
            return match(src,meta['mesh'])
        with patch.object(E,'prediction',pick),patch.object(E,'query',mesh):
            row=H.measured(root,n,pin)
        d=root/f'fixed23/scan{n}/K5';origin='fresh'
    q=read(d/'output/metrics.json')
    assert row['scan']==n and row['mesh']==rec['sha']==q['inputs']['mesh'] and q['inputs']['seed']==23
    assert row['trace_sha']==sha(d/'output/dtueval-trace.json')
    assert all(math.isfinite(row[k]) for k in ('keep','d2s_keep','s2d_keep','F1','F5','cap20'))
    assert 0<=row['F1']<=row['F5']<=100
    result=dict(tag=t,provenance=origin,proof=str(d.relative_to(J)),proof_sha=sha(d/'proof.json'),
        **{k:v for k,v in row.items() if k not in ('arm','source')})
    R.put(dst/'row.json',result)
    R.seal(dst,req,[dst/'row.json'],wall_s=time.monotonic()-start)
    print('G52',n,t,origin,*[round(row[k],7) for k in ('keep','F1','cap20')],flush=True)
    return result
def run(name,part,total):
    import r48_eval as H
    assert 1<=total<=3 and 0<=part<total
    todo=cases(name)[part::total];assert todo
    p=BASE/'index'/f'{name}-{part}-{total}'
    req=dict(group=name,part=part,total=total,tasks=[list(x) for x in todo],gate=gate()[1],code=PROG)
    R.put(p/'input.json',req)
    for n,t in todo:
        once(n,t,H);gc.collect()
    files=[p/'input.json']
    R.seal(p,req,files,proofs=[sha(BASE/t/f'summary/scan{n}/verified.json') for n,t in todo])
    print('GEOMETRY52_DONE',name,part,total,len(todo),flush=True)
def combine():
    rows=[];proofs=[]
    for name in GROUPS:
        for n,t in cases(name):
            d=BASE/t/f'summary/scan{n}'
            v=R.verify(d);x=read(d/'row.json');assert v['request']['gate']==gate()[1] and x['mesh']==gate()[0]['dtu'][str(n)]['meshes'][t]['sha']
            match(J/x['proof']/'proof.json',x['proof_sha'])
            rows.append(dict(x,offline_wall=v['wall_s']));proofs.append(sha(d/'verified.json'))
    assert len(rows)==247 and len(set((r['tag'],r['scan']) for r in rows))==247
    p=PAPER/'geometry'
    R.table(p/'all.csv',rows);R.put(p/'all.json',rows)
    R.seal(p,dict(gate=gate()[1],program=PROG,proofs=proofs),[p/'all.csv',p/'all.json'])
    print('GEOMETRY52',len(rows),sum(x['provenance']=='fresh' for x in rows),sha(p/'verified.json'),flush=True)
def original():
    # Independent unmodified reference script with fixed default_rng and worker cap, no GPU patches.
    from experiments import r46_fifteen_eval as E,matcha_mesh as M
    from experiments.r32_sources import folder
    import resource
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    n=24;mesh,m=get(n,'K5')
    d=O/'reference24';f=folder('R2')/'src/dtu-eval/eval.py'
    req=dict(scan=n,mesh=m,gate=gate()[1],seed=23,script=sha(f),wrapper=sha(Path(M.__file__)),workers=2)
    R.put(d/'request.json',req)
    assert req['script']==M.EVALUATOR
    limit=64*1024**3
    soft,hard=resource.getrlimit(resource.RLIMIT_AS)
    if soft<0 or soft>limit:resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
    v=M.evaluate(mesh,E.dataset(n),f,n,d/'official',2,seed=23)
    assert v['inputs']['mesh']==m['sha']
    path=d/'official/metrics.json'
    R.seal(d,req,[d/'request.json',path],rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('REFERENCE52',*[v[k] for k in ('chamfer_mm','accuracy_mm','completeness_mm')],sha(path),flush=True)
def compare():
    d=O/'reference24';f=BASE/'K5/summary/scan24'
    assert R.verify(d)['request']['gate']==R.verify(f)['request']['gate']==gate()[1]
    row=read(f/'row.json')
    a=read(d/'official/metrics.json');b=read(J/row['proof']/'output/metrics.json')
    assert a['inputs']==b['inputs'] and a['inputs']['mesh']==row['mesh']
    diff={k:abs(b[k]-a[k]) for k in a if k!='inputs'}
    R.put(d/'comparison.json',dict(official=a,accelerated=b,absolute=diff))
    print('DIFF52',diff,flush=True)
    assert max(diff.values())<1.e-8,diff
if __name__=='__main__':
    gate()
    if sys.argv[1]=='combine':combine()
    elif sys.argv[1]=='original':original()
    elif sys.argv[1]=='compare':compare()
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
