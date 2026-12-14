"""Compact verified DTU renderer scratch. Source meshes, measurements, checkpoints and scores are read-only.
Retain a hash ledger with the exact replay recipe. Never follow a link to a candidate.
"""
import os,json,hashlib,sys,functools,time,argparse,subprocess,stat
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
HERE=ROOT/'sparse-round32/job-13132146'
WORK=HERE/'resume1494311'
STORE=WORK/'recovery'
TRANS=(55,63,65,69,83,97)
DEV=(24,37,40,106)
ROUNDS={10:1221425,11:1221425,12:1221425,15:1391420,16:1391420,18:1391420,27:13132146,28:13132146,29:13132146,30:13132146,31:13132146,32:13132146}
def scope(p):
    p=Path(p)
    r=p.resolve(strict=True)
    assert ROOT in r.parents
    return r
def plain(p):
    p=Path(p)
    assert scope(p)==p and not p.is_symlink() and p.is_file()
    return p
def sha(p):
    h=hashlib.sha256()
    with scope(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(scope(p).read_text())
def log(p,q):
    with p.open('x') as f:
        json.dump(q,f,sort_keys=True,indent=1);f.write('\n');f.flush();os.fsync(f.fileno())
def signature(p):
    st=plain(p).stat()
    assert stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size>0
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
def setup():
    assert __debug__ and Path(os.environ['R32'])==HERE and scope(HERE)==HERE and scope(WORK)==WORK
    STORE.mkdir(exist_ok=True);assert scope(STORE)==STORE
    for x in ('R2','R3','R10'):scope(os.environ[x])
    val=Path(os.environ['R10'])/'evalcheck/25da7d0/scan24/validation.json'
    q=load(val);assert q['exact'] is True
    return q['adapter'],sha(val)
@functools.lru_cache(80)
def source(p,h):
    st=scope(p).stat()
    assert sha(p)==h
    return st.st_size
def locate(k):
    r=ROOT/f'sparse-round{k}/job-{ROUNDS[k]}'
    assert scope(r)==r
    if k==32:
        for s in sorted(r.glob('32*DTU')):
            if not s.is_dir() or s.is_symlink():continue
            rc=r/f'meta/{s.name}.rc'
            if rc.exists() and plain(rc).read_text().strip()=='0':
                for p in sorted(s.glob('scan*/*/output')):
                    if (p.parent.parent/'sealed.json').is_file():yield p,p.parent/'verified.json'
    else:
        for p in sorted(r.glob('*/dtu/*/scan*/output')):
            t=p.parents[3];a=p.parents[1].name;n=p.parent.name
            yield p,t/'uncut'/a/n/'verified.json'
def names(n):return ['mesh-in-dtu-mm.ply',f'vis_{n:03d}_d2s.ply',f'vis_{n:03d}_s2d.ply']
def check(p,v,adapter,vh):
    assert p.name=='output' and scope(p)==p
    parent=p.parent;rc=plain(parent/'score.rc');assert rc.read_text().strip()=='0'
    t=load(p/'dtueval-trace.json');inputs=t['inputs'];n=inputs['scan']
    assert n in DEV+TRANS and t['mode']=='r10_prioritized_gpu'
    assert t['adapter']==adapter and t.get('validation_source')==vh
    assert sha(p/'metrics.json')==t['metrics_sha256'] and load(p/'metrics.json')['inputs']==inputs
    row=load(v)['row'];assert row['mesh']==inputs['mesh'] and row['scan']==n
    assert row['trace_sha']==sha(p/'dtueval-trace.json')
    assert abs(float(row['keep'])-float(load(p/'metrics.json')['chamfer_mm']))<1.e-9
    if (parent/'trace.json').exists():
        ref=load(parent/'trace.json')['mesh']
        mesh=Path(ref['path']);assert ref['sha']==inputs['mesh']
    else:
        h,x=plain(parent/'mesh.sha256').read_text().strip().split(maxsplit=1)
        assert h==inputs['mesh'];mesh=Path(x)
    mesh=scope(mesh)
    assert mesh.suffix=='.ply' and mesh.name not in names(n) and p not in mesh.parents
    source(mesh,inputs['mesh'])
    directory=Path(os.environ['R2'])/'eval-dtu' if n in TRANS else Path(os.environ['R3'])/'data/dtu_mesh_eval'
    assert set(inputs['truth'])=={f'ObsMask{n}_10.mat',f'Plane{n}.mat',f'stl{n:03d}_total.ply'}
    for key,h in inputs['truth'].items():source(directory/('ObsMask' if key.endswith('.mat') else 'Points/stl')/key,h)
    source(Path(os.environ['R2'])/'src/dtu-eval/eval.py',inputs['evaluator'])
    return dict(output=str(p),verified=str(v),mesh=str(mesh),seed=inputs['seed'],scan=n,
        identity=inputs,validation=vh,metrics=t['metrics_sha256'],trace=row['trace_sha'],
        fingerprints={q:t[q] for q in ['data_down','dist_d2s','dist_s2d']},program=sha(__file__))
def key(p):return hashlib.sha256(str(p).encode()).hexdigest()
def restore(k):
    assert len(k)==64 and all(v in '0123456789abcdef' for v in k)
    ledger=load(STORE/(k+'.json'));p=Path(ledger['output']);assert key(p)==k
    meta=check(p,Path(ledger['verified']),*setup())
    assert all(ledger[x]==v for x,v in meta.items() if x!='program')
    dest=STORE/('replay-'+k);dest.mkdir()
    cmd=[sys.executable,'-B','-u','-m','experiments.r32_formal','--one','--scan',str(meta['scan']),
        '--mesh',meta['mesh'],'--out',str(dest),'--seed',str(meta['seed'])]
    subprocess.run(cmd,check=True)
    assert sha(dest/'metrics.json')==ledger['metrics']
    t=load(dest/'dtueval-trace.json')
    assert all(t[x]==v for x,v in ledger['fingerprints'].items())
    for name in names(meta['scan']):
        assert sha(dest/name)==ledger['sha'][name]
    print('RESTORED',k,dest,flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--rounds',type=int,nargs='+',choices=ROUNDS)
    ap.add_argument('--action',choices=['audit','compact'],default='audit')
    ap.add_argument('--restore')
    ap.add_argument('--part',choices=['dev','transfer','both'],default='both')
    ap.add_argument('--limit',type=int,default=0)
    ap.add_argument('--workers',type=int,choices=range(1,7),default=3)
    args=ap.parse_args()
    adapter,vh=setup()
    if args.restore:return restore(args.restore)
    assert args.rounds and len(set(args.rounds))==len(args.rounds)
    def compact(pair):
        p,v=pair;name=key(p);file=STORE/(name+'.json');done=STORE/(name+'.done')
        try:
            if done.exists():
                assert file.exists() and load(done)['ledger']==sha(file)
                return 'prior',0
            meta=check(p,v,adapter,vh);n=meta['scan'];fs=names(n)
            paths=[p/x for x in fs]
            shots={x.name:signature(x) for x in paths if x.exists()}
            if not shots:return 'absent',0
            size=sum(u[2] for u in shots.values())
            if args.action=='audit':return 'eligible',size
            proof='32RestoreReproT' if n in TRANS else '32RestoreRepro'
            assert plain(HERE/f'meta/{proof}.rc').read_text().strip()=='0'
            assert plain(HERE/f'logs/{proof}.log').read_text().rstrip().endswith('EXACT')
            if file.exists():
                rec=load(file);assert all(rec[k]==u for k,u in meta.items() if k!='program')
            else:
                assert set(shots)==set(fs)
                rec=dict(**meta,stat=shots,sha={x.name:sha(x) for x in paths},sample=proof,
                    restore='python -B -m experiments.r32_cache --restore '+name)
                log(file,rec)
            assert load(file)==rec
            for x in paths:
                if x.name in shots:
                    assert signature(x)==shots[x.name]==rec['stat'][x.name]
                    assert x.name in rec['sha'] and len(rec['sha'][x.name])==64
            for x in paths:
                if x.name in shots:
                    assert x.parent==p and scope(x)==x and signature(x)==rec['stat'][x.name]
                    x.unlink()
            assert all(not x.exists() for x in paths)
            log(done,dict(ledger=sha(file),released=size,finished=time.time()))
            print('CACHED',name,size,p,flush=True)
            return 'released',size
        except Exception as e:
            print('PRESERVED',p,type(e).__name__,str(e)[:170],flush=True)
            return 'preserved',0
    total=0;counts=Counter()
    for r in args.rounds:
        items=[]
        for p,v in locate(r):
            n=p.parent.name if r!=32 else p.parent.parent.name
            if not n.startswith('scan') or not n[4:].isdigit():continue
            if int(n[4:]) not in (TRANS if args.part=='transfer' else DEV if args.part=='dev' else DEV+TRANS):continue
            items.append((p,v))
        assert len(set(items))==len(items)
        if args.limit:items=items[:args.limit]
        prev=total
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i,(k,num) in enumerate(pool.map(compact,items),1):
                counts[k]+=1;total+=num
                if i%40==0:print('PROGRESS',r,i,len(items),round(total/2**30,3),dict(counts),flush=True)
        print('ROUND',r,len(items),round((total-prev)/2**30,3),dict(counts),flush=True)
    print('SUMMARY',args.action,dict(counts),total,round(total/2**30,3),flush=True)
if __name__=='__main__':main()
