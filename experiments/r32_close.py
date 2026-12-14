"""Round 32 archive: independent checks, split-aware metrics, failure and recovery trail.
Only pinned scores and signed stage manifests count. Missing legacy meshes remain exceptions.
"""
from .r32_sources import *
from .r32_transfer import STAGES
import argparse,json,csv,tarfile,io as bio
from collections import defaultdict,Counter
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor

JOB='resume1494311'
FAILED={k:1 for k in '32Datargb 32C1 32C4 32C5Add 32E1 32G1DTU 32G1rDTU 32G2ResCheck'.split()}
FAILED.update({k:71 for k in ('32C1Full 32C1Box 32C4Full 32C4Box 32C5AddEval 32C5FullAdd '
    '32C5FullAddEval 32C5BoxAdd 32C5BoxAddEval 32E1Full 32E1Box 32G2Eval 32G2Check').split()})
FAILED['32G2']=139
PROOF='32G2Integrity 32G2Repeat 32G2ResEval 32G2Audit 32DSeal 32HMasks 32G3 32G3T 32CheckDev 32RestoreReproT 32RestoreRepro 32CacheReleaseD 32CacheReleaseT 32ReceiptTest'.split()
FINAL='32HdevDTU 32HgridDTU 32HownDTU'.split()
FOCUS='32FTwinCheck 32FTwinTCheck 32G1Check 32G1FullCheck 32G1BoxCheck 32G2Audit 32DCheck 32G3 32G3T'.split()
def rows(path):
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def closed(p):return int(p.read_text().strip())==0
def group(rows,keys):
    o=defaultdict(list)
    for r in rows:o[tuple(r[k] for k in keys)].append(r)
    return sorted(o.items())
def average(records,field):
    x=[float(r[field]) for r in records]
    assert x and np.isfinite(x).all()
    return float(np.mean(x))
def digest(b):return hashlib.sha256(b).hexdigest()
def bundle(version,pre=False):
    r=home();dest=r/(('check-' if pre else 'closure-')+'v'+str(version));dest.mkdir(exist_ok=False)
    rc={f.stem:int(f.read_text()) for f in (r/'meta').glob('32*.rc') if not f.stem.startswith('32Close')}
    actual={k:v for k,v in rc.items() if v}
    assert actual==FAILED,(set(actual.items())^set(FAILED.items()))
    for s in PROOF+([] if pre else FINAL):
        if pre and s=='32CacheReleaseD':continue
        assert rc.get(s)==0,(s,rc.get(s))
    index=defaultdict(dict);D=defaultdict(list);required={};owners={};missing=[];versions=defaultdict(set)
    def include(p,h):
        p=scoped(p)
        if p in required:assert required[p]==h,p
        required[p]=h
    def add(t,s,x):D[t].append(dict(stage_name=s,**x))
    for p in sorted(r.glob('source/*/source-commit.txt')):
        name=p.read_text().strip()
        if len(name)!=40:continue
        for f in (p.parent/'experiments').glob('r32*.py'):
            versions[io.sha(f)].add(name)
    for p in sorted(r.glob('32*/scan*/sealed.json')):
        s=p.parent.parent.name
        if s=='32C1' or (pre and s in FINAL):continue
        assert rc.get(s)==0 or s=='32G2',(s,rc.get(s))
        q=io.read(p);n=int(p.parent.name[4:])
        assert n in SPLIT and q['stage']==s and q['scan']==n
        assert q['code'] in versions,(s,n,q['code'])
        index[s][str(n)]=io.sha(p)
        for path,h in q['files'].items():
            f=p.parent/path
            assert p.parent in scoped(f).parents
            include(f,h)
            if path.endswith('/done.json'):
                a=io.read(f);u=a['identity'];arm=f.parent.name
                assert u['scan']==n and u['arm']==arm,(s,n,arm,u)
                assert int(io.read(f.parent/'progress.json')['step'])==int(u['steps'])
                for name,h0 in a['files'].items():include(f.parent/name,h0)
                add('training',s,dict(scan=n,arm=arm,seconds=a['seconds'],steps=u['steps'],code=u['code'],state=a['files']['state.npz'],seal=h))
        for k,z in q.get('states',{}).items():
            if isinstance(z,dict) and isinstance(z.get('mesh'),dict):
                m=z['mesh'];include(Path(m['path']),m['sha'])
        add('stages',s,dict(scan=n,code=q['code'],seal=index[s][str(n)],files=len(q['files']),seconds=q.get('seconds'),peak=q.get('peak'),rc=rc[s]))
        if s in ('32FTwin','32FTwinT'):
            models=q['models'];assert len(models)==2
            for k,z in models.items():
                m=Path(z['path']);mdl=m.parents[2]/'models'/k
                assert z['steps']==7000
                assert z['cameras']==models['native']['cameras'] and z['charts']==models['native']['charts']
                old=k=='shared_native' and n in DEV and not m.is_file()
                if not old:
                    include(m,z['sha']);include(mdl/'point_cloud/iteration_7000/point_cloud.ply',z['ckpt']);include(mdl/'cfg_args',z['config'])
                else:missing.append(str(m))
                add('official',s,dict(scan=n,variant=k,steps=z['steps'],initial=z['initial'],final=z['count'],charts=z['charts'],
                    cameras=z['cameras'],mesh=z['sha'],weights=z['ckpt'],upstream_available=int(not old)))
    for s,src in index.items():
        ns=set(map(int,src))
        expected=set(SPLIT) if s in ('32A0','32A2Check') else {65,83} if s=='32G2Repeat' else set(DEV) if ns<=set(DEV) else set(TRANSFER)
        assert ns==expected,(s,ns,expected)
        for n,h in src.items():
            k=int(n);d=r/s/f'scan{n}';q=io.read(d/'sealed.json')
            if s in ['32A2','32DInput']:assert q['image_input']=='matcha_internal'
            if 'source' in q and isinstance(q.get('inputs'),str) and q['inputs'] in index and isinstance(q['source'],str):
                assert q['source']==index[q['inputs']][n],(s,n,q['inputs'])
            if s in ('32G1','32G1Full','32G1Box','32G2','32G2Repeat'):
                assert q['digest']==index[q['src']][n]
                if s=='32G2Repeat':
                    a=io.read(r/'32G2'/d.name/'sealed.json')
                    assert q['states'].keys()==a['states'].keys()
                    for tag in q['states']:
                        for f in ('digest',):assert q['states'][tag][f]==a['states'][tag][f]
                        assert q['states'][tag]['mesh']['sha']==a['states'][tag]['mesh']['sha']
            if s.endswith('DTU'):
                assert q['lock']==index[q['inputs']],s
                seed=47 if s=='32DSeedDTU' else 23;assert int(q['seed'])==seed
                a=rows(d/'formal.csv');assert [u['arm'] for u in a]==q['arms']
                assert len({u['canonical'] for u in a})==int(q['runs'])
                for u in a:
                    m=q['bank'][u['arm']];v=d/u['canonical'];out=v/'output'
                    if Path(m['path']).exists():include(Path(m['path']),m['sha'])
                    else:assert str(m['path']) in missing,(s,n,m)
                    assert u['mesh']==m['sha'] and int(u['seed'])==seed and int(u['scan'])==k
                    assert closed(v/'score.rc')
                    include(v/'verified.json',u['verified']);rec=io.read(v/'verified.json')['row']
                    include(out/'dtueval-trace.json',rec['trace_sha']);t=io.read(out/'dtueval-trace.json')
                    include(out/'metrics.json',t['metrics_sha256']);o=io.read(out/'metrics.json')
                    assert o['inputs']==t['inputs'] and o['inputs']['mesh']==u['mesh']==rec['mesh']
                    assert o['inputs']['scan']==k and o['inputs']['seed']==seed
                    assert abs(float(u['keep'])-float(o['chamfer_mm']))<1.e-8
                    for key in ('keep','mean','cap20','F1','F5','d2s_keep','s2d_keep'):assert abs(float(u[key])-float(rec[key]))<1.e-8
                    add('formal',s,u)
            if s in FOCUS:
                for f in ('support','targets','sources','cause'):
                    if (d/(f+'.csv')).exists():
                        for v in rows(d/(f+'.csv')):add(f,s,v)
            for f in ('pair','rgb','area'):
                if (d/(f+'.csv')).exists():
                    for v in rows(d/(f+'.csv')):
                        if f=='pair' and not {'L','arm','part','kind'}<=v.keys():continue
                        if f=='rgb' and not {'arm','view','psnr_db'}<=v.keys():continue
                        add(f,s,v)
    x=io.read(r/'32DSeal/frozen.json')
    assert all(x['stages'][st]==index[st] for st in STAGES)
    assert x['table']==io.sha(r/'32DSeal/inventory.csv')
    print('INDEX',len(index),len(D['stages']),len(D['training']),len(D['formal']),len(required),len(missing),flush=True)
    def verify(item):
        f,h=item
        if io.sha(f)!=h:raise ValueError(str(f))
        return dict(file=str(f),bytes=f.stat().st_size,sha256=h)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,v0 in enumerate(pool.map(verify,required.items()),1):
            D['verified'].append(v0)
            if i%2000==0:print('VERIFIED',i,len(required),flush=True)
    for (s,k),a in group(D['formal'],('stage_name','arm')):
        n=len(index[s]);assert len(a)==n and len({x['scan'] for x in a})==n
        add('surface',s,dict(arm=k,scenes=n,**{f:average(a,f) for f in ('keep','mean','cap20','F1','F5','d2s_keep','s2d_keep')}))
    for (s,k),a in group([x for x in D['pair'] if x['kind']=='median' and x['part']=='all'],('stage_name','arm')):
        if not all(b in a[0] for b in ('L','L20','L5')):continue
        add('depth',s,dict(arm=k,scenes=len(a),**{f:average(a,f) for f in ('L','L20','L5')}))
    for (s,k),a in group([x for x in D['support'] if x['kind']=='visible' and x['part']=='on'],('stage_name','arm')):
        add('exposure',s,dict(arm=k,scenes=len(a),**{f:sum(int(v[f]) for v in a) for f in ('m','cost','save','sharp')}))
    for k,a in D.items():
        names=list(dict.fromkeys(key for row in a for key in row))
        with (dest/(k+'.csv')).open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=names);w.writeheader();w.writerows(a)
    tables={k:io.sha(dest/(k+'.csv')) for k in D}
    ledger=r/JOB/'recovery';count=0;total=0
    for f in ledger.glob('*.done'):
        v0=io.read(f);p=f.with_suffix('.json');assert io.sha(p)==v0['ledger']
        record=io.read(p)
        assert all(not (Path(record['output'])/j).exists() for j in record['sha'])
        assert len(record['sha'])==3
        total+=v0['released'];count+=1
    report=dict(preliminary=pre,root=str(r),stage_count=len(index),receipts=len(rc),counts={k:len(a) for k,a in D.items()},
        unique_official_evals=len({(a['stage_name'],a['scan'],a['canonical']) for a in D['formal']}),
        source_exceptions=missing,failed_attempts=actual,rc=rc,sha=io.sha(Path(__file__)),tables=tables,
        index=index,utc=datetime.now(timezone.utc).isoformat(),dev=DEV,transfer=TRANSFER,video_experiments=0,
        bytes_checked=sum(x['bytes'] for x in D['verified']),reclaimed_bytes=total,reclaimed_entries=count)
    io.put(dest/'verified.json',report);print('VERIFIED_TOTAL',len(index),report['counts'],report['unique_official_evals'],total,flush=True)
    if pre:return
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round32-verified-v{version}.tar.gz'
    assert not f.exists()
    listing={}
    for k in [*index,'32C1','32FNative','32DSeal','logs','meta',JOB,'audit','inbox',dest.name]:
        for p in (r/k).rglob('*'):
            if p.is_symlink() or not p.is_file():continue
            if p.suffix in ('.csv','.json','.log','.jsonl','.rc','.sh','.py','.txt','.md','.done','.tsv','.sha256','.pid','.yaml','.yml') or p.name=='cfg_args':
                listing[p.relative_to(r).as_posix()]=p
    for p in r.glob('run*.sh'):listing[p.name]=p
    for p in r.glob('source/*/source-commit.txt'):listing[p.relative_to(r).as_posix()]=p
    for p in Path(__file__).resolve().parent.glob('*.py'):listing['exact-code/experiments/'+p.name]=p
    for p in Path(__file__).resolve().parents[1].joinpath('e1').glob('*.py'):listing['exact-code/e1/'+p.name]=p
    for p in (r/JOB).glob('refdev/data/dtu_mesh_eval/**/*.json'):listing[p.relative_to(r).as_posix()]=p
    hashes={}
    with tarfile.open(f,'x:gz',compresslevel=4) as z:
        for name,p in sorted(listing.items()):
            assert r in scoped(p).parents and '..' not in Path(name).parts
            raw=p.read_bytes();hashes[name]=digest(raw)
            desc=tarfile.TarInfo(name);desc.size=len(raw);z.addfile(desc,bio.BytesIO(raw))
        raw=json.dumps(hashes,sort_keys=True).encode()
        desc=tarfile.TarInfo('manifest.json');desc.size=len(raw);z.addfile(desc,bio.BytesIO(raw))
    verified={}
    with tarfile.open(f,'r|gz') as z:
        for member in z:
            b=z.extractfile(member).read()
            if member.name=='manifest.json':assert json.loads(b)==hashes
            else:verified[member.name]=digest(b)
    assert verified==hashes
    for k,h in tables.items():assert verified[dest.name+'/'+k+'.csv']==h
    sig=io.sha(f);f.with_suffix('.gz.sha256').write_text(sig+'  '+str(f.relative_to(r))+'\n')
    print('ARCHIVE',len(hashes),f.stat().st_size,sig,str(f),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--version',type=int,required=True);a.add_argument('--pre',action='store_true')
    o=a.parse_args();bundle(o.version,o.pre)
