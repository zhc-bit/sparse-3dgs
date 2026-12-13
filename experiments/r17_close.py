"""Round 17 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r7_mesh import scoped
STAGES=["17A","17B1","17B2","17B3","17C1","17C2","17C3","17C4","17D1","17D2R","17D3","17E","17F","17G1","17G2"]
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def close():
    r=folder("R17");out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    stages=[s for s in STAGES if s!='17D3']+['17D3build','17D3weak','17D3seal','17D3score','17seed29','gpu-observe']
    for st in stages:rc(r/f'meta/{st}.rc')
    assert int((r/'meta/17D2.rc').read_text())!=0
    bankfile=r/'6F17D3/frozen.json';bank=io.read(bankfile)
    weak=rows(r/'17D3/weak/weak.csv');assert len(weak)==36
    armlist='front longreal longtilt real request demand tilt hybrid'.split()
    groups={k:[] for k in ('stages','components','limits','selection','direct','caps','metrics','parts','validation','replay','actual','regions','formal','weak','visibility')}
    def collect(dst,stage,p):
        for x in rows(p):groups[dst].append(dict(x,phase=stage))
    for n in NS:
        name=f'scan{n}';b=bank[name]
        for stage in STAGES:
            p=r/stage/name;a=io.read(p/'sealed.json')
            assert a['scan']==n
            for f,h in a.get('files',{}).items():io.verified(p/f,h)
            groups['stages'].append(dict(scan=n,phase=stage,seconds=a.get('seconds'),code=a['code'],manifest=io.sha(p/'sealed.json')))
            if stage=='17A':
                collect('components',stage,p/'components.csv');collect('limits',stage,p/'actions.csv')
            if stage=='17B1':assert a['frames']==33
            if stage in ('17B2','17C1','17G1'):collect('selection',stage,p/'selection.csv')
            if stage in ('17B3','17C2','17C3','17C4','17D1','17G2'):
                collect('metrics',stage,p/'metrics.csv')
                if (p/'caps.csv').exists():collect('caps',stage,p/'caps.csv')
                if (p/'direct.csv').exists():collect('direct',stage,p/'direct.csv')
            if stage=='17D2R':
                collect('parts',stage,p/'parts.csv');collect('validation',stage,p/'validation.csv')
            if stage=='17D3':
                assert a['bank']==b
                for item in b.values():io.verified(scoped(item['path']),item['sha'])
                rec=io.read(p/'actual/verified.json');assert rec['bank']==io.sha(bankfile)
                for f,h in rec['files'].items():io.verified(p/'actual'/f,h)
                collect('actual',stage,p/'actual/report.csv');collect('visibility',stage,p/'actual/parts.csv')
            if stage=='17F':
                assert a['bank']==io.sha(bankfile)
                collect('replay',stage,p/'pairs.csv')
            if stage=='17E':
                assert a['cpu_error']<1.e-7
                collect('regions',stage,p/'regions.csv')
        for w in weak:
            if int(w['scan'])==n:
                assert w['mesh_sha']==b[w['arm']]['sha']
                groups['weak'].append(w)
        for seed,arms in [(23,armlist),(29,'x_pair_mix request hybrid tilt'.split())]:
            src=r/('17D3' if seed==23 else '17D3-seed29')
            for k in arms:
                loc=src/'dtu'/k/name;rc(loc/'score.rc')
                q=io.read(src/'uncut'/k/name/'verified.json')['row']
                assert q['mesh']==b[k]['sha']
                u=io.read(io.verified(loc/'output/dtueval-trace.json',q['trace_sha']))
                assert int(u['inputs']['seed'])==seed and int(u['inputs']['scan'])==n
                assert u['inputs']['mesh']==q['mesh']
                assert q['arm']==k and int(q['scan'])==n and np.isfinite(q['keep'])
                groups['formal'].append(dict(q,seed=seed))
        print('OK',n,len(groups['stages']),len(groups['formal']),flush=True)
    assert len(groups['actual'])==32 and len(groups['formal'])==48
    assert len(groups['validation'])==72
    assert sum(int(a['queries']) for a in groups['validation'])==13892772
    primary=[q for q in groups['direct'] if q['phase'] in ('17C3','17C4')]
    assert len(primary)==4*27 and not any(int(q[k]) for q in primary for k in ('mismatch','different','actual'))
    def total(g,key):return sum(int(q[key]) for q in groups['replay'] if q['pair']==g)
    assert total('prefix','different')==total('full_repeat','different')==total('near_split_full','different')==0
    assert total('split_full','different')==536 and total('split_full','lost')==82
    assert total('cache_numpy','count')==4202496 and total('cache_numpy','different')==0
    assert total('parent_split','lost')==0
    for k,x in groups.items():
        cols=list(dict.fromkeys(key for row in x for key in row))
        table(out/(k+'.csv'),[{j:row.get(j) for j in cols} for row in x])
    stats=dict(counts={k:len(x) for k,x in groups.items()},dev_scans=NS,video=False,holdout_scenes_opened=0,
        stages=stages,negative_rc='17D2',bank=io.sha(bankfile),tables={k:io.sha(out/(k+'.csv')) for k in groups})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["17A","17B1","17B2","17B3","17C1","17C2","17C3","17C4","17D1","17D2R","17D3","17E","17F","17G1","17G2","17D2","controls","6F17D3","17D3-seed29",'meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy','.png'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx'):
                pack.append(src)
    if big:table(out/'on_disk.csv',big)
    else:(out/'on_disk.csv').write_text('path,bytes,sha256\n')
    status=dict(**stats,omitted_large_files=len(big),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round17-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

