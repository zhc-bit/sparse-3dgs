"""Round 19 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r7_mesh import scoped
STAGES=["19A","19B","19C1","19C2","19C3","19C4","19D1","19D2","19D3","19D4","19D5","19D6","19E1","19E1reg","19E2","19E2reg"]
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def close():
    r=folder('R19');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    jobs=[x for x in STAGES if x not in ('19E1','19E2')]+['19Btest','gpu-observe']
    for x in ['19E1','19E2']:
        jobs.extend(x+y for y in ['build','replay','weak','seal','score23','seed29'])
    for a in jobs:rc(r/'meta'/(a+'.rc'))
    groups={};banks={}
    def collect(name,stage,p):
        for x in rows(p):groups.setdefault(name,[]).append(dict(x,phase=stage))
    def record(name,**row):groups.setdefault(name,[]).append(row)
    for n in NS:
        name=f'scan{n}'; manifests={}
        for stage in STAGES:
            d=r/stage/name;q=io.read(d/'sealed.json')
            assert q['scan']==n
            for k,h in q['files'].items():io.verified(d/k,h)
            manifests[stage]=io.sha(d/'sealed.json')
            record('stages',scan=n,phase=stage,seconds=q.get('seconds'),code=q['code'],sha=manifests[stage])
            for k in q['files']:
                if k.endswith('.csv'):collect(k[:-4],stage,d/k)
            link={'19B':('source','19A'),'19C1':('inputs','19A'),'19C2':('inputs','19C1'),'19C3':('inputs','19C1'),
                '19C4':('inputs','19C1'),'19D1':('inputs','19C1'),'19D2':('inputs','19D1'),'19D3':('inputs','19D2'),
                '19D4':('inputs','19D2'),'19D5':('inputs','19D2'),'19D6':('inputs','19D5'),'19E1':('source','19C1'),'19E2':('source','19D2')}
            if stage in link:
                field,source=link[stage];assert q[field]==manifests[source],stage
            if stage=='19C1':assert q['source']==manifests['19B']
            if stage=='19C4':assert q['reference']==manifests['19C3']
            if stage=='19D3':assert q['baseline']==manifests['19C2']
            if stage=='19D6':assert q['baseline']==manifests['19D3']
            if stage.endswith('reg'):
                assert q['cpu_error']<1.e-7
                assert q['source']==io.sha(r/stage[:-3]/name/'actual/verified.json')
            if stage not in ['19E1','19E2']:continue
            lock=r/('6F'+stage)/'frozen.json'
            bank=io.read(lock)[name];banks[stage]=io.sha(lock)
            assert q['bank']==bank
            for v in bank.values():io.verified(scoped(v['path']),v['sha'])
            actu=d/'actual';rec=io.read(actu/'verified.json')
            assert rec['bank']==banks[stage]
            for k,h in rec['files'].items():io.verified(actu/k,h)
            collect('actual',stage,actu/'report.csv');collect('visibility',stage,actu/'parts.csv')
            keys=[x for x in bank if x not in ('x_pair_mix','x_raw_one','clean','A0')]
            assert sorted(x['arm'] for x in rows(actu/'report.csv'))==sorted(keys)
            w=[x for x in rows(r/stage/'weak/weak.csv') if int(x['scan'])==n]
            assert len(w)==len(keys)+2
            assert set(keys+['x_pair_mix','A0'])<=set(x['arm'] for x in w) and len(w)==len(set(x['arm'] for x in w))
            for x in w:
                assert x['mesh_sha']==bank[x['arm']]['sha']
                record('weak',phase=stage,**x)
            b='allthree_phase allthree_cont allthree_matchphase allthree_meet' if stage=='19E1' else 'allthree_trim_full allthree_buffer_full allthree_buffer_gapclean'
            compare='19C2' if stage=='19E1' else '19D3'
            with np.load(r/compare/name/'flat.npz') as prev,np.load(actu/'hits.npz') as hits:
                for key in keys:
                    a=prev[key];z=hits[key];ok=np.isfinite(a)&np.isfinite(z)
                    assert np.array_equal(a,z)
                    record('proof',scan=n,phase=stage,arm=key,count=len(z),valid=int(ok.sum()))
            for seed,arms in [(23,keys),(29,b.split())]:
                src=r/(stage if seed==23 else stage+'-seed29')
                for k in arms:
                    loc=src/'dtu'/k/name;rc(loc/'score.rc')
                    a=io.read(src/'uncut'/k/name/'verified.json')['row']
                    assert a['mesh']==bank[k]['sha']
                    u=io.read(io.verified(loc/'output/dtueval-trace.json',a['trace_sha']))
                    assert int(u['inputs']['seed'])==seed and int(u['inputs']['scan'])==n
                    assert u['inputs']['mesh']==a['mesh']
                    assert a['arm']==k and int(a['scan'])==n and np.isfinite(a['keep'])
                    groups.setdefault('formal',[]).append(dict(a,phase=stage,seed=seed))
        print('OK',n,len(groups['stages']),len(groups['formal']),flush=True)
    for k,goal in dict(stages=64,checks=40,proof=56,actual=56,weak=72,formal=84,regions=1296,selection=464,
                       verify=768,direct=2976,validation=16,stress=5568,check=132,recovered=120,paired=15136).items():
        assert len(groups[k])==goal,(k,len(groups[k]))
    assert sum(int(x['count']) for x in groups['proof'])==11878930
    assert all(int(x['wrong'])==0 and int(x['status'])==0 for x in groups['checks'])
    assert all(int(x.get('mismatch') or 0)==0 for x in groups['paired'])
    act={(x['phase'],x['scan'],x['arm']):x for x in groups['actual']}
    pairs=0
    for row in groups['regions']:
        k=(row['phase'][:-3],row['scan'],row['arm'])
        if row['part']!='all' or k not in act:continue
        assert abs(float(row['cost'])-float(act[k]['L']))<1.e-9 and row['hurt']==act[k]['hurt']
        pairs+=1
    assert pairs==56
    for k,x in groups.items():
        cols=list(dict.fromkeys(key for row in x for key in row))
        table(out/(k+'.csv'),[{j:row.get(j) for j in cols} for row in x])
    stats=dict(counts={k:len(x) for k,x in groups.items()},dev_scans=NS,video=False,holdout_scenes_opened=0,
        stages=jobs,banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in groups})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["19A","19B","19C1","19C2","19C3","19C4","19D1","19D2","19D3","19D4","19D5","19D6","19E1","19E1reg","19E2","19E2reg","controls","6F19E1","19E1-seed29","6F19E2","19E2-seed29","19Btest",'meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy','.png'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx','.cpp','.so'):
                pack.append(src)
    if big:table(out/'on_disk.csv',big)
    else:(out/'on_disk.csv').write_text('path,bytes,sha256\n')
    status=dict(**stats,omitted_large_files=len(big),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round19-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

