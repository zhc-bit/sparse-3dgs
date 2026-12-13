"""Round 18 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r7_mesh import scoped
STAGES=["18A","18B1","18B2","18B3","18B4","18B5","18C1R","18C2","18C2reg","18C3","18C3eval","18D","18Dreg","18E"]
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def close():
    r=folder('R18');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    jobs=[x for x in STAGES if x not in ('18C2','18D')]+['18C2dtuRest','gpu-observe']
    for x in ['18C2','18D']:
        jobs.extend(x+y for y in ['build','replay','weak','seal','score23','seed29'])
    for a in jobs:rc(r/'meta'/(a+'.rc'))
    assert int((r/'meta/18C1.rc').read_text())!=0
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
            if stage=='18A':assert q['nearest_error']<1.e-7
            if stage=='18B1':assert q['errors']==0
            if stage=='18B2':assert q['source']==manifests['18B1']
            if stage=='18B3':assert q['source']==manifests['18B2']
            if stage in ('18B4','18B5','18D'):assert q['source']==manifests['18B3']
            if stage=='18C1R':assert len(q['files'])==24
            if stage=='18C2':assert q['source']==manifests['18C1R']
            if stage=='18C3eval':assert q['source']==manifests['18C3']
            if stage.endswith('reg'):
                assert q['cpu_error']<1.e-7
                assert q['source']==io.sha(r/stage[:-3]/name/'actual/verified.json')
            if stage not in ['18C2','18D']:continue
            lock=r/('6F'+stage)/'frozen.json'
            bank=io.read(lock)[name];banks[stage]=io.sha(lock)
            assert q['bank']==bank
            for v in bank.values():io.verified(scoped(v['path']),v['sha'])
            if stage=='18D':assert q['parents']==banks['18C2']
            actu=d/'actual';rec=io.read(actu/'verified.json')
            assert rec['bank']==banks[stage]
            for k,h in rec['files'].items():io.verified(actu/k,h)
            collect('actual',stage,actu/'report.csv');collect('visibility',stage,actu/'parts.csv')
            keys=[x for x in bank if x not in ('x_pair_mix','x_raw_one','clean','A0')]
            assert sorted(x['arm'] for x in rows(actu/'report.csv'))==sorted(keys)
            w=[x for x in rows(r/stage/'weak/weak.csv') if int(x['scan'])==n]
            assert len(w)==len(keys)+(3 if stage=='18C2' else 2)
            assert set(keys+['x_pair_mix','A0'])<=set(x['arm'] for x in w) and len(w)==len(set(x['arm'] for x in w))
            for x in w:
                assert x['mesh_sha']==bank[x['arm']]['sha']
                record('weak',phase=stage,**x)
            b='flat tangent one joint negative' if stage=='18C2' else 'pair_quad pair_allthree flat_quad flat_allthree flat_checked one_quad'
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
    for k,goal in dict(stages=56,checks=16,camera=432,phase=416,actual=112,weak=132,formal=156,
                       regions=2304,check=60,contrast=2340).items():assert len(groups[k])==goal,(k,len(groups[k]))
    assert all(int(x['missed'])==int(x['off'])==0 for x in groups['checks'])
    assert all(int(x['diff'])==0 for x in groups['camera'])
    assert all(int(x['final_bad'])==0 for x in groups['verification'] if int(x['enforce']))
    assert sum(int(x['points']) for x in groups['check'])==12727425
    assert all(int(x['wrong'])==0 and int(x['status'])==0 for x in groups['check'])
    act={(x['phase'],x['scan'],x['arm']):x for x in groups['actual']}
    pairs=0
    for row in groups['regions']:
        k=(row['phase'][:-3],row['scan'],row['arm'])
        if row['part']!='all' or k not in act:continue
        assert abs(float(row['cost'])-float(act[k]['L']))<1.e-9 and row['hurt']==act[k]['hurt']
        pairs+=1
    assert pairs==112
    for k,x in groups.items():
        cols=list(dict.fromkeys(key for row in x for key in row))
        table(out/(k+'.csv'),[{j:row.get(j) for j in cols} for row in x])
    stats=dict(counts={k:len(x) for k,x in groups.items()},dev_scans=NS,video=False,holdout_scenes_opened=0,
        stages=jobs,negative_rc='18C1',banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in groups})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["18A","18B1","18B2","18B3","18B4","18B5","18C1R","18C2","18C2reg","18C3","18C3eval","18D","18Dreg","18E","controls","6F18C2","18C2-seed29","6F18D","18D-seed29","18C1",'meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy','.png'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx','.patch','.sha'):
                pack.append(src)
    if big:table(out/'on_disk.csv',big)
    else:(out/'on_disk.csv').write_text('path,bytes,sha256\n')
    status=dict(**stats,omitted_large_files=len(big),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round18-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

