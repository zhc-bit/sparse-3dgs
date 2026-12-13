"""Round 20 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r7_mesh import scoped
STAGES=["20A","20B","20Breg","20C1","20C2","20C2reg","20C3","20C3reg","20D1","20D2","20D2reg","20D3","20D4b"]
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def close():
    r=folder('R20');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    compare={'20B':'first second common all other sham revert joint indirect broad slope pooled reverse',
             '20C2':'intra share align front anchor both sanchor',
             '20C3':'share_free align_free align_box front_free anchor_free anchor_box',
             '20D2':'one_phase one_buffer intra_phase both_quad both_phase both_buffer anchor_phase sanchor_phase'}
    jobs=[x for x in STAGES if x not in compare]+['gpu-observe','20D2seed29']
    for x in compare:jobs.extend(x+y for y in ['build','replay','weak','seal','score23'])
    assert int((r/'meta/20D4.rc').read_text())==1
    for a in jobs:rc(r/'meta'/(a+'.rc'))
    assert int((r/'meta/verify20.rc').read_text())==1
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
            if stage=='20B':assert q['source']==manifests['20A']
            if stage=='20C1':assert q['bank']==banks['20B'] and q['parent']==manifests['20B']
            if stage=='20C2':assert q['source']==manifests['20C1']
            if stage=='20C3':assert q['source']==manifests['20C2'] and q['graph']==manifests['20C1']
            if stage in ('20D2','20D4b'):assert q['source']==[banks['20B'],banks['20C2']]
            if stage in ('20D1','20D3'):
                for s,h in q['source'].items():
                    root=folder('R'+s[:2])
                    assert io.sha(root/s/name/'actual/verified.json')==h
            if stage.endswith('reg'):
                assert q['cpu_error']<1.e-7
                assert q['source']==io.sha(r/stage[:-3]/name/'actual/verified.json')
            if stage not in compare:continue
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
            for seed,arms in [(23,compare[stage].split()),(29,'one_phase both_phase both_buffer'.split() if stage=='20D2' else [])]:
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
    for k,goal in dict(stages=52,profiles=48,proof=52,actual=188,weak=220,formal=148,regions=3960,
                       energy=7216,switch=960,factor=7040,bounds=396,remainder=6916,input=1152).items():
        assert len(groups[k])==goal,(k,len(groups[k]))
    assert sum(int(x['count']) for x in groups['proof'])==848495*13
    assert all(int(x['wrong'])==int(x['miss'])==0 and float(x['max'])==0 for x in groups['proof'])
    a=[x for x in groups['audit'] if x['phase']=='20D3']
    assert len(a)==52 and all(int(x['bad_first'])==int(x['miss_disagree'])==0 for x in a)
    act={(x['phase'],x['scan'],x['arm']):x for x in groups['actual']}
    pairs=0
    for row in groups['regions']:
        k=(row['phase'][:-3],row['scan'],row['arm'])
        if row['part']!='all' or k not in act:continue
        assert abs(float(row['cost'])-float(act[k]['L']))<1.e-9 and row['hurt']==act[k]['hurt']
        pairs+=1
    assert pairs==188
    for k,x in groups.items():
        cols=list(dict.fromkeys(key for row in x for key in row))
        table(out/(k+'.csv'),[{j:row.get(j) for j in cols} for row in x])
    stats=dict(counts={k:len(x) for k,x in groups.items()},dev_scans=NS,video=False,holdout_scenes_opened=0,
        stages=jobs,banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in groups})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["20A","20B","20Breg","20C1","20C2","20C2reg","20C3","20C3reg","20D1","20D2","20D2reg","20D3","20D4b","controls","6F20B","6F20C2","6F20C3","6F20D2","20D2-seed29","20D4",'meta','inbox','source','logs']:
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
    dst=m/'round20-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

