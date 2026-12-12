"""Round 12 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r12_exact import measure
STAGES=['12A','12B','12C1','12C2','12C3P','12C3R','12D','12D2','12E']
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def patch(path,sha):
    q=io.read(io.verified(path/'audit.json',sha))
    assert q['gaussian']['rollback_rows_shared'] and not q['generation']
    io.verified(path/'patch.ply',q['patch'])
    io.verified(path/'delta.npz',q['gaussian']['delta_sha256'])
    if 'full' in q:io.verified(path/'assembled.ply',q['full']['mesh']['sha'])
    return q
def ledger(r,n):
    scene=f'scan{n}'
    src=r/'12C1'/scene
    p=io.read(src/'sealed.json')
    for k,h in p['files'].items():io.verified(src/k,h)
    census=io.read(io.verified(src/'census.json',p['census']))
    dest=r/'12C2'/scene
    sig=io.read(dest/'sealed.json')
    assert sig['source']==io.sha(src/'sealed.json')
    plan=io.read(io.verified(dest/'planned.json',sig['plan']))
    assert plan['ids']==[x['ix'] for x in census if x['root_fraction']==1. and x['box_fraction']==1.]
    assert plan['ids']==[x['ix'] for x in sig['rows']]
    data=[]
    for row in sig['rows']:
        i=row['ix'];base=dest/f'task{i}'
        proof=io.read(io.verified(base/'joint.json',sig['files'][str(i)]))
        assert proof['task']==census[i] and proof['gates']==row['gates'] and proof['certificate']==row['cert']
        for j,k in enumerate(['E','B']):
            z=patch(base/k,proof['checks'][k])
            assert z['task']==proof['task'] and z['isolated']==row['guard'][j]
            data.append(dict(scan=n,ix=i,mode=k,w=z['task']['w'],L=z['task']['L'],safe=z['isolated'],ideal=bool(z['ideal']),
             individual=z['screen_pass'],joint=row['cert'],area=z['area_mm2'],reason=' '.join(z['failures'])))
    return data
def validated(r,stage,n):
    scene=f'scan{n}'
    if stage=='long':
        src=folder('R11')/'11D3'/scene;d=r/'12A'/scene;b=r/'12B'/scene
    else:src=r/'12C2'/scene;d=r/'12C3P'/scene;b=r/'12C3R'/scene
    h=io.read(d/'sealed.json')
    assert h['source']==io.sha(src/'sealed.json')
    for k,sha in h['files'].items():io.verified(d/k,sha)
    base=io.read(src/'sealed.json')
    tasks={str(a['ix']):a for a in base['rows'] if all(a['guard'])}
    assert len(tasks)==h['tasks']
    done={};allrows=[]
    for rank in [0,1]:
        q=b/f'rank{rank}';sig=io.read(q/'sealed.json')
        assert sig['parent']==io.sha(d/'sealed.json')
        for i,sha in sig['files'].items():
            assert i in tasks and i not in done
            z=q/f'task{i}'
            spec=io.read(io.verified(z/'verified.json',sha));assert spec['source']==sig['parent']
            x=io.read(io.verified(src/f'task{i}'/'joint.json',base['files'][i]))
            assert spec['actions']==x['checks']
            a=rows(io.verified(z/'tested.csv',spec['scores']))
            tr=io.read(io.verified(z/'traces.json',spec['trace']))
            assert len(a)==len(tr)==198
            for line in a:
                trace=tr[line['start']+'/'+line['name']]
                assert len(trace['areas'])==15
                for k,v in measure(line,trace).items():assert abs(float(line[k])-v)<1.e-6
            g=[l for l in a if l['source']==l['start'] and not l['family'].startswith('long')]
            assert len(g)==50
            done[i]=(x['task'],g)
            allrows.extend(dict(stage=stage,**l) for l in a)
    assert len(allrows)==h['rows'] and set(done)==set(tasks)
    return done,allrows
def inspect_images(q,sha):
    z=io.read(io.verified(q/'verified.json',sha))
    io.verified(q/'images.npz',z['images'])
    for name,guard in z['guards'].items():
        io.verified(q/(name+'.npz'),guard['delta_sha256'])
        assert guard['rollback_rows_shared']
    for cert in z['exports'].values():
        io.verified(Path(cert['mesh']['path']),cert['mesh']['sha'])
    sample=rows(io.verified(q/'results.csv',z['scores']))
    assert len(sample)==72 and len(z['guards'])==8
    assert len(set((r['texture'],r['true'],r['x'],r['y']) for r in sample))==72
    return z,sample
def extract(r,stage,n,tasks):
    scene=f'scan{n}'
    d,ctrl,test=[r/g/stage/scene for g in ['12D','12D2','12E']]
    D,C,T=[io.read(q/'sealed.json') for q in [d,ctrl,test]]
    assert set(D['files'])==set(C['files'])==set(tasks)
    assert T['source']==io.sha(d/'sealed.json')
    rec=[];cal=[];actions=[];cache={};must=[]
    for i,(meta,paths) in tasks.items():
        p=ctrl/f'task{i}';z=io.read(io.verified(p/'verified.json',C['files'][i]))
        assert len(z['links'])==8 and z['links']['score']['sha']==D['files'][i]
        for k,link in z['links'].items():
            path=Path(link['path'])
            assert r in path.resolve().parents
            if path not in cache:cache[path]=inspect_images(path,link['sha'])
            detail,images=cache[path]
            assert link['sha']==io.sha(path/'verified.json')
            a=z['policies'][k]
            assert a in paths and detail['name']==a['name'] and detail['c']==int(a['start'])
            assert detail['frames']==list(map(lambda x:int(float(x)),[a['first'],a['last']]))
            assert detail['eligible']==int(a['chosen0'])
            assert detail['verified']==bool(detail['exports']) and all(v['passes'] for v in detail['exports'].values())
            for sample in images:rec.append(dict(parent=stage,policy=k,**sample))
            actions.append(dict(parent=stage,scan=n,ix=i,c=meta['camera'],first_edge=meta['first'],last_edge=meta['end'],
                X=meta['center'][0],Y=meta['center'][1],Z=meta['center'][2],policy=k,path=a['name'],first=a['first'],last=a['last'],
                pred=float(a['score']),different=link['path']!=z['links']['score']['path'],exported=detail['verified'],overlap=detail['overlap'],
                **{key:int(a[key]) for key in ['n0','n05','n1','n2','n4','chosen0','chosen1','chosen2']}))
            if k!='score' or not (detail['eligible'] and detail['verified'] and detail['pred']>0):continue
            must.append(i);e=test/f'task{i}'
            u=io.read(io.verified(e/'verified.json',T['files'][i]))
            assert u['source']==D['files'][i]
            io.verified(e/'calibration.npz',u['calib'])
            results=rows(io.verified(e/'results.csv',u['scores']))
            assert len(results)==288
            init=[r for r in results if r['method']=='initial']
            assert len(init)==72
            for x,y in zip(init,images):
                assert all(x[t]==y[t] for t in ('true','texture','x','y','vote','correct','wrong'))
            cal.extend(dict(parent=stage,**l) for l in results)
    assert set(must)==set(T['files'])
    return rec,cal,actions,len(cache)
def compact(rows,key):
    import collections
    groups=collections.defaultdict(list)
    for x in rows:
        for tex in ['all',x['texture']]:
            groups[(x[key],float(x['pixels']),tex)].append(x)
    res=[]
    for (name,h,t),g in sorted(groups.items()):
        u,c,w=[sum(x[k]=='True' for x in g) for k in ['usable','correct','wrong']]
        assert 0<=c+w<=u<=len(g)
        res.append(dict(algorithm=name,shift=h,texture=t,total=len(g),usable=u,correct=c,error=w,
                   decline=u-c-w,ineligible=len(g)-u,correct_all=c/len(g),accuracy=c/(c+w) if c+w else None))
        if t=='all':print('AGG',name,h,len(g),u,c,w,flush=True)
    return res
def close():
    r=folder('R12')
    out=r/'closure-v1'
    if (out/'verified.json').exists():raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    for st in STAGES+['gpu-observe']:rc(r/f'meta/{st}.rc')
    patches=[];tracks=[];actions=[];rec=[];cal=[];rendered=0
    for n in NS:
        patches+=ledger(r,n)
        for stage in ['long','short']:
            tasks,allrows=validated(r,stage,n)
            tracks+=allrows
            raws,checks,singletons,sets=extract(r,stage,n,tasks)
            rec+=raws;cal+=checks;actions+=singletons;rendered+=sets
            print('CHECKED',n,stage,len(tasks),len(allrows),len(raws),len(checks),sets,flush=True)
    assert len(patches)==474 and len(tracks)==6930 and len(rec)==35*8*72 and len(actions)==35*8 and len(cal)==11*288 and rendered==152
    records=[('probes',patches),('paths',tracks),('choices',actions),('observations',rec),('foreground',cal),
             ('policy',compact(rec,'policy')),('calibration',compact(cal,'method'))]
    for name,x in records:table(out/(name+'.csv'),x)
    stats=dict(actions=len(patches),trajectories=len(tracks),assignments=len(actions),distinct_render_groups=rendered,
               observations=len(rec),foreground=len(cal),scans=NS,video=False,holdout_scenes_opened=0,
               tables={name:io.sha(out/(name+'.csv')) for name,x in records})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in [*STAGES,'meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy','.png'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml'):
                pack.append(src)
    table(out/'on_disk.csv',big)
    status=dict(**stats,omitted_large_files=len(big),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round12-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

