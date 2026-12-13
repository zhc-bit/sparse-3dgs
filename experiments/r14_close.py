"""Round 14 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r12_exact import measure
STAGES=["14A","14B1","14B2","14C1","14C2","14D1","14E1","14E2"]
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
def inspect(r,n,tag):
    d=r/(tag+'1')/f'scan{n}';sig=io.read(d/'sealed.json')
    plan=io.read(io.verified(d/'planned.json',sig['plan']))
    assert plan['parent']==io.sha(r/'14B2'/f'scan{n}'/'sealed.json')
    if 'pool' in plan:io.verified(d/'pool.npz',plan['pool'])
    assert [x['ix'] for x in plan['cases']]==[x['ix'] for x in sig['rows']]
    assert set(j for a in plan['orders'].values() for j in a)==set(x['ix'] for x in sig['rows'])
    reg=[];assign=[];images=[];raw=[];traced=set()
    for row in sig['rows']:
        i=row['ix'];p=d/f'task{i}';h=sig['files'][str(i)]
        q=io.read(io.verified(p/'joint.json',h))
        assert q['gates']==row['gates'] and q['certificate']==row['cert']
        z=q['task']
        for j,k in enumerate(['E','B']):
            a=patch(p/k,q['checks'][k])
            assert a['task']==z and a['isolated']==row['guard'][j]
            reg.append(dict(stage=tag,scan=n,ix=i,root=z['root_id'],mode=k,protected=a['isolated'],ideal=bool(a['ideal']),
                joint=row['cert'],area=a['area_mm2'],fail=' '.join(a['failures'])))
        for policy,ix in plan['orders'].items():
            if i not in ix:continue
            assign.append(dict(stage=tag,scan=n,policy=policy,order=ix.index(i),ix=i,root=z['root_id'],w=z['w'],L=z['L'],
                width=z['width'],shift=z['skew'],bend=z['offset_mm'],safe=all(row['guard']),ideal=all(row['ideal']),
                joint=row['cert'],motion=row['gates'][2],X=z['center'][0],Y=z['center'][1],Z=z['center'][2]))
    for rank in (0,1):
        dst=r/(tag+'2')/f'scan{n}'/f'rank{rank}'
        s=io.read(dst/'sealed.json');assert s['source']==io.sha(d/'sealed.json')
        plan2=io.read(io.verified(dst/'planned.json',s['plan']))
        assert set(plan2['ids'])==set(map(int,s['files']))
        for i,h in s['files'].items():
            p=dst/f'task{i}';a=io.read(io.verified(p/'verified.json',h))
            assert a['source']==sig['files'][i] and i not in traced;traced.add(i)
            for k,sha in a['files'].items():io.verified(p/k,sha)
            scores=rows(p/'tested.csv');traces=io.read(p/'traces.json')
            assert len(scores)==len(traces)==50
            assert a['possible']==any(int(x['n0']) for x in scores)
            for x in scores:
                for k,val in measure(x,traces[x['name']]).items():assert abs(float(x[k])-val)<1.e-6
            raw.extend(dict(stage=tag,**x) for x in scores)
            for pol,source in a['links'].items():
                b=p/source;rec,arr=inspect_images(b/'read',a['files'][source+'/read/verified.json'])
                pre=io.read(p/'preflight.json')['menu'][pol]
                assert rec['frames']==[int(pre['first']),int(pre['last'])] and rec['name']==pre['name']
                if rec['verified']:
                    cal=io.read(b/'cal/verified.json');assert cal['source']==io.sha(b/'read/verified.json')
                    io.verified(b/'cal/calibration.npz',cal['calib'])
                    assert len(rows(io.verified(b/'cal/results.csv',cal['scores'])))==288
                images.extend(dict(policy=pol,stage=tag,**x) for x in arr)
    assert traced=={str(x['ix']) for x in sig['rows'] if all(x['guard'])}
    print('CHECKED',tag,n,len(reg)//2,len(traced),len(raw),len(images))
    return reg,assign,images,raw

def close():
    r=folder('R14');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    for stage in STAGES+['gpu-observe','verify14A']:rc(r/f'meta/{stage}.rc')
    records=rows(r/'meta/replay.csv');assert len(records)==12 and all(z['all_equal']=='True' for z in records)
    assert sum(int(z['views']) for z in records)==3260
    cams=[];field=[];pool=[];reg=[];assign=[];images=[];raw=[];scale=[]
    for n in NS:
        a,b,h=[r/st/f'scan{n}' for st in STAGES[:3]]
        sa,sb,sh=[io.read(k/'sealed.json') for k in [a,b,h]]
        assert sb['source']==io.sha(a/'sealed.json') and sh['field']==io.sha(b/'sealed.json')
        for c in sa['files']:
            suf='cam'+c
            first=io.read(io.verified(a/suf/'verified.json',sa['files'][c]))
            for k,u in first['files'].items():io.verified(a/suf/k,u)
            cams.extend(dict(scan=n,**x) for x in rows(a/suf/'coverage.csv'))
            second=io.read(io.verified(b/suf/'verified.json',sb['files'][c]))
            io.verified(b/suf/'field.npz',second['field']);io.verified(b/suf/'slabs.csv',second['stats'])
            field.append(dict(scan=n,view=c,**second['counts']))
        for k,u in sh['files'].items():io.verified(h/k,u)
        pool.extend(rows(h/'summary.csv'))
        for tag in ['14C','14E']:
            z,x,y,w=inspect(r,n,tag)
            reg+=z;assign+=x;images+=y;raw+=w
        for rank in [0,1]:
            d=r/'14D1'/f'scan{n}'/f'rank{rank}';sig=io.read(d/'sealed.json')
            io.verified(d/'planned.json',sig['plan'])
            for i,h0 in sig['files'].items():
                p=d/f'task{i}';rec=io.read(io.verified(p/'verified.json',h0))
                assert rec['source']==io.sha(r/'14C1'/f'scan{n}'/f'task{i}'/'joint.json')
                for k,u in rec['files'].items():io.verified(p/k,u)
                with np.load(p/'masks.npz') as z:assert np.array_equal(z['local'].sum(1),z['perm'].sum(1))
                scale.extend(rec['summary'])
    assert len(cams)==3260 and sum(int(x['trials']) for x in pool)==2819600 and len(reg)==1040 and len(raw)==3700 and len(scale)==324
    for key in ['approx','area','motion']:
        arr=[x for x in images if x['policy']==key and float(x['pixels'])==0]
        print('TEST',key,len(arr),sum(x['correct']=='True' for x in arr),sum(x['wrong']=='True' for x in arr))
    for stage in ['14C','14E']:
        for pol in sorted({x['policy'] for x in assign if x['stage']==stage}):
            z=[x for x in assign if x['policy']==pol and x['stage']==stage]
            print('STRATEGY',stage,pol,len(z),sum(x['safe'] for x in z),sum(x['ideal'] for x in z),sum(x['joint'] for x in z))
    allfiles=dict(cameras=cams,field=field,pool=pool,reg=reg,slots=assign,images=images,paths=raw,scales=scale)
    for k,x in allfiles.items():table(out/(k+'.csv'),x)
    stats=dict(counts={k:len(x) for k,x in allfiles.items()},scans=NS,video=False,holdout_scenes_opened=0,
       tables={k:io.sha(out/(k+'.csv')) for k in allfiles})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["14A","14B1","14B2","14C1","14C2","14D1","14E1","14E2",'meta','inbox','source','logs']:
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
    dst=m/'round14-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

