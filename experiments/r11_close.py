"""Round 11 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_score import summarise,folder,NS,IDS,table
from .r7_audit import resolve_source

PROTOCOL={
 '11B':('f_vote r_vote xf_vote xr_vote f_other r_other xf_other xr_other f_refined r_refined xf_refined xr_refined f_joint r_joint xf_joint xr_joint',33,20),
 '11C2':('work_mean raw_mean raw_one raw_both raw_wide pure_only g_only old_avg prior_mix pair_mix both_mix x_raw_mean x_raw_one x_raw_both x_raw_wide x_old_avg x_prior_mix x_pair_mix x_both_mix',44,25)}
PAIRS={'11B':'direct cross_flat allcombined blend ov_union',
       '11C2':'direct cross_flat xf_joint xf_other f_joint f_other blend ov_union'}
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def breakdown(root):
    for s in ('11A','11C1','11D1','11D2','11D3'):rc(root/'meta'/(s+'.rc'))
    layer=root/'11A';h=io.read(layer/'verified.json')
    io.verified(layer/'scenes.csv',h['table']);io.verified(layer/'summary.csv',h['summary'])
    coarse=[];fine=[];frames=[];detailed=[]
    for n in NS:
        k=f'scan{n}'
        fs=layer/k
        io.verified(fs/'groups.csv',io.read(fs/'verified.json')['table'])
        for st in ['11C1','11C2','11D1']:
            path=root/st/k;sig=io.read(path/'sealed.json')
            for file,h in sig['files'].items():io.verified(path/file,h)
            if st=='11C1':
                assert len(sig['files'])==6
                for name,m in sig['stats'].items():frames.append(dict(scan=n,view=name,ready1=m['views'][1],ready2=m['views'][2],**m['changed']))
            if st=='11C2':assert sig['source']==io.sha(root/'11C1'/k/'sealed.json')
        census=io.read(io.verified(path/'census.json',sig['census']))
        row2=root/'11D2'/k;row3=root/'11D3'/k
        a=io.read(row2/'sealed.json');z=io.read(row3/'sealed.json')
        assert a['source']==z['source']==io.sha(path/'sealed.json')
        assert z['previous']==io.sha(row2/'sealed.json')
        plan=io.read(io.verified(row3/'planned.json',z['plan']))
        assert plan['ids']==[q['ix'] for q in census if q['box_fraction']==q['root_fraction']==1]
        assert plan['ids']==[q['ix'] for q in z['rows']]
        def validate(loc,r,mode,stage):
            io.verified(loc/'patch.ply',r['patch'])
            io.verified(loc/'delta.npz',r['gaussian']['delta_sha256'])
            assert r['gaussian']['rollback_rows_shared'] and not r['generation']
            if 'full' in r:
                q=r['full']['mesh']
                io.verified(loc/'assembled.ply',q['sha'])
            task=r['task']
            return dict(scan=n,stage=stage,index=task['ix'],mode=mode,camera=task['camera'],area=r['area_mm2'],
                anchors=r['anchor'],native=r['gaussian']['native']['passes'],prefix=r['gaussian']['pass_work_prefix'],
                changed=r['gaussian']['depth_changed']+r['gaussian']['rgb_changed'],safe=r['isolated'],ideal=len(r['ideal']),
                virtual=len(r['actual']),ready=r['screen_pass'],failed=' '.join(r['failures']),
                first=min([16]+[i+1 for rt in r['routes'].values() for i,x in enumerate(rt['visible_px']) if x>=64]),
                largest=max(max(rt['visible_px']) for rt in r['routes'].values()),
                two_frames=max(sorted(rt['visible_px'])[-2] for rt in r['routes'].values())>=64)
        for key,sha in a['files'].items():
            loc=io.verified(row2/key,sha)
            rec=io.read(loc)
            coarse.append(validate(loc.parent,rec,rec['mode'],'11D2'))
        for row in z['rows']:
            ix=row['ix'];p=row3/('task'+str(ix))
            q=io.read(io.verified(p/'joint.json',z['files'][str(ix)]))
            assert q['task']==census[ix] and row['gates']==q['gates'] and q['certificate']==row['cert']
            existing=row['reused']
            base=p if existing is None else row2/f'slot{existing}'
            for j,mode in enumerate(['E','B']):
                r=io.read(io.verified(base/mode/'audit.json',q['checks'][mode]))
                assert r['task']==q['task'] and r['isolated']==row['guard'][j]
                detailed.append(validate(base/mode,r,mode,'11D3'))
            if row['cert']:
                for rec in q['exported'].values():
                    assert rec['passes']
                    io.verified(Path(rec['mesh']['path']),rec['mesh']['sha'])
                assert len(q['exported'])==2 and row['gates'][0]>=3
            best=max([0.]+[r['max_motion'] for rt in q['survey'].values() for r in rt['pairs'] if r['counts'][0]])
            fine.append(dict(scan=n,index=ix,camera=row['c'],reused=existing,x=row['center'][0],y=row['center'][1],z=row['center'][2],
                protected=all(row['guard']),ideal=all(row['ideal']),individual=all(row['ready']),joint=row['cert'],
                common_path=' '.join(q['paired']),n0=row['gates'][0],n05=row['gates'][1],n1=row['gates'][2],
                n2=row['gates'][3],n4=row['gates'][4],max_median=row['motion'],max_point=best))
        g=[x for x in fine if x['scan']==n]
        print('PROBE',n,len(g),*[sum(bool(r[p]) for r in g) for p in ['protected','ideal','individual','joint','n05','n1','n2','n4']])
    assert len(frames)==24 and len(fine)==214 and len(detailed)==428 and len(coarse)==64
    out=root/'closure-v1'
    for key,items in [('photo-views',frames),('screen',coarse),('enumerated',detailed),('discrimination',fine)]:table(out/(key+'.csv'),items)
    return dict(sweep_views=len(frames),initial_alternatives=len(coarse),rooted_pairs=len(fine),
        alternatives_reused=sum(r['reused'] is not None for r in fine)*2,matched=sum(r['joint'] for r in fine))
def log(root):
    diag=breakdown(root)
    sources=set()
    records=[];totaldtu=0;trace=0;weak=0
    for stage,(arms,count,nweak) in PROTOCOL.items():
        d=root/stage
        rc(root/f'meta/{stage}-rays.rc')
        for part in ('build','all'):rc(root/f'meta/{stage}-{part}.rc')
        if arms:
            for part in ('batch','weak','uncut'):rc(root/f'meta/{stage}-{part}.rc')
        f=root/('6F'+stage)/'frozen.json';bank=io.read(f)
        assert set(bank)=={f'scan{n}' for n in NS}
        paired={}
        rc(root/f'meta/{stage}-strata.rc')
        h=io.read(d/'strata/verified.json');assert h['bank']==io.sha(f)
        for name,sig in h['files'].items():io.verified(d/'strata'/name,sig)
        assert h['parents']==PAIRS[stage].split()[:3]
        for name in PAIRS[stage].split():
            ref=d/'paired'/(name+'-scenes.csv')
            q=io.read(d/'paired'/(name+'-done.json'))
            assert io.sha(f)==q['bank']
            p=rows(io.verified(ref,q['table']))
            assert len(p)==4*count
            if name=='direct':paired={(int(x['scan']),x['arm']):x for x in p}
        for n in NS:
            k=f'scan{n}';base=d/k
            for name in ('build','eval'):rc(base/(name+'.rc'))
            check=io.read(base/'eval/complete.json')
            assert check['bank']==io.sha(root/('6F'+stage)/'frozen.json') and len(bank[k])==count
            io.verified(base/'eval/metrics.csv',check['scores'])
            io.verified(base/'eval/all.npz',check['arrays'])
            for key,p in bank[k].items():
                io.verified(Path(p['path']),p['sha'])
        wk=rows(d/'weak/weak.csv') if nweak else []
        assert len(wk)==4*nweak
        weak+=len(wk)
        keyed={(int(x['scan']),x['arm']):x for x in wk}
        assert len(keyed)==len(wk)
        for x in wk:assert bank['scan'+x['scan']][x['arm']]['sha']==x['mesh_sha']
        if arms:
            assert len(rows(d/'uncut/all.csv'))==4*len(arms.split())
            io.verified(d/'uncut/all.csv',io.read(d/'uncut/complete.json')['file'])
        data=rows(d/'scenes.csv')
        assert len(data)==4*count
        for x in data:
            n=int(float(x['scan']));k=f'scan{n}';name=x['arm']
            assert x['sha']==bank[k][name]['sha']
            features={field:float(x[field]) if x[field] else None for field in
              ['n','L5','L20','L50','L100','L200','H','Hgood','rescued','new','lost','miss','miss2hit','hit2miss','before','after','within5','weakL']}
            g=paired[(n,name)]
            assert abs(features['L200']-float(g['L200']))<1.e-8
            for field in ['H','Hgood','new','lost','rescued','hit2miss','miss2hit','gain','near_gain','miss_gain','far_gain','correct_gain']:
                features[field]=float(g[field])
            ref=keyed.get((n,name))
            for field in ['P5','R5','F5','F10','pred_area_mm2']:
                features['weak_'+field]=float(ref[field]) if ref and ref[field] else None
            for field in ('accuracy_mm','completeness_mm','chamfer_mm','cap20','cap50','F1','F5','F10','d2s_bad','s2d_bad'):
                features[field]=None
            metric=None
            if name in arms.split():
                source=resolve_source(stage,n,name)
                if name not in ['A0','clean']:
                    rc(source.parent/'score.rc')
                    totaldtu+=1;sources.add(str(source.resolve()))
                rec=io.read(source/'metrics.json');metric=io.sha(source/'metrics.json')
                assert rec['inputs']['mesh']==x['sha']
                val=io.read(d/'uncut'/name/k/'verified.json')['row']
                assert val['mesh']==x['sha'] and val['trace_sha']==io.sha(source/'dtueval-trace.json')
                assert abs(val['keep']-rec['chamfer_mm'])<1.e-10
                trace+=1
                features.update({field:float(rec[field]) for field in ['accuracy_mm','completeness_mm','chamfer_mm']})
                features.update({field:float(val[field]) for field in ['cap20','cap50','F1','F5','F10','d2s_bad','s2d_bad']})
            records.append(dict(stage=stage,arm=name,scan=n,mesh=x['sha'],score=metric,**features))
    assert totaldtu==140 and len(sources)==140 and trace==140 and len(records)==308 and weak==180
    # Reuse weak metrics on a strictly equal scene and mesh digest only.
    weakmap={(v['scan'],v['mesh']):v for v in records if v['weak_F5'] is not None}
    for v in records:
        w=weakmap.get((v['scan'],v['mesh']))
        if w is not None and v['weak_F5'] is None:
            for field in w:
                if field.startswith('weak_'):v[field]=w[field]
    return records,dict(**diag,official_rows=totaldtu,unique_DTU=len(sources),verified_uncut=trace,
        first_hits=len(records),weak=weak,scans=NS,rays_per_arm=848495,reference='direct')
def close():
    r=folder('R11')
    out=r/'closure-v1'
    if (out/'verified.json').exists():raise FileExistsError(out)
    out.mkdir(exist_ok=True)
    records,stats=log(r)
    table(out/'by_scene.csv',records)
    fields=list(records[0])[5:]
    means=summarise(out/'mean.csv',['stage','arm'],records,fields)
    for a in means:
        group=[x for x in records if x['arm']==a['arm'] and x['stage']==a['stage']]
        assert len(group)==4 and sum(x['n'] for x in group)==848495
        baseline={x['scan']:x['L200'] for x in records if x['arm']=='direct' and x['stage']=='11B'}
        a.update(wins=sum(x['L200']<baseline[x['scan']] for x in group),maxH=max(x['H'] for x in group),
                 hurt=sum(int(x['new']+x['lost']) for x in group),rescue=sum(int(x['rescued']) for x in group))
        if a['chamfer_mm'] is not None: print(a['stage'],a['arm'],*(round(a[k],6) if a[k] is not None else None for k in ['L200','maxH','chamfer_mm','cap20','F5','weak_F5']),a['hurt'],a['rescue'])
    table(out/'final.csv',means)
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ['11A','11C1','11D1','11D2','11D3',*PROTOCOL,*['6F'+g for g in PROTOCOL],'controls','meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy','.png'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml'):
                pack.append(src)
    table(out/'on_disk.csv',big)
    status=dict(**stats,omitted_large_files=len(big),by_scene=io.sha(out/'by_scene.csv'),summary=io.sha(out/'final.csv'),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round11-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

