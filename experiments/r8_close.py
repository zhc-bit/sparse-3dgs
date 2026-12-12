"""Round 8 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_score import summarise,folder,NS,IDS,table
from .r7_audit import resolve_source

PROTOCOL={'8A':('fullg512 fullfuse512 outside overlay fullg256 fullg1024',9,9),
          '8B':('con_closure ov_closure con_union ov_union con_independent ov_independent',18,16),
          '8D1':('',12,0),
          '8D2':('joint_edit cover_edit',12,9)}
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def log(root):
    for label in ['cut-unit','render-0','render-1','virt-0','virt-1','8A-all','8A-paired','8A-input','8B-diag',
                  '8D1-edge','8D2-twopair','8Bi-queue','8Bu-queue']:
        rc(root/'meta'/(label+'.rc'))
    total_pred=0
    for kind,num in [('native',9),('virtual',24)]:
        for n in NS:
            d=root/kind/f'scan{n}';rc(d/'run.rc')
            rec=io.read(d/'sealed.json')
            assert len(rec['outputs'])==num
            for fn,r in rec['outputs'].items():
                io.verified(d/fn,r['file']);total_pred+=1
    assert total_pred==132
    d0=root/'8A/input-eval'
    io.verified(d0/'summary.csv',io.read(d0/'done.json')['summary'])
    d0=root/'8B/chains'
    io.verified(d0/'solver_total.csv',io.read(d0/'verified.json')['totals'])
    for n in NS:
        d=root/'8B'/f'scan{n}'
        j=io.read(d/'sealed.json')
        for p in ['con','ov']:
            io.verified(d/(p+'-chains.npz'),j['stats'][p]['file'])
            for key,q in j['stats'][p]['solvers'].items():
                io.verified(d/(p+'_'+key+'-selection.npz'),q['selection'])
                assert q['mesh']==j['bank'][p+'_'+key]['sha']
        io.verified(d/'limits/limits.csv',io.read(d/'limits/verified.json')['table'])
        d=root/'8D2'/f'scan{n}'
        io.verified(d/'decisions.json',io.read(d/'sealed.json')['scores'])
    sources=set()
    records=[];totaldtu=0;trace=0;weak=0
    for stage,(arms,count,nweak) in PROTOCOL.items():
        d=root/stage
        rc(root/f'meta/{stage}-rays.rc')
        if stage!='8A':
            for part in ('build','then'):rc(root/f'meta/{stage}-{part}.rc')
        if arms:
            for part in ('batch','weak','uncut'):rc(root/f'meta/{stage}-{part}.rc')
        f=root/('6F'+stage)/'frozen.json';bank=io.read(f)
        assert set(bank)=={f'scan{n}' for n in NS}
        paired={}
        for name in (['connected','overlay'] if stage=='8B' else (['connected','ov_union'] if stage.startswith('8D') else ['connected'])):
            ref=d/'paired'/(name+'-scenes.csv')
            q=io.read(d/'paired'/(name+'-done.json'))
            assert io.sha(f)==q['bank']
            p=rows(io.verified(ref,q['table']))
            assert len(p)==4*count
            if name=='connected':paired={(int(x['scan']),x['arm']):x for x in p}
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
    assert totaldtu==56 and len(sources)==55 and trace==56 and len(records)==204 and weak==136
    return records,dict(renderings=total_pred,official_rows=totaldtu,unique_DTU=len(sources),verified_uncut=trace,
        first_hits=len(records),weak=weak,scans=NS,rays_per_arm=848495,reference='connected')
def close():
    r=folder('R8')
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
        baseline={x['scan']:x['L200'] for x in records if x['arm']=='connected' and x['stage']=='8A'}
        a.update(wins=sum(x['L200']<baseline[x['scan']] for x in group),maxH=max(x['H'] for x in group),
                 hurt=sum(int(x['new']+x['lost']) for x in group),rescue=sum(int(x['rescued']) for x in group))
        if a['chamfer_mm'] is not None: print(a['stage'],a['arm'],*(round(a[k],6) for k in ['L200','maxH','chamfer_mm','cap20','F5','weak_F5']),a['hurt'],a['rescue'])
    table(out/'final.csv',means)
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ['native','virtual','8A','8B','8D1','8D2','6F8A','6F8B','6F8D1','6F8D2','controls','meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml'):
                pack.append(src)
    table(out/'on_disk.csv',big)
    status=dict(**stats,omitted_large_files=len(big),by_scene=io.sha(out/'by_scene.csv'),summary=io.sha(out/'final.csv'),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round8-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

