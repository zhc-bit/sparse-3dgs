"""Round 10 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_score import summarise,folder,NS,IDS,table
from .r7_audit import resolve_source

PROTOCOL={
'10A':('wide ring wide_mid low grey_mid reflect_mid union',20,10),
'10C1':('seam_clip base_clip base_back ratio ratio_clip ratio_back seam',24,10),
'10B':('flat plane chosen combined flat_raw strict',20,9),
'10B2':('cvwidth confidence gap random601 random607 random613 anywidth allcombined cvcombined',24,10),
'10C2':('seam512 seam_flat seam_combined seam_all seam_cv cross_flat cross_chosen full_union seam_chosen seam_donly',32,11),
'10D':('a_conf a_jump a_smooth a_rand601 a_rand607 a_rand613',24,7)}
PAIRS={
 '10A':'direct native504 wide blend ov_union',
 '10C1':'native504 direct ring wide blend ov_union',
 '10B':'direct donly blend native504 ov_union',
 '10B2':'direct donly flat chosen blend',
 '10C2':'seam512 direct seam_all seam_clip blend ov_union',
 '10D':'direct cvwidth flat blend'}
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def log(root):
    for label in ['10Afront-0','10Afront-1','test-25da7d0-24','test-25da7d0-37','edge-test','10B-response']:
        rc(root/'meta'/(label+'.rc'))
    for n in (24,37):
        rec=io.read(root/'evalcheck/25da7d0'/f'scan{n}/validation.json')
        assert rec['exact'] and rec['measured']==rec['reference']
    total_pred=0
    for n in NS:
        d=root/'front'/f'scan{n}'
        rec=io.read(d/'sealed.json')
        assert set(rec['frames'])==set('repeat wide low grey reflect'.split())
        for fn,r in rec['frames'].items():
            io.verified(d/(fn+'.npz'),r['file']);total_pred+=1
            assert io.read(io.verified(d/(fn+'.json'),r['identity']))['data']==r['file']
        for i in IDS:
            v=rec['geometry']['sources'][str(i)]
            assert v['exact']
            for p in ('grey','reflect'):io.verified(d/f'{p}{i}.png',v[p])
        for stage,name,key in [('10C1','masks','mask'),('10C2','selection','selection'),
                             ('10B','tests','tests'),('10B2','choices','selections'),('10D','choices','selections')]:
            d=root/stage/f'scan{n}'
            row=io.read(d/'sealed.json');io.verified(d/(name+'.npz'),row[key])
            if stage=='10B':
                for k,h in row['indices'].items():io.verified(d/(k+'-index.npz'),h)
            if stage in ('10B2','10D'):
                q=row['match']
                for name in q['trials']:
                    if name in row['stats']:assert row['stats'][name]['faces']==sum(q['same_counts'])
    assert total_pred==20
    d0=root/'10B/replay'
    replay=io.read(d0/'verified.json');assert replay['bank']==io.sha(root/'6F10B/frozen.json')
    for name,h in replay['files'].items():io.verified(d0/name,h)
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
        assert h["parents"]==(["native504","direct","wide"] if stage=="10A" else PAIRS[stage].split()[:3]),stage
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
    assert totaldtu==180 and len(sources)==180 and trace==180 and len(records)==576 and weak==228
    # Reuse weak metrics on a strictly equal scene and mesh digest only.
    weakmap={(v['scan'],v['mesh']):v for v in records if v['weak_F5'] is not None}
    for v in records:
        w=weakmap.get((v['scan'],v['mesh']))
        if w is not None and v['weak_F5'] is None:
            for field in w:
                if field.startswith('weak_'):v[field]=w[field]
    return records,dict(renderings=total_pred,official_rows=totaldtu,unique_DTU=len(sources),verified_uncut=trace,
        first_hits=len(records),weak=weak,scans=NS,rays_per_arm=848495,reference='direct')
def close():
    r=folder('R10')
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
        baseline={x['scan']:x['L200'] for x in records if x['arm']=='direct' and x['stage']=='10A'}
        a.update(wins=sum(x['L200']<baseline[x['scan']] for x in group),maxH=max(x['H'] for x in group),
                 hurt=sum(int(x['new']+x['lost']) for x in group),rescue=sum(int(x['rescued']) for x in group))
        if a['chamfer_mm'] is not None: print(a['stage'],a['arm'],*(round(a[k],6) if a[k] is not None else None for k in ['L200','maxH','chamfer_mm','cap20','F5','weak_F5']),a['hurt'],a['rescue'])
    table(out/'final.csv',means)
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ['front','evalcheck',*PROTOCOL,*['6F'+g for g in PROTOCOL],'controls','meta','inbox','source','logs']:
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
    dst=m/'round10-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

