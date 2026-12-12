"""Round 7: require complete scene/seed ledgers and archived exact distance traces."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_score import summarise,folder,NS,IDS,table
from .r7_audit import resolve_source

PROTOCOL={'7C':('clean A0 g512 guarded512 unguarded512 pure512 addition',11,9),
          '7D':('frontier connected cross noveto rawadd',8,8),
          '7E':('rawadd401 connected401 noveto401',11,5)}
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def log(root):
    for stage in ('7C-ray','7C-weak','7D-build','7D-weak','7E-build','7E-weak','7B-eval','7A-score'):
        rc(root/'meta'/(stage+'.rc'))
    nB=0
    for size in (256,512,1024):
        for n in NS:
            d=root/f'7B/{size}/scan{n}';rc(d/'run.rc')
            rec=io.read(d/'sealed.json')
            for cid in IDS:io.verified(d/f'view{cid}.npz',rec['files'][str(cid)])
            nB+=1
    a=io.read(root/'7A/complete.json')
    assert a['rows']==24
    io.verified(root/'7A/all.csv',a['metrics'])
    for x in rows(root/'7A/all.csv'):
        p=io.verified(Path(x['source']),x['sha'])
        if int(x['seed'])!=23:rc(p.parent.parent/'score.rc')
    assert len(rows(root/'7A/all.csv'))==24
    d0=root/'7C/input-score';info=io.read(d0/'complete.json')
    for file,key in [('counts.csv','count_sha'),('cost.csv','loss_sha')]:io.verified(d0/file,info[key])
    records=[];totaldtu=0;trace=0;weak=0
    for stage,(arms,count,nweak) in PROTOCOL.items():
        d=root/stage
        bank=io.read(root/('6F'+stage)/'frozen.json')
        assert set(bank)=={f'scan{n}' for n in NS}
        for n in NS:
            k=f'scan{n}';base=d/k
            for name in ('build','eval'):rc(base/(name+'.rc'))
            check=io.read(base/'eval/complete.json')
            assert check['bank']==io.sha(root/('6F'+stage)/'frozen.json') and len(bank[k])==count
            io.verified(base/'eval/metrics.csv',check['scores'])
            io.verified(base/'eval/all.npz',check['arrays'])
            for key,p in bank[k].items():
                io.verified(Path(p['path']),p['sha'])
        wk=rows(d/'weak/weak.csv')
        assert len(wk)==4*nweak
        weak+=len(wk)
        keyed={(int(x['scan']),x['arm']):x for x in wk}
        assert len(keyed)==len(wk)
        for x in wk:assert bank['scan'+x['scan']][x['arm']]['sha']==x['mesh_sha']
        assert len(rows(d/'uncut/all.csv'))==4*len(arms.split())
        io.verified(d/'uncut/all.csv',io.read(d/'uncut/complete.json')['file'])
        data=rows(d/'scenes.csv')
        assert len(data)==4*count
        for x in data:
            n=int(float(x['scan']));k=f'scan{n}';name=x['arm']
            assert x['sha']==bank[k][name]['sha']
            features={field:float(x[field]) if x[field] else None for field in
              ['n','L5','L20','L50','L100','L200','H','Hgood','rescued','new','lost','miss','miss2hit','hit2miss','before','after','within5','weakL']}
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
                    totaldtu+=1
                rec=io.read(source/'metrics.json');metric=io.sha(source/'metrics.json')
                assert rec['inputs']['mesh']==x['sha']
                val=io.read(d/'uncut'/name/k/'verified.json')['row']
                assert val['mesh']==x['sha'] and val['trace_sha']==io.sha(source/'dtueval-trace.json')
                assert abs(val['keep']-rec['chamfer_mm'])<1.e-10
                trace+=1
                features.update({field:float(rec[field]) for field in ['accuracy_mm','completeness_mm','chamfer_mm']})
                features.update({field:float(val[field]) for field in ['cap20','cap50','F1','F5','F10','d2s_bad','s2d_bad']})
            records.append(dict(stage=stage,arm=name,scan=n,mesh=x['sha'],score=metric,**features))
    assert totaldtu==52 and trace==60 and len(records)==120 and weak==88
    return records,dict(input_predictions=nB,seed23_reuse=8,repeat_DTU=16,new_DTU=totaldtu,verified_uncut=trace,
              first_hits=len(records),weak=weak,scans=NS,rays_per_arm=848495)
def close():
    r=folder('R7')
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
        baseline={x['scan']:x['L200'] for x in records if x['arm']=='clean' and x['stage']=='7C'}
        a.update(wins=sum(x['L200']<baseline[x['scan']] for x in group),maxH=max(x['H'] for x in group),
                 hurt=sum(int(x['new']+x['lost']) for x in group),rescue=sum(int(x['rescued']) for x in group))
        if a['chamfer_mm'] is not None: print(a['stage'],a['arm'],*(round(a[k],6) for k in ['L200','maxH','chamfer_mm','cap20','F5','weak_F5']),a['hurt'],a['rescue'])
    table(out/'final.csv',means)
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ['7A','7B','7C','7D','7E','6F7C','6F7D','6F7E','controls','meta','inbox','source','logs']:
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
    dst=m/'round7-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

