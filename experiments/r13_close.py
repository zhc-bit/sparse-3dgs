"""Round 13 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r12_exact import measure
from .r13_active import catalog
STAGES=['13A','13B','13C1','13C2','13D2']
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
def profile(n,t,paths,sample):
    q=max(paths,key=lambda x:float(x['score']))
    usable=correct=wrong=neighbor=gray=0
    if sample:
        for z in sample:
            if float(z['pixels']):continue
            usable+=int(z['usable']=='True')
            correct+=int(z['correct']=='True')
            wrong+=int(z['wrong']=='True')
            neighbor+=int(z['correct']=='True' and z['texture']=='neighbor')
            gray+=int(z['correct']=='True' and z['texture']=='gray')
    return dict(scan=n,root=t.get('root_id',t['ix']),offset=t.get('offset_mm',0),
        score=float(q['score']),area=max(float(l['paired']) for l in paths),
        exact=max(int(l['exact_area']) for l in paths),upper=max(int(l['n0']) for l in paths),
        upper1=max(int(l['n1']) for l in paths),hit=int(q['chosen0']) if float(q['score'])>0 else 0,
        pass1=int(q['chosen1']) if float(q['score'])>0 else 0,usable=usable,correct=correct,wrong=wrong,neighbor=neighbor,gray=gray)
def roots(n,out,profiles):
    r=folder('R12')
    src=r/'12C2'/f'scan{n}';a=io.read(src/'sealed.json')
    d=r/'12D'/'short'/f'scan{n}';m=io.read(d/'sealed.json')
    for rank in [0,1]:
        p=r/'12C3R'/f'scan{n}'/f'rank{rank}';s=io.read(p/'sealed.json')
        for k,h in s['files'].items():
            f='task'+k;z=io.read(io.verified(p/f/'verified.json',h))
            g=[l for l in rows(io.verified(p/f/'tested.csv',z['scores'])) if l['source']==l['start'] and not l['family'].startswith('long')]
            assert len(g)==50
            t=io.read(io.verified(src/f/'joint.json',a['files'][k]))['task']
            q,data=inspect_images(d/f,m['files'][k]);assert max(g,key=lambda x:float(x['score']))['name']==q['name']
            profiles.append(profile(n,t,g,data))
    for root in [x['ix'] for x in a['rows']]:
        choices=[x for x in profiles if x['scan']==n and x['root']==root]
        for method in ['flat','min-nonzero','area','score','best-possible']:
            alts=[x for x in choices if (method!='flat' or x['offset']==0) and (method!='min-nonzero' or x['offset']!=0)]
            pick=None
            if alts:
                pick=max(alts,key=lambda x:(x[dict(flat='score',area='area',score='score',**{'best-possible':'upper'}).get(method,'score')] if method!='min-nonzero' else 0,-abs(x['offset']),-x['offset']))
            row={k:(pick[k] if pick else 0) for k in ['offset','score','area','exact','hit','pass1','usable','correct','wrong','neighbor','gray']}
            out.append(dict(scan=n,root=root,method=method,present=int(bool(pick)),possible=int(any(x['upper'] for x in alts)),**row))
def close():
    r=folder('R13');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    for st in STAGES+['gpu-observe']:rc(r/f'meta/{st}.rc')
    assert int((r/'meta/13D.rc').read_text())==1
    patches=[];profiles=[];scale=[];trace=[];cases=[];test=[];allroots=[];new=0
    for n in NS:
        scene=f'scan{n}'
        for rank in (0,1):
            d,b,c,h,q=[r/st/scene/f'rank{rank}' for st in STAGES]
            sd,sb,sc,sh,sq=[io.read(x/'sealed.json') for x in (d,b,c,h,q)]
            assert io.read(io.verified(d/'planned.json',sd['plan']))['ids']==[x['ix'] for x in sd['rows']]
            for x in sd['rows']:
                i=str(x['ix']);src=d/('task'+i)
                t=io.read(io.verified(src/'joint.json',sd['files'][i]))
                for j,k in enumerate(['E','B']):
                    a=patch(src/k,t['checks'][k])
                    assert a['task']==t['task'] and a['isolated']==x['guard'][j]
                    patches.append(dict(scan=n,ix=i,mode=k,root=x['root_id'],offset=x['offset_mm'],guard=a['isolated'],
                         ideal=bool(a['ideal']),cert=x['cert'],area=a['area_mm2'],max_stretch=x['shape'][k]['max_stretch'],
                         entry=x['shape'][k]['entry'],peak=x['shape'][k]['peak'],fail=' '.join(a['failures'])))
            for k,h0 in sb['files'].items():
                p=b/f'task{k}';z=io.read(io.verified(p/'verified.json',h0))
                for fn,sha in z['files'].items():io.verified(p/fn,sha)
                g=rows(p/'tested.csv');assert len(g)==50
                tr=io.read(p/'traces.json')
                for l in g:
                    for field,val in measure(l,tr[l['name']]).items():assert abs(float(l[field])-val)<1.e-6
                imgs=inspect_images(p/'read',z['files']['read/verified.json'])[1] if z['possible'] else []
                profiles.append(profile(n,z['task'],g,imgs))
            for k,h0 in sc['files'].items():
                p=c/f'task{k}';z=io.read(io.verified(p/'verified.json',h0))
                for fn,sha in z['files'].items():io.verified(p/fn,sha)
                scale.extend(z['summary'])
            assert sh['source']==io.sha(b/'sealed.json')
            for fn,h0 in sh['files'].items():trace.extend(rows(io.verified(h/fn,h0)))
            active,src=catalog(n,rank)
            planned=io.read(io.verified(q/'planned.json',sq['plan']))
            assert planned['cases']=={k:z for k,z,*_ in active} and src==sq['source']
            new+=sq['new_reads']
            for key,reg,*_ in active:
                links={}
                if 'motion' in reg['policy']:
                    z=io.read(io.verified(q/key/'verified.json',sq['files'][key]));assert z['reg']==reg
                    links=z['links']
                else:assert key not in sq['files']
                for method in ['approx','area','motion']:
                    link=links.get(method);rec=[]
                    if link:
                        d0=Path(link['path']);assert r in d0.resolve().parents
                        im,rec=inspect_images(d0/'read',link['read'])
                        pred=reg['policy'][method]
                        assert im['name']==pred['name'] and im['frames']==[int(float(pred[k])) for k in ('first','last')]
                        if 'cal' in link:
                            f=d0/'cal';y=io.read(io.verified(f/'verified.json',link['cal']));assert y['source']==link['read']
                            io.verified(f/'calibration.npz',y['calib']);assert len(rows(io.verified(f/'results.csv',y['scores'])))==288
                        test.extend(dict(policy=method,action=key,**rr) for rr in rec)
                    raw=[z for z in rec if not float(z['pixels'])]
                    cases.append(dict(scan=n,action=key,method=method,root=reg['task'].get('root_id',reg['task']['ix']),
                        offset=reg['task'].get('offset_mm',0),factor=reg['factor'],selected=int(bool(link)),total=8,
                        usable=sum(x['usable']=='True' for x in raw),correct=sum(x['correct']=='True' for x in raw),
                        wrong=sum(x['wrong']=='True' for x in raw),neighbor=sum(x['texture']=='neighbor' and x['correct']=='True' for x in raw)))
        roots(n,allroots,profiles)
        print('DONE',n,len(patches),len(profiles),len(scale),len(trace),len(cases),new,flush=True)
    assert len(patches)==2370 and len(profiles)==75 and len(scale)==462 and len(trace)==19785 and len(cases)==73*3 and new==49
    assert len(allroots)==237*5
    for k in ['flat','min-nonzero','area','score','best-possible']:
        t=[x for x in allroots if x['method']==k]
        print('ROOT',k,sum(x['present'] for x in t),sum(x['possible'] for x in t),sum(x['hit']>0 for x in t),
               sum(x['pass1']>0 for x in t),*[sum(x[v0] for x in t) for v0 in ['usable','correct','wrong','neighbor','gray']])
    for k in ['approx','area','motion']:
        t=[x for x in cases if x['method']==k]
        print('ACTIVE',k,len(t),*[sum(x[v0] for x in t) for v0 in ['selected','usable','correct','wrong','neighbor']])
    for key in ['entry','peak','max_stretch']:
        print('SHAPE',key,np.round(np.percentile([x[key] for x in patches],[50,95,100]),3))
    blocks=dict(actions=patches,profiles=profiles,scales=scale,trace=trace,choices=cases,images=test,roots=allroots)
    for name,x in blocks.items():table(out/(name+'.csv'),x)
    stats=dict(counts={k:len(v) for k,v in blocks.items()},new=new,scans=NS,video=False,holdout_scenes_opened=0,
        tables={name:io.sha(out/(name+'.csv')) for name in blocks})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in [*STAGES,'13D','meta','inbox','source','logs']:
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
    dst=m/'round13-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

