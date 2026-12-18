"""Offline reconstruction of all R42E tables, requiring the same group lock as scoring.
Do not include a scene twice. Rows for a historical alias are labelled explicitly.
"""
import argparse,csv,io as mem,json,os,sys,time,re,hashlib,tarfile,shutil
from pathlib import Path
from collections import defaultdict
from statistics import mean
import numpy as np
from . import r42_sixinputs as S,r42_sixfit as F,r42_sixseal as seal,r42_sixgeo as G
from . import r42_sixviews as V,r42_sixstats as stats,r42_archive as ar
from .r42_sixinputs import E,W,SIX,SOURCES,io,verified,save,folder
from .r42_geo import ZONES
assert tuple(SIX)==tuple(stats.SCENES)
HERE=Path(__file__)
KEYS=('K','Krebuild','Native','M0','M1','Historical')
def csvread(file):
    with file.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def old_mesh(n,tag,arm):
    root=folder('R'+tag[:2])/tag/f'scan{n}'
    rec=io.read(root/'sealed.json')
    assert rec['scan']==n and rec['stage']==tag and rec['seed']==23
    path=verified(root/'formal.csv',rec['files']['formal.csv'])
    q,=[r for r in csvread(path) if r['arm']==arm]
    assert int(q['seed'])==23
    return q,io.sha(path)
def replay(n,arm,tag,source,key,rec,z):
    q,file=old_mesh(n,tag,source)
    same=q['mesh']==rec['mesh']
    diff={k:float(rec[k])-float(q[k]) for k in ('keep','mean','F1','F5','d2s_keep','s2d_keep')}
    z['mesh-history'].append(dict(scan=n,arm=arm,read_as=key,source=tag,old=file,equal=same,**diff))
    if same:assert max(map(abs,diff.values()))<1.e-6,(n,key,diff)
    if arm=='K':assert same
def geometry(n,h,row,z):
    released=0
    for name in G.STANDARDS+G.EXTRA:
        alias=bool(row['alias'] and name.startswith('Historical-'))
        key=name.replace('Historical-','M0-') if alias else name
        d=G.cell(n,key);meta=ar.chain(d/'ok.json')
        assert meta['scan']==n and meta['key']==key and meta['lock']==h
        a=ar.chain(d/'region.json');s=a['request'];m=row['meshes'][name]
        assert s['mesh']==m['sha'] and s['scan']==n and s['arm']==key and s['seed']==23
        b=io.read(d/'scratch-pack.json');ar.verify(d/'scratch-pack.npz',b['payload'])
        assert b['region']==io.sha(d/'region.json') and b['input']==s['mesh']
        assert b['bytes']>b['compressed'] and len(b['sha'])==3 and b['compressed']==(d/'scratch-pack.npz').stat().st_size
        if not alias:released+=b['bytes']-b['compressed']
        trace=ar.read(ar.verify(d/'output/dtueval-trace.json',a['trace']))
        q=ar.read(d/'verified.json')['row']
        assert trace['metrics_sha256']==io.sha(d/'output/metrics.json')
        assert q['trace_sha']==a['trace'] and q['mesh']==s['mesh'] and q['arm']==key
        assert trace['inputs']['seed']==23 and trace['inputs']['density_mm']==.2
        zones={x['zone']:x for x in a['rows']};assert len(zones)==9
        for l in zones.values():z['regions'].append({**l,'arm':name,'read_as':key})
        assert abs(zones['all']['cd']-q['keep'])<1.e-8
        info=dict(scan=n,arm=name,read_as=key,alias=int(alias),mesh=s['mesh'],cd=q['keep'],
           mean=q['mean'],cap20=q['cap20'],d2s=q['d2s_keep'],s2d=q['s2d_keep'],dAll=q['d2s_mean'],sAll=q['s2d_mean'],
           d20P=q['d2s_bad'],s20P=q['s2d_bad'],F1=q['F1'],F5=q['F5'],P1=q['d2s_F1'],P5=q['d2s_F5'],
           R1=q['s2d_F1'],R5=q['s2d_F5'],common=zones['common']['cd'],fov=zones['fov']['cd'])
        for prefix,direction in (('d','d2s'),('s','s2d')):
            bins=ar.read(d/(direction+'-bins.json'));N=bins['n']
            assert N==q[direction+'_n'] and N==zones['all'][prefix+'_n']
            counts=bins['bins']
            assert sum(x['n'] for x in counts)==N and len(counts)==4
            assert abs(q[direction+'_F1']-100*counts[0]['n']/N)<1.e-8
            assert abs(q[direction+'_F5']-100*(counts[0]['n']+counts[1]['n'])/N)<1.e-8
            for t in counts:
                z['distance-bands'].append(dict(scan=n,arm=name,read_as=key,direction=direction,N=N,
                    fractionP=100*t['n']/N,contribution=t['total_mm']/N,**t))
            info.update({prefix+'_1to5P':100*counts[1]['n']/N,prefix+'_gt5P':100*sum(x['n'] for x in counts[2:])/N,
              prefix+'_gt5mm':sum(x['total_mm'] for x in counts[2:])/N})
        z['geometry'].append(info)
        if name=='K':replay(n,name,'39KFT','Atlas',key,q,z)
        if name=='Historical-grid':replay(n,name,'34TResolvedDTU','native',key,q,z)
        if name=='Historical-official':replay(n,name,'34MTOwnDTU','native',key,q,z)
    return released
def sources(n,r,z):
    w=S.path(n)/'audit'
    q=io.read(w/'source-mesh.json')
    items=csvread(verified(w/'common.csv',q['common']))
    assert len(items)==30
    for k in ('M0','M1'):
        for stage in ['pre_scaled','prior','chart','init_xyz','chart_xyz']:
            group=[a for a in items if a['arm']==k and a['stage']==stage]
            assert sorted(int(x['view']) for x in group)==list(SOURCES)
            for line in group:
                partner,=[x for x in items if x['view']==line['view'] and x['stage']==stage and x['arm']!=k]
                assert all(line[j]==partner[j] for j in ('source_mask','total','common'))
            z['anchor-means'].append(dict(scan=n,arm=k,stage=stage,
                **{j:mean([float(x[j]) for x in group]) for j in ['mae','med','p90','p99','in5','in20','cap']}))
    z['anchor-raw']+=items
    for k in KEYS:
        f=r['models'][k];path=seal.resolve(f)
        count=1016064 if k in ('K','Krebuild','Native') else F.wall.count(path)
        assert count>0
        z['models'].append(dict(scan=n,arm=k,count=count,size=f['bytes'],sha=f['sha'],path=f['path'],
            alias=int(k=='Historical' and r['alias'])))
    notes=io.read(S.path(n)/'historical.json')
    for k,delta in notes['diagnostic'].items():
        z['chart-shift'].append(dict(scan=n,input=k,retrain=notes['retrain'],changed='|'.join(notes['changed']),**delta))

def rays(n,arm,read_as,rec,z):
    info=rec['request'];assert info['scan']==n and info['arm']==read_as
    entries=[];vdata=defaultdict(list)
    for file,h in rec['files'].items():
        if file.endswith('/verified.json'):
            p=V.home(n)/read_as/file
            r=ar.chain(ar.verify(p,h))
            assert r['request']==info
            entries.append(r)
    assert sorted(t['view'] for t in entries)==list(V.fov.ALL)
    for t in entries:
        v=t['view'];a=t['zones']
        assert len(t['metrics'])==3 and set(t['sha'])=={'z','rgb','id','alpha'}
        assert set(t['files'])=={'rgb.png','id.png','error.png'}
        r,=[u for u in t['metrics'] if u['part']=='fg']
        N=r['n']
        assert N==sum(k['pixels'] for k in a) and all(k['omega']==N for k in a)
        assert abs(sum(k['L200'] for k in a)/N-r['L200'])<1.e-6
        assert r['miss']==r['empty']+r['insufficient']
        z['frames'].append(dict(scan=n,arm=arm,read_as=read_as,camera=v,**t['sha']))
        z['views'] += [{**u,'arm':arm,'read_as':read_as} for u in t['metrics']]
        for zone in ZONES:
            parts=[item for item in a if item['zone']==zone]
            count=sum(k['pixels'] for k in parts)
            misses=sum(k['pixels'] for k in parts if k['case'] in (1,2))
            b=dict(N=N,n=count,miss=misses)
            for j in ['L5','L200','H20','repair20','H5','SSE','dark','black','alpha']:
                b[j]=sum(u[j] for u in parts)
            vdata[zone].append(b)
        for case in range(1,8):
            obs=[u for u in a if u['case']==case]
            z['case-rows'].append(dict(scan=n,arm=arm,camera=v,category=case,
                P=100*sum(u['pixels'] for u in obs)/N,L200=sum(u['L200'] for u in obs)/N))
    for zone,items in vdata.items():
        assert len(items)==25
        def avg(k,weight='n',mul=1):
            vals=[mul*q[k]/q[weight] for q in items if q[weight]>0]
            return mean(vals) if vals else None
        z['visibility'].append(dict(scan=n,arm=arm,read_as=read_as,zone=zone,present=sum(b['n']>0 for b in items),
            massP=avg('n','N',100),L200=avg('L200'),L5=avg('L5'),missP=avg('miss','n',100),mse=avg('SSE'),
            L200_contrib=avg('L200','N'),miss_contribP=avg('miss','N',100),damage_contribP=avg('H20','N',100),
            repaired_contribP=avg('repair20','N',100),loss5_contribP=avg('L5','N'),damage5P=avg('H5','n',100),
            darkP=avg('dark','n',100),blackP=avg('black','n',100),alpha=avg('alpha')))
    for part in ('fg','whole','common'):
        x=[q for t in entries for q in t['metrics'] if q['part']==part]
        assert len(x)==25
        r,=[q for q in rec['summary'] if q['part']==part]
        vals={k:mean(t[k] for t in x) for k in ('psnr','ssim','mse','L5','L200','miss_rate')}
        assert all(abs(r[k]-j)<1.e-9 for k,j in vals.items())
        row=dict(scan=n,arm=arm,read_as=read_as,part=part,**vals,missP=vals['miss_rate']*100,
            alpha=mean(t['mean_alpha'] for t in x),within5=mean(100*t['within5']/t['n'] for t in x))
        for k in ('early','late','H5','H20','repair20','early20','late20','empty','insufficient','dark','black','darkhit','bright'):
            row[k+'P']=100*r[k] if r.get(k) is not None else None
        if part=='fg':
            zones=[t for t in z['visibility'] if t['scan']==n and t['arm']==arm]
            assert len(zones)==6 and abs(sum(x['massP'] for x in zones)-100)<1.e-7
            assert abs(sum(x['L200_contrib'] for x in zones)-row['L200'])<1.e-6
            assert abs(sum(x['miss_contribP'] for x in zones)-row['missP'])<1.e-6
            assert abs(sum(x['damage_contribP'] for x in zones)-row['H20P'])<1.e-6
        z['heldout'].append(row)
def images(n,h,row,z):
    root=V.home(n);info=ar.chain(root/'readback.json')
    assert info['scan']==n and info['lock']==h and info['exact']==info['consistent']==50
    inputs=ar.read(ar.verify(root/'request.json',info['request']))
    assert inputs['lock']==h and inputs['keys']==G.viewarms(row)
    assert ar.verify(root/'camera-evidence.json',inputs['cameras'])
    guard=csvread(root/'paired-guard.csv');z['guard']+=guard
    t=ar.read(root/'panels.json');assert t['lock']==h and set(map(int,t['files']))==set(V.PANELS)
    for view,group in t['files'].items():
        assert set(group)==set(inputs['keys']+['real'])
        for name,files in group.items():
            for f,sha in files.items():ar.verify(root/'panels'/f'v{int(view):02d}'/name/f,sha)
    for a in KEYS:
        key='M0' if a=='Historical' and row['alias'] else a
        rec=ar.chain(root/key/'verified.json')
        assert rec['request']['lock']==h and rec['views']==25
        assert rec['request']['model']==row['models'][a]['sha']
        rays(n,a,key,rec,z)
        for part in ('fg','common','cropped'):
            items=[l for l in guard if l['part']==part and l['arm']==key]
            if part!='cropped':assert len(items)==25
            if not items:continue
            out=dict(scan=n,arm=a,read_as=key,base=V.parent(key),part=part,cameras=len(items))
            for k in ['good5','damage5','repair5','good20','damage20','repair20']:
                out[k+'P']=100*mean(int(l[k])/int(l['n']) for l in items)
            z['paired'].append(out)
    return info['views']
def sample_check():
    stats.assert_test()
    assert stats.SCENES==SIX and len(ZONES)==6
    q=[dict(scan=n,arm=k,part='fg',L200=float(n)) for n in SIX for k in KEYS]
    assert len(list(stats.contrasts(q,'fg',stats.IPAIRS,['L200'])))==len(stats.IPAIRS)
    print('TABLE_TEST42E',len(q),len(stats.GPAIRS),len(stats.IPAIRS),len(ZONES),flush=True)
def collect(h):
    book=seal.read(h);z=defaultdict(list);released=0;count=0;geos=0
    for n in SIX:
        row=book['scenes'][str(n)]
        for kind in ('models','meshes','details','logs'):
            for f in row[kind].values():seal.resolve(f)
        sources(n,row,z);released+=geometry(n,h,row,z);count+=images(n,h,row,z)
        geos+=len(G.geoarms(row))
        print('READ42E',n,row['alias'],count,geos,released,flush=True)
    z['contrasts']=stats.compare(z)
    for t in ('prior','chart','init_xyz','chart_xyz','pre_scaled'):
        inputs=[x for x in z['anchor-means'] if x['stage']==t]
        z['contrasts']+=list(stats.contrasts(inputs,'source-'+t,[('M0','M1')],['mae','med','p90','p99','cap']))
    for pair in [('M1','M0'),('Native','K'),('Krebuild','K')]:
        group=[t for t in z['paired'] if t['arm']==pair[0] and t['part']=='fg']
        assert len(group)==6 and all(t['base']==pair[1] for t in group)
    for t in z['contrasts']:
        if t['status']=='ok':assert abs(t['diff']-t['test_avg']+t['base_avg'])<1.e-8
    assert count*2==(geos-6)*25
    return z,dict(scenes=len(SIX),actual_meshes=geos,actual_images=count,alias_rows='Historical if alignment is identical, never an additional scene',
                  released=released,hash_count=len(ar.cache),metric_rows=len(z['contrasts']),unavailable=sum(t['status']!='ok' for t in z['contrasts']))

def write(path,data):
    assert path.resolve()==path and (E in path.parents or W/'milestones' in path.parents)
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():assert path.read_bytes()==data
    else:
        temp=path.with_name(path.name+'.build-'+str(time.time_ns()))
        with temp.open('xb') as f:f.write(data)
        os.link(temp,path);temp.unlink()
    return io.sha(path)
def emit(z,counts,h,tag):
    assert re.fullmatch('[A-Za-z0-9]+',tag)
    root=E/'analysis'/tag
    sigs={}
    for name,rows in sorted(z.items()):
        assert rows and re.fullmatch('[a-z-]+',name)
        sigs[name]=write(root/(name+'.csv'),ar.table(rows))
    doc=dict(lock=h,tag=tag,stats=io.sha(Path(stats.__file__)),book=io.sha(HERE),files=sigs,counts=counts,
            order='test minus base, 6 scenes of equal weight',bootstrap='6**6 exact percentile pairs',signs=64,
            release='previously seen transfer, never model selection',written={k:len(v) for k,v in z.items()})
    key=save(root/'complete.json',doc)
    print('TABLES42E',tag,key,counts,flush=True)
    for key in ['geometry','heldout']:
        data=[r for r in z[key] if key=='geometry' or r['part']=='fg']
        for arm in (G.STANDARDS+G.EXTRA if key=='geometry' else KEYS):
            r=[v for v in data if v['arm']==arm];assert len(r)==6
            cols=['cd','mean','common','F1','F5'] if key=='geometry' else ['L5','L200','missP','psnr','ssim','H20P']
            print('MEAN42E',arm,*[round(mean(t[k] for t in r),7) for k in cols],flush=True)
    return root
def bundle(root):
    # Hash every member on write and readback. No large raw checkpoint, model
    # or score image is deleted, moved or recopied; the index points to them.
    info=io.read(root/'complete.json')
    for k,digest in info['files'].items():ar.verify(root/(k+'.csv'),digest)
    seen=set();paths=[]
    for parent in (E,W/'logs',W/'reports'):
        for path,dirs,files in os.walk(parent,followlinks=False):
            p=Path(path)
            if parent!=E:dirs[:]=[]
            else:
                dirs[:]=[d for d in dirs if d not in ('ptx','__pycache__','indexptx','work','native','sparse','pointmaps','images','.git') and not (p/d).is_symlink()]
            for name in files:
                f=p/name
                if parent!=E and not name.startswith('42E-'):continue
                if f.is_symlink() or f.suffix not in ('.json','.csv','.log','.sh','.txt','.rc','.jsonl','.sha256'):continue
                if parent==E and 'analysis' in f.relative_to(E).parts[:1] and root not in f.parents:continue
                if not f.is_file() or f.stat().st_size>40*1024**2:continue
                paths.append(ar.safe(f))
    for rev in sorted((W/'src').iterdir()):
        if not re.fullmatch('[a-f0-9]{9}',rev.name) or rev.is_symlink():continue
        files=list((rev/'experiments').glob('r42_six*.py'))
        if not files:continue
        paths.append(ar.safe(rev/'source-commit.txt'))
        for f in files:
            h=ar.hexd(f)
            if h not in seen:paths.append(ar.safe(f));seen.add(h)
    final=W/'milestones'/('round42E-'+root.name+'.tar.gz');final.parent.mkdir(exist_ok=True)
    assert final==final.resolve() and not final.exists()
    manifest={};temp=final.with_suffix('.tmp'+str(time.time_ns()))
    with tarfile.open(temp,'x:gz',compresslevel=4) as t:
        def put(name,data):
            assert name not in manifest and '..' not in Path(name).parts and not Path(name).is_absolute()
            f=tarfile.TarInfo(name);f.size=len(data);f.mode=0o440;t.addfile(f,mem.BytesIO(data))
            manifest[name]=[hashlib.sha256(data).hexdigest(),len(data)]
        for file in sorted(set(paths)):
            rel=file.relative_to(W).as_posix();data=file.read_bytes()
            if file in ar.cache:assert ar.cache[file]==[hashlib.sha256(data).hexdigest(),len(data)]
            put(rel,data)
        put('audit/artifacts.json',json.dumps({str(p.relative_to(W)):v for p,v in ar.cache.items()},sort_keys=True).encode())
        put('audit/members.json',json.dumps(manifest,sort_keys=True).encode())
    with tarfile.open(temp,'r:gz') as t:
        back={}
        for ent in t:
            assert ent.isfile() and ent.name not in back
            data=t.extractfile(ent).read()
            back[ent.name]=[hashlib.sha256(data).hexdigest(),len(data)]
        assert back==manifest
    os.link(temp,final);temp.unlink()
    h=ar.hexd(final);write(final.with_suffix('.sha256'),(h+'  '+final.name+'\n').encode())
    print('ARCHIVE42E',final.name,len(manifest),len(ar.cache),final.stat().st_size,h,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['test','collect','bundle'])
    p.add_argument('--seal');p.add_argument('--tag')
    a=p.parse_args()
    if a.action=='test':sample_check()
    else:
        assert a.seal and a.tag
        data,counts=collect(a.seal)
        root=emit(data,counts,a.seal,a.tag)
        if a.action=='bundle':bundle(root)
