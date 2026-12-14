"""R34. Full stage and mesh re-verification, scene-paired statistics and recovery evidence.
--pre accepts already closed groups only and never needs transfer labels. Final closure is strict.
"""
from .r34_photo import *
from .r34_transfer import STAGES
from .r33_close import compare, rows, closed, group, average, digest as digest_bytes
import argparse,json,csv,tarfile,io as bio
from collections import defaultdict, Counter
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
BAD='34BNominate 34EPrime 34EProbe 34EProbeFirst 34G 34S 34SProbe 34SLoad1 34SLoad2 34SLoadAll'.split()
SKIPPED=('34EField 34EFieldFirst 34EResponse 34EResponseFirst 34ESolve 34ESolveFirst '
 '34GCache 34GDTU 34GFull 34GGrid 34PS 34PSCache 34PSDTU 34PSFull 34PSGrid '
 '34SCache 34SDTU 34SFull 34SGrid').split()
FAILED={**dict.fromkeys(BAD,1),**dict.fromkeys(SKIPPED,71)}
RECOVERED={'34E'+k for k in ('Probe','Response','Field','Solve')}
REQUIRED=('34EInput 34EPrimeR 34EFull 34MFull 34ResolvedDTU 34KDTU 34KStandalone '
 '34Zone 34TSnapshot 34SCheck1 34SCheck2 34PAFull 34PADTU 34PBFull 34GrFull').split()
FINAL=('34PBDTU 34QADTU 34QBDTU 34GrDTU 34SrDTU 34PSrDTU 34STDTU 34STCheckAll 34SCheckAll 34TSeal '
 '34SrFull 34PSrFull 34STFull 34TResolvedDTU 34TWideDTU 34MTOwnDTU 34MTFull 34ETFull 34TFull 34TZone '
 '34STCache 34TCache 34PSrCache 34QBCache 34UVSeal 34UFull 34UDTU 34UCache 34VFull 34VDTU 34VCache 34WFFull 34WDFull 34WFDTU 34WDDTU 34WFCache 34WDCache').split()
def stats(D,add,pre):
    bank=defaultdict(list);existing=set()
    for tag in ['formal','full']:
        for x in D[tag]:
            part=x.get('part');k=x['stage_name']+'/'+x['arm']
            bank[tag,part,k].append(x);existing.add(x['stage_name'])
    def paired(ds,src,field,part,A,B):
        def select(a):
            p,k=a.split('/');rr=bank[ds,part,a]
            return {int(n):average(g,field) for (n,),g in group(rr,['scan'])}
        if pre and (A.split('/')[0] not in existing or B.split('/')[0] not in existing):return
        a=select(A);b=select(B);ns=tuple(sorted(a));assert ns==tuple(sorted(b)) and ns in (DEV,TRANSFER),(ds,src,A,B,a,b)
        if ds=='full':
            assert len(bank[ds,part,A])==len(bank[ds,part,B])==len(ns)*4
        r=compare([a[i] for i in ns],[b[i] for i in ns])
        add('paired',src,dict(data=ds,domain=part,split='dev' if ns==DEV else 'transfer',field=field,
           A=A,B=B,scene_order=' '.join(map(str,ns)),**r))
    for (s,k),a in group(D['formal'],('stage_name','arm')):
        n=len(a);assert n in (4,6) and len({x['scan'] for x in a})==n
        add('surface',s,dict(arm=k,scenes=n,**{f:average(a,f) for f in ('keep','mean','cap20','F1','F5','d2s_keep','s2d_keep')}))
    for (s,k,p),a in group(D['full'],('stage_name','arm','part')):
        ns=len({x['scan'] for x in a});assert ns in (4,6) and len(a)==4*ns,(s,k,p,ns,len(a))
        assert all({int(r['camera']) for r in v}=={23,24,26,27} for key,v in group(a,['scan']))
        add('photos',s,dict(arm=k,part=p,scenes=ns,**{f:average(a,f) for f in ('psnr','ssim','L5','L20','L200','mean_alpha','render_seconds')},
            miss_percent=100*sum(int(i['miss']) for i in a)/sum(int(i['n']) for i in a)))
    def cross(A,B,parts=('fg',),formal=True):
        for suffix,ds,fields in [('Full','full','L5 L200 psnr ssim'),('DTU','formal','keep mean cap20 F1 F5 d2s_keep s2d_keep')]:
            if not formal and ds=='formal':continue
            name=lambda x:x.split('/')[0]+suffix+'/'+x.split('/')[1]
            for b in B:
                for part in (parts if ds=='full' else [None]):
                    for f in fields.split():paired(ds,'intervene',f,part,name(A),name(b))
    def keys(s,names):return [s+'/'+k for k in names.split()]
    for src,base,ap,wide,m,s,wm in [('34E','34A','34Resolved','34AWide','34M','34Sr','34MWide'),
                       ('34ET','34T','34TResolved','34TWide','34MT','34ST','34TWide')]:
        def photo(k,bs,parts):
            for b in bs:
                for part in parts:
                    for f in 'L5 L200 psnr ssim'.split():paired('full','image',f,part,k,b)
        def mesh(k,bs):
            for b in bs:
                for f in 'keep mean cap20 F1 F5 d2s_keep s2d_keep'.split():paired('formal','distance',f,None,k,b)
        fs=src+'Full';fb=base+'Full';dr=ap+'DTU';dw=wide+'DTU'
        photo(fs+'/bothrgb',keys(m+'Full','native shared')+[s+'Full/s2',fb+'/bothrgb']+
              keys(fs,'raw middle simple single forwrgb centrgb noorgb static plainrgb multirgb'),
              ['fg','core','whole','inner','outer'])
        photo(fb+'/bothrgb',keys(fb,'raw middle forwrgb simple')+keys(m+'Full','native shared'),['fg','inner','outer'])
        mesh(dr+'/jointly',keys(dr,'native shared raw middle recheck direct forward noopt center')+[s+'DTU/s2'])
        mesh(dw+'/jointly',keys(dw,'raw middle recheck direct forward noopt center')+keys(wm+'DTU','native shared'))
        if src=='34E':
            mesh('34EWideDTU/jointly',keys('34MWideDTU','native shared')+keys('34EWideDTU','forward')+keys(dw,'jointly'))
        else:
            mesh(dw+'/ejointly',keys(dw,'native shared jointly eforward'))
    for a,b in [('34PB/FieldFit',keys('34PB','FieldFix SmallFit WideFit LocalFit LocalFix Reflect Single')+
        keys('34PA','MidFit DAFit CrossFit')+keys('34QA','Self Dense Cover NoCover Mean Shift')+keys('34QB','Early Late')),
        ('34Gr/Band',keys('34Gr','Chart Peak Mass Unit Multi Only Shift')),
        ('34PA/DAFit',keys('34QB','DASelf DAReflect DAMean')+keys('34PA','DAFix')),
        ('34PA/CrossFit',keys('34PA','CrossFix DAFit')),('34PA/MidFit',keys('34PA','MidFix CrossFit')),
        ('34PA/CrossFix',keys('34PA','DAFix')),('34PA/MidFix',keys('34PA','CrossFix')),
        ('34PSr/StereoFit',keys('34PSr','StereoFix')+['34PA/DAFit','34Sr/s2','34PB/FieldFit']),
        ('34K/Nstrat',['34K/Nrandom']),('34K/Sstrat',['34K/Srandom'])]:
        cross(a,b)
    for stage in ('34D25','34D75'):
        cross(stage+'/joint',keys(stage,'regular random opacity mass exchange'))
    for stage in ('34L25','34L75'):
        cross(stage+'/ordered',keys(stage,'uniform localmass cover'))
    cross('34B/effective',keys('34B','equal pivot owner certified'),formal=False)
    for a,b in [('FieldFit',['34V/Self','34V/Mean','34V/Shift','34U/Reflect','34U/FieldFix','34U/MidFit']),
           ('DAFit',['34U/DAFix','34V/DAReflect','34V/DASelf']),
           ('CrossFix',['34U/DAFix']),('MidFix',['34U/CrossFix']),('FieldFix',['34U/MidFix']),
           ('CrossFit',['34U/DAFit','34U/CrossFix']),('MidFit',['34U/CrossFit','34U/MidFix'])]:
        cross('34U/'+a,b)
    for w,src in [('34WF','34PB/FieldFit'),('34WD','34PA/DAFit')]:
        cross(src,keys(w,'Bound Expected1 Expected4 Interval1 Interval4 Risk1 Risk4'))
        cross(w+'/Bound',keys(w,'Expected1 Expected4 Interval1 Interval4 Risk1 Risk4'))
    def interaction(ds,m,r,ns,names):
        keys=[]
        for k in names:
            tag,arm=k.split('/')
            if pre and tag+('Full' if ds=='full' else 'DTU') not in existing:return
            a=tag+('Full' if ds=='full' else 'DTU')+'/'+arm
            u=bank[ds,'fg' if ds=='full' else None,a]
            g={int(v):average(t,m) for (v,),t in group(u,['scan'])}
            assert set(g)==set(ns),(m,k,ns,g)
            keys.append(np.asarray([g[j] for j in ns]))
        A,B,C,E=keys
        val=compare(A-B,C-E)
        add('interactions',r,dict(data=ds,field=m,arms=' '.join(names),scene_order=' '.join(map(str,ns)),**val))
    for ds,metrics in [('full','L5 L200 psnr ssim'),('formal','keep mean F1 F5 d2s_keep s2d_keep')]:
        for field in metrics.split():
            for src,ns,cases in [('dev',DEV,dict(self=['34QB/DASelf','34PA/DAFit','34QA/Self','34PB/FieldFit'],
               reflect=['34QB/DAReflect','34PA/DAFit','34PB/Reflect','34PB/FieldFit'],
               fixed=['34PA/DAFix','34PA/DAFit','34PB/FieldFix','34PB/FieldFit'])),
               ('transfer',TRANSFER,dict(self=['34V/DASelf','34U/DAFit','34V/Self','34U/FieldFit'],
               reflect=['34V/DAReflect','34U/DAFit','34U/Reflect','34U/FieldFit'],
               fixed=['34U/DAFix','34U/DAFit','34U/FieldFix','34U/FieldFit']))]:
                for k,names in cases.items():interaction(ds,field,src+'_'+k,ns,names)

def bundle(version,pre=False):
    r=home();dest=r/(('check-' if pre else 'closure-')+'v'+str(version));dest.mkdir(exist_ok=False)
    rc={f.stem:int(f.read_text()) for f in (r/'meta').glob('34*.rc') if not f.stem.startswith('34Close')}
    actual={k:v for k,v in rc.items() if v}
    assert not (set(actual.items())-set(FAILED.items())),(set(actual.items())-set(FAILED.items()))
    if not pre:assert actual==FAILED,(set(actual.items())^set(FAILED.items()))
    for s in REQUIRED+([] if pre else FINAL):assert rc.get(s)==0,(s,rc.get(s))
    index=defaultdict(dict);D=defaultdict(list);required={};missing=[];versions=defaultdict(set)
    def include(p,h):
        p=scoped(p)
        if p in required:assert required[p]==h,p
        required[p]=h
    def add(t,s,x):D[t].append(dict(stage_name=s,**x))
    for p in sorted(r.glob('source/*/source-commit.txt')):
        name=p.read_text().strip()
        if len(name)!=40:continue
        for f in (p.parent/'experiments').glob('r3[234]*.py'):
            versions[io.sha(f)].add(name)
    for p in sorted(r.glob('34*/scan*/sealed.json')):
        s=p.parent.parent.name
        if pre and (p.parent.name[4:] not in [str(n) for n in DEV]):continue
        if s in RECOVERED:
            assert rc.get(s+'Verified')==rc.get(s+'Other')==0,s
        else:
            if pre and s not in rc:continue
            assert rc.get(s)==0,(s,rc.get(s))
        q=io.read(p);n=int(p.parent.name[4:])
        assert n in SPLIT and q['stage']==s and q['scan']==n
        assert q['code'] in versions,(s,n,q['code'])
        index[s][str(n)]=io.sha(p);include(p,index[s][str(n)])
        if 'violations' in q:assert q['violations']==0,(s,n)
        if s in ('34WF','34WD'):
            assert q['scalar'] in versions and q['order'] in versions
            assert q['tests']['count']==3888
            assert all(u<1.e-5 and v<5.e-5 for u,v in q['tests']['errors'])
        if s in ('34V','34U','34WF','34WD','34Gr','34QA','34QB','34PA','34PB','34PSr'):
            assert len(rows(p.parent/'probe.csv'))==3*len(q['arms'])
            assert len(rows(p.parent/'checks.csv'))==9*len(q['arms'])
            assert all(float(v[z])==0 for v in rows(p.parent/'probe.csv') for z in ('rgb','z','alpha'))
            for v in rows(p.parent/'checks.csv'):
                assert not int(v['error']) and not int(v['invalid'])
                assert int(v['actual'])==int(v['before'])+int(v['new'])-int(v['harm'])
        for path,h in q['files'].items():
            f=p.parent/path
            assert p.parent in scoped(f).parents
            include(f,h)
            if '/' not in path and f.suffix=='.csv':
                for row in rows(f):
                    if 'scan' in row and row['scan']:assert int(row['scan'])==n,(s,n,path)
                    add(f.stem,s,dict(scene_id=n,**row))
        for path in p.parent.glob('*.csv'):assert path.name in q['files'],path
        add('stages',s,dict(scan=n,code=q['code'],seal=index[s][str(n)],files=len(q['files']),
            seconds=q.get('seconds',q.get('elapsed')),peak=q.get('peak'),rc=0,
            recovery=(s+'Verified+'+s+'Other' if s in RECOVERED else None),arms=len(q.get('arms',[]))))
        if s in ('34M','34MT'):
            from .r34_matcha import identification
            models=q['models'];assert identification(n,s)[1]==models;assert set(models)=={'native','shared_native'}
            for k,z in models.items():
                m=Path(z['path']);mdl=m.parents[2]/'models'/k
                assert z['steps']==7000 and z['name']==k
                assert z['cameras']==models['native']['cameras'] and z['charts']==models['native']['charts']
                include(m,z['sha']);include(mdl/'point_cloud/iteration_7000/point_cloud.ply',z['ckpt']);include(mdl/'cfg_args',z['config'])
                add('official',s,dict(scan=n,variant=k,steps=z['steps'],initial=z['initial'],final=z['count'],charts=z['charts'],
                    cameras=z['cameras'],mesh=z['sha'],weights=z['ckpt']))
        if s in ('34Sr','34ST'):
            assert q['type']=='sparse' and q['vendor']['tensors']==238
            assert q['states']['s2']['count']==1327104
            assert q['worker'] in versions
            include(r/'logs'/f'{s}-{n}-learn.log',q['log'])
            for step in [1500,3500,5500]:
                f='model/chkpnt%d.pth'%step
                assert f in q['files']
                if not pre:
                    log=r/'logs'/('34SCheckAll.log' if s=='34Sr' else '34STCheckAll.log')
                    assert q['files'][f] in log.read_text()
            assert len(rows(p.parent/'replay.csv'))==3 and len(rows(p.parent/'progress.csv'))>=70
        if s in ('34M','34MT','34EInput','34ETInput','34TInput','34Sr','34ST'):
            (_,_,src,hs),size,proof=original34(n,s in ('34EInput','34ETInput','34Sr','34ST'))
            if s in ('34M','34MT'):assert hs==q['raw']
            elif s in ('34Sr','34ST'):assert hs==q['photos'] and proof==q['proof']
            else:assert hs==q['pixels'] and proof==q['identity']
            for photo,h in zip(src,hs[-3:]):include(Path(photo),h)
    print('INVENTORY',len(index),len(required),flush=True)
    for s,src in index.items():
        ns=set(map(int,src));assert ns in (set(DEV),set(TRANSFER)),(s,ns)
        for n,h in src.items():
            k=int(n);d=r/s/f'scan{n}';q=io.read(d/'sealed.json')
            for fld in ('lock','admission'):
                lock=q.get(fld)
                if not isinstance(lock,dict) or not lock:continue
                if all(z.isdigit() for z in lock):
                    assert set(map(int,lock))==ns,(s,n,lock.keys())
                    assert any(v==lock for v in index.values()) or any(receipt(k,z)[2]==lock[n] for z in source(k)+crop_source(k)),(s,n,'lock')
                else:
                    for u,v in lock.items():
                        assert (u in index and index[u]==v) or (u.startswith(('32','33')) and set(map(int,v))==ns and receipt(k,u)[2]==v[n]),(s,n,u)
            if s.endswith('DTU'):
                assert q['lock']==index[q['inputs']],s
                seed=23;assert int(q['seed'])==seed
                a=rows(d/'formal.csv');assert [u['arm'] for u in a]==q['arms']
                assert len({u['canonical'] for u in a})==int(q['runs'])
                for u in a:
                    m=q['bank'][u['arm']];v=d/u['canonical'];out=v/'output'
                    include(Path(m['path']),m['sha'])
                    assert u['mesh']==m['sha'] and int(u['seed'])==seed and int(u['scan'])==k
                    assert closed(v/'score.rc')
                    include(v/'verified.json',u['verified']);rec=io.read(v/'verified.json')['row']
                    include(out/'dtueval-trace.json',rec['trace_sha']);t=io.read(out/'dtueval-trace.json')
                    include(out/'metrics.json',t['metrics_sha256']);o=io.read(out/'metrics.json')
                    assert o['inputs']==t['inputs'] and o['inputs']['mesh']==u['mesh']==rec['mesh']
                    assert o['inputs']['scan']==k and o['inputs']['seed']==seed
                    assert abs(float(u['keep'])-float(o['chamfer_mm']))<1.e-8
                    for key in ('keep','mean','cap20','F1','F5','d2s_keep','s2d_keep'):assert abs(float(u[key])-float(rec[key]))<1.e-8
    if not pre:
        x=io.read(r/'34TSeal/frozen.json')
        assert set(x['stages'])==set(STAGES) and all(x['stages'][st]==index[st] for st in STAGES)
        assert x['inventory']==io.sha(r/'34TSeal/inventory.csv') and x['official'] and x['scenes']==list(TRANSFER)
        include(r/'34TSeal/frozen.json',io.sha(r/'34TSeal/frozen.json'))
        include(r/'34TSeal/inventory.csv',x['inventory'])
        uv=io.read(r/'34UVSeal/frozen.json')
        assert uv['scenes']==list(TRANSFER) and uv['code'] in versions
        assert set(uv['stages'])=={'34U','34V',*('34ET'+k for k in ('Input','Field','Solve','Photo','Joint','Light'))}
        assert all(index[k]==v for k,v in uv['stages'].items())
        include(r/'34UVSeal/frozen.json',io.sha(r/'34UVSeal/frozen.json'))
        include(r/'34UVSeal/inventory.csv',uv['inventory'])
        z=io.read(r/'34TSnapshot/wide.json')
        assert all(x['stages'][k]==v for k,v in z['stages'].items()) and len(z['stages'])==8
        include(r/'34TSnapshot/inventory.csv',z['inventory'])
        include(r/'34TSnapshot/wide.json',io.sha(r/'34TSnapshot/wide.json'))
        for tag in ('34E','34ET'):
            for n in (DEV if tag=='34E' else TRANSFER):
                inp=receipt(n,tag+'Input')[1]
                ext=receipt(n,'34Sr' if tag=='34E' else '34ST')[1]
                assert inp['pixels']==ext['photos'] and inp['identity']==ext['proof']
                assert inp['pixels']==receipt(n,tag+'Light')[1]['photos']
                assert len(set(inp['pixels']))==3
    print('LOCKS',len(index),len(D['stages']),len(D['formal']),len(required),flush=True)
    for (s,k),rr in group([u for u in D['checks'] if 'actual' in u and 'cert' in u],('stage_name','arm')):
        col=[v for v in ('n','on','possible','cert','strong','actual','error','before','new','harm','hit','lost','invalid')
              if all(v in q for q in rr)]
        add('evidence',s,dict(arm=k,scenes=len(set(u['scene_id'] for u in rr)),rows=len(rr),
            **{v:sum(int(u[v]) for u in rr) for v in col}))
    for (s,k),rr in group([u for u in D['zone'] if 'zone' in u],('stage_name','arm')):
        for (zone,),gg in group(rr,['zone']):
            u0=len({(v['scene_id'],v['camera']) for v in rr})
            add('by_area',s,dict(arm=k,zone=zone,views=u0,
               **{j:sum(float(v[j]) for v in gg)/(u0 if j.endswith('delta') or j in ['norm_db','strict_db','strict_tail'] else 1.)
                 for j in ('pixels','valid','strict','within','missing','sharedwithin','sharedmiss','psnr_delta','L5_delta',
                           'L200_delta','strict_db','strict_tail','norm_db') if j in gg[0]}))
    stats(D,add,pre)
    print('STATS',len(D['paired']),len(D['surface']),len(D['photos']),flush=True)
    def verify(item):
        f,h=item
        if io.sha(f)!=h:raise ValueError(str(f))
        return dict(file=str(f),bytes=f.stat().st_size,sha256=h)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,v0 in enumerate(pool.map(verify,required.items()),1):
            D['verified'].append(v0)
            if i%1500==0:print('VERIFIED',i,len(required),flush=True)
    for k,a in D.items():
        names=list(dict.fromkeys(key for row in a for key in row))
        with (dest/(k+'.csv')).open('x',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=names);w.writeheader();w.writerows(a)
    tables={k:io.sha(dest/(k+'.csv')) for k in D}
    ledger=r/'recovery';count=0;total=0
    for f in ledger.glob('*.done'):
        v0=io.read(f);p=f.with_suffix('.json');assert io.sha(p)==v0['ledger']
        record=io.read(p)
        assert all(not (Path(record['output'])/j).exists() for j in record['sha'])
        assert len(record['sha'])==3
        total+=v0['released'];count+=1
    if not pre:
        assert len(list(ledger.glob('*.json')))==count
        assert len({(u['stage_name'],u['scan'],u['canonical']) for u in D['formal']})==count
    report=dict(preliminary=pre,root=str(r),stage_count=len(index),receipts=len(rc),counts={k:len(a) for k,a in D.items()},
        unique_official_evals=len({(a['stage_name'],a['scan'],a['canonical']) for a in D['formal']}),
        source_exceptions=missing,failed_attempts=actual,rc=rc,sha=io.sha(Path(__file__)),tables=tables,
        index=index,utc=datetime.now(timezone.utc).isoformat(),dev=DEV,transfer=TRANSFER,video_experiments=0,
        bytes_checked=sum(x['bytes'] for x in D['verified']),reclaimed_bytes=total,reclaimed_entries=count)
    io.put(dest/'verified.json',report);print('VERIFIED_TOTAL',len(index),report['counts'],report['unique_official_evals'],total,flush=True)
    if pre:return
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round34-verified-v{version}.tar.gz'
    assert not f.exists()
    listing={}
    for k in [*index,'34S','34G','34TSeal','34TSnapshot','34UVSeal','logs','meta','recovery','audit','inbox',dest.name,'34BNominate']:
        for p in (r/k).rglob('*'):
            if p.is_symlink() or not p.is_file():continue
            if p.suffix in ('.csv','.json','.log','.jsonl','.rc','.sh','.py','.txt','.md','.done','.tsv','.sha256','.pid','.yaml','.yml') or p.name=='cfg_args':
                listing[p.relative_to(r).as_posix()]=p
    for p in [r/'competitor/ops.sha256',r/'runtime.sh',r/'competitor/upstream/MVS/config.yaml']:
        if p.is_file():listing[p.relative_to(r).as_posix()]=p
    for p in r.glob('run*.sh'):listing[p.name]=p
    for p in r.glob('source/*/source-commit.txt'):listing[p.relative_to(r).as_posix()]=p
    for p in Path(__file__).resolve().parent.glob('*.py'):listing['exact-code/experiments/'+p.name]=p
    for p in Path(__file__).resolve().parents[1].joinpath('e1').glob('*.py'):listing['exact-code/e1/'+p.name]=p
    for p in (folder('R32')/'resume1494311').glob('telemetry.csv'):listing['machine/'+p.name]=p
    for p in r.glob('source/*/experiments/r34*.py'):
        if p.is_file() and not p.is_symlink():listing['versions/'+io.sha(p)+'/'+p.name]=p
    hashes={}
    with tarfile.open(f,'x:gz',compresslevel=4) as z:
        for name,p in sorted(listing.items()):
            assert (r in scoped(p).parents or name.startswith('machine/')) and '..' not in Path(name).parts
            assert p.stat().st_size<500*2**20,p
            raw=p.read_bytes();hashes[name]=digest_bytes(raw)
            desc=tarfile.TarInfo(name);desc.size=len(raw);z.addfile(desc,bio.BytesIO(raw))
        raw=json.dumps(hashes,sort_keys=True).encode()
        desc=tarfile.TarInfo('manifest.json');desc.size=len(raw);z.addfile(desc,bio.BytesIO(raw))
    verified={}
    with tarfile.open(f,'r|gz') as z:
        for member in z:
            b=z.extractfile(member).read()
            if member.name=='manifest.json':assert json.loads(b)==hashes
            else:verified[member.name]=digest_bytes(b)
    assert verified==hashes
    for k,h in tables.items():assert verified[dest.name+'/'+k+'.csv']==h
    sig=io.sha(f);f.with_suffix('.gz.sha256').write_text(sig+'  '+str(f.relative_to(r))+'\n')
    print('ARCHIVE',len(hashes),f.stat().st_size,sig,str(f),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--version',type=int,required=True);a.add_argument('--pre',action='store_true')
    o=a.parse_args();bundle(o.version,o.pre)
