"""R33. Read-only scientific audit of sealed outputs, paired uncertainty, provenance and recovery.
The second pass validates the freshly produced archive byte by byte. Development and exposed
transfer estimates are kept distinct. R33R is a device-swap repeat, never a new sample.
"""
from .r33_optical import *
from .r33_transfer import STAGES, R32STAMP
import argparse,json,csv,tarfile,io as bio,itertools
from collections import defaultdict, Counter
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
FAILED={k:1 for k in '33M 33Mr 33B1 33B2 33B2Test 33D0 33F0'.split()}
PROOF=('33Mr2 33MCheck 33MCheckT 33HDTU 33D3DTU 33E2 33F1DTU 33F2BFull 33F2BAudit 33F2CAudit '
       '33TSeal 33TMasks 33TAddAudit 33TZone 33RFull 33TLightFull 33TAddFull 33TLightSc 33TBaseSc 33TAddSc').split()
FINAL='33TJointDTU 33MCheckTDTU 33THDTU 33TJointCache 33MCheckTCache 33THCache'.split()
LOCK33='21066040020f184eb71de658d8d913f5ca78d0fd6ff395f35b34ec192ceaace0'
def rows(path):
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def closed(p):return int(p.read_text().strip())==0
def group(rows,keys):
    o=defaultdict(list)
    for r in rows:o[tuple(r[k] for k in keys)].append(r)
    return sorted(o.items())
def average(records,field):
    x=[float(r[field]) for r in records]
    assert x and np.isfinite(x).all()
    return float(np.mean(x))
def digest(b):return hashlib.sha256(b).hexdigest()

def compare(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    diff=a-b
    if not np.isfinite(diff).all():raise ValueError('non-finite difference')
    n=len(diff);assert n in (4,6)
    # All n^n ordinary bootstrap samples, not a random approximation.
    samples=np.asarray(list(itertools.product(range(n),repeat=n)))
    weights=np.asarray(list(itertools.product((-1,1),repeat=n)))
    ci=np.quantile(diff[samples].mean(1),[.025,.975])
    p=np.mean(np.abs((diff*weights).mean(1))>=abs(diff.mean())-1.e-12)
    return dict(n=n,avg_a=a.mean(),avg_b=b.mean(),delta=diff.mean(),lower=ci[0],upper=ci[1],
            paired_sign_p=p,lower_count=int((diff<0.).sum()),greater_count=int((diff>0.).sum()),
            smallest=diff.min(),largest=diff.max(),rms=np.sqrt(np.mean(np.square(diff))),
            deltas=' '.join('%.8g'%x for x in diff))
def repeat(out):
    for n in DEV:
        for a,b,keys in [('33D0r','33RPhoto',['panel']),('33D3','33RJoint',receipt(n,'33RJoint')[1]['arms']),
                    ('33E1','33RLight',['bothrgb','simple','single'])]:
            for k in keys:
                v=get(n,a,k);w=get(n,b,k)
                assert v.keys()==w.keys()
                for name,x in v.items():
                    y=w[name];assert x.shape==y.shape and x.dtype==y.dtype
                    delta=np.abs(x.astype('f8')-y.astype('f8'))
                    ok=np.isfinite(delta)
                    assert (np.isfinite(x)==np.isfinite(y)).all()
                    out('repeat',b,dict(arm=k,original=a,scan=n,field=name,items=x.size,
                          changed=int(np.sum(delta[ok]>0)),max_abs=float(np.max(delta[ok],initial=0.)),
                          mean_abs=float(delta[ok].sum()/max(1,ok.sum())),bytes_equal=int(x.tobytes()==y.tobytes())))
        def mapping(s):
            return {(x['arm'],x['view']):x for x in rows(sealed(n,s,'fingerprint.csv'))}
        v=mapping('33E2');w=mapping('33RFull')
        for k in sorted(v.keys()&w.keys()):
            out('repeat_views','33RFull',dict(arm=k[0],scan=n,view=k[1],
                    **{name:int(v[k][name]==w[k][name]) for name in ('median','alpha','rgb')}))
def stats(D,add,pre):
    def paired(ds,src,field,part,A,B):
        def select(a):
            p,k=a.split('/');rr=[x for x in D[ds] if x['stage_name']==p and x['arm']==k
                  and (part is None or x.get('part')==part)]
            return {int(n):average(g,field) for (n,),g in group(rr,['scan'])}
        a=select(A);b=select(B);ns=tuple(sorted(a));assert ns==tuple(sorted(b)) and ns in (DEV,TRANSFER),(ds,src,A,B,a,b)
        r=compare([a[i] for i in ns],[b[i] for i in ns])
        add('paired',src,dict(data=ds,domain=part,split='dev' if ns==DEV else 'transfer',field=field,
           A=A,B=B,scene_order=' '.join(map(str,ns)),**r))
    for (s,k),a in group(D['formal'],('stage_name','arm')):
        n=len(a);assert n in (4,6) and len({x['scan'] for x in a})==n
        add('surface',s,dict(arm=k,scenes=n,**{f:average(a,f) for f in ('keep','mean','cap20','F1','F5','d2s_keep','s2d_keep')}))
    for (s,k,p),a in group(D['full'],('stage_name','arm','part')):
        ns=len({x['scan'] for x in a});assert ns in (4,6) and len(a)==4*ns,(s,k,p,ns,len(a))
        add('photos',s,dict(arm=k,part=p,scenes=ns,**{f:average(a,f) for f in ('psnr','ssim','L5','L20','L200','mean_alpha','render_seconds')},
            miss_percent=100*sum(int(i['miss']) for i in a)/sum(int(i['n']) for i in a)))
    for a,bs in [('33TLightFull/bothrgb',['33TLightFull/'+k for k in
          'native shared middle simple single forwrgb centrgb noorgb static plainrgb'.split()]),
          ('33TAddFull/near',['33TAddFull/'+k for k in 'all sample low stable simple greedy flat'.split()]+
          ['33TLightFull/'+k for k in 'native shared bothrgb forwrgbNear simpleNear noorgbNear'.split()]),
          ('33RFull/bothrgb',['33RFull/'+k for k in 'simple single forwrgb noorgb centrgb'.split()]+
          ['33E2/'+k for k in 'native shared middle bothrgb'.split()])]:
        for b in bs:
            for part in ('fg','core','whole'):
                for f in ('L5','L200','psnr','ssim'):paired('full','image',f,part,a,b)
    if not pre:
        for a,bs in [('33TJointDTU/jointly',['33MCheckTDTU/'+k for k in 'gridN gridS native shared'.split()]+
          ['33TJointDTU/'+k for k in 'recheck forward direct center noopt old'.split()]+['32DGridDTU/middle']),
          ('33D3DTU/jointly',['33MCheckDTU/gridS','33MCheckDTU/gridN','33D3DTU/forward','33D3DTU/recheck']),
          *[('33THDTU/jointly'+suffix,['33THDTU/'+k+suffix for k in
                  'native shared middle recheck forward direct center noopt'.split()]) for suffix in ['0','10']]]:
            for b in bs:
                for f in 'keep mean cap20 F1 F5 d2s_keep s2d_keep'.split():paired('formal','distance',f,None,a,b)

def bundle(version,pre=False):
    r=home();dest=r/(('check-' if pre else 'closure-')+'v'+str(version));dest.mkdir(exist_ok=False)
    rc={f.stem:int(f.read_text()) for f in (r/'meta').glob('33*.rc') if not f.stem.startswith('33Close')}
    actual={k:v for k,v in rc.items() if v}
    assert actual==FAILED,(set(actual.items())^set(FAILED.items()))
    for s in PROOF+([] if pre else FINAL):assert rc.get(s)==0,(s,rc.get(s))
    index=defaultdict(dict);D=defaultdict(list);required={};missing=[];versions=defaultdict(set)
    def include(p,h):
        p=scoped(p)
        if p in required:assert required[p]==h,p
        required[p]=h
    def add(t,s,x):D[t].append(dict(stage_name=s,**x))
    for p in sorted(r.glob('source/*/source-commit.txt')):
        name=p.read_text().strip()
        if len(name)!=40:continue
        for f in (p.parent/'experiments').glob('r33*.py'):
            versions[io.sha(f)].add(name)
    for p in sorted(r.glob('33*/scan*/sealed.json')):
        s=p.parent.parent.name
        if pre and s in FINAL:continue
        assert rc.get(s)==0,(s,rc.get(s))
        q=io.read(p);n=int(p.parent.name[4:])
        assert n in SPLIT and q['stage']==s and q['scan']==n
        assert q['code'] in versions,(s,n,q['code'])
        index[s][str(n)]=io.sha(p);include(p,index[s][str(n)])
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
            seconds=q.get('seconds',q.get('elapsed')),peak=q.get('peak'),rc=rc[s],arms=len(q.get('arms',[]))))
        if s in ('33MCheck','33MCheckT'):
            models=q['models'];assert set(models)=={'native','shared_native'}
            for k,z in models.items():
                m=Path(z['path']);mdl=m.parents[2]/'models'/k
                assert z['steps']==7000 and z['name']==k
                assert z['cameras']==models['native']['cameras'] and z['charts']==models['native']['charts']
                include(m,z['sha']);include(mdl/'point_cloud/iteration_7000/point_cloud.ply',z['ckpt']);include(mdl/'cfg_args',z['config'])
                add('official',s,dict(scan=n,variant=k,steps=z['steps'],initial=z['initial'],final=z['count'],charts=z['charts'],
                    cameras=z['cameras'],mesh=z['sha'],weights=z['ckpt']))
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
                    assert any(v==lock for v in index.values()) or any(receipt(k,z)[2]==lock[n] for z in source(k)),(s,n,'lock')
                else:
                    for u,v in lock.items():
                        assert (u in index and index[u]==v) or (u.startswith('32') and receipt(k,u)[2]==v[n]),(s,n,u)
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
    x=io.read(io.verified(r/'33TSeal/frozen.json',LOCK33))
    assert all(x['stages'][st]==index[st] for st in STAGES)
    assert x['table']==io.sha(r/'33TSeal/inventory.csv') and x['previous']==R32STAMP
    include(folder('R32')/'32DSeal/frozen.json',R32STAMP)
    for n in TRANSFER:
        sg='32DGridDTU';d,q,h=receipt(n,sg);m=receipt(n,'33TBaseGrid')[1]['bank']['middle']
        assert q['bank']['middle']['sha']==m['sha']
        include(d/'formal.csv',q['files']['formal.csv'])
        u,=[a for a in rows(d/'formal.csv') if a['arm']=='middle']
        assert u['mesh']==m['sha'] and int(u['seed'])==23
        include(d/u['canonical']/'verified.json',u['verified'])
        add('formal',sg,dict(scene_id=n,**u))
    print('LOCKS',len(index),len(D['stages']),len(D['formal']),len(required),flush=True)
    repeat(add);stats(D,add,pre)
    print('STATS',len(D['paired']),len(D['repeat']),len(D['repeat_views']),flush=True)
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
    report=dict(preliminary=pre,root=str(r),stage_count=len(index),receipts=len(rc),counts={k:len(a) for k,a in D.items()},
        unique_official_evals=len({(a['stage_name'],a['scan'],a['canonical']) for a in D['formal']}),
        source_exceptions=missing,failed_attempts=actual,rc=rc,sha=io.sha(Path(__file__)),tables=tables,
        index=index,utc=datetime.now(timezone.utc).isoformat(),dev=DEV,transfer=TRANSFER,video_experiments=0,
        bytes_checked=sum(x['bytes'] for x in D['verified']),reclaimed_bytes=total,reclaimed_entries=count)
    io.put(dest/'verified.json',report);print('VERIFIED_TOTAL',len(index),report['counts'],report['unique_official_evals'],total,flush=True)
    if pre:return
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round33-verified-v{version}.tar.gz'
    assert not f.exists()
    listing={}
    for k in [*index,'33M','33TSeal','logs','meta','recovery','audit','inbox',dest.name,'33B2','33F0','33D0']:
        for p in (r/k).rglob('*'):
            if p.is_symlink() or not p.is_file():continue
            if p.suffix in ('.csv','.json','.log','.jsonl','.rc','.sh','.py','.txt','.md','.done','.tsv','.sha256','.pid','.yaml','.yml') or p.name=='cfg_args':
                listing[p.relative_to(r).as_posix()]=p
    for p in r.glob('run*.sh'):listing[p.name]=p
    for p in r.glob('source/*/source-commit.txt'):listing[p.relative_to(r).as_posix()]=p
    for p in Path(__file__).resolve().parent.glob('*.py'):listing['exact-code/experiments/'+p.name]=p
    for p in Path(__file__).resolve().parents[1].joinpath('e1').glob('*.py'):listing['exact-code/e1/'+p.name]=p
    for p in (folder('R32')/'resume1494311').glob('telemetry.csv'):listing['machine/'+p.name]=p
    for p in r.glob('source/*/experiments/r33*.py'):
        if p.is_file() and not p.is_symlink():listing['versions/'+io.sha(p)+'/'+p.name]=p
    hashes={}
    with tarfile.open(f,'x:gz',compresslevel=4) as z:
        for name,p in sorted(listing.items()):
            assert (r in scoped(p).parents or name.startswith('machine/')) and '..' not in Path(name).parts
            raw=p.read_bytes();hashes[name]=digest(raw)
            desc=tarfile.TarInfo(name);desc.size=len(raw);z.addfile(desc,bio.BytesIO(raw))
        raw=json.dumps(hashes,sort_keys=True).encode()
        desc=tarfile.TarInfo('manifest.json');desc.size=len(raw);z.addfile(desc,bio.BytesIO(raw))
    verified={}
    with tarfile.open(f,'r|gz') as z:
        for member in z:
            b=z.extractfile(member).read()
            if member.name=='manifest.json':assert json.loads(b)==hashes
            else:verified[member.name]=digest(b)
    assert verified==hashes
    for k,h in tables.items():assert verified[dest.name+'/'+k+'.csv']==h
    sig=io.sha(f);f.with_suffix('.gz.sha256').write_text(sig+'  '+str(f.relative_to(r))+'\n')
    print('ARCHIVE',len(hashes),f.stat().st_size,sig,str(f),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--version',type=int,required=True);a.add_argument('--pre',action='store_true')
    o=a.parse_args();bundle(o.version,o.pre)
