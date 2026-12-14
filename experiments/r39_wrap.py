"""Revalidate frozen states, paired comparisons, replay provenance and compact evidence."""
from .r39_state import *
from .r34_wrap import compare
from .r33_close import digest as digest_bytes
import csv,argparse,json,tarfile,io as bio
from collections import defaultdict
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor


from . import r39_store as cold
STAGES={'39Hr':DEV}
SUCCESS=['39Hr','39PackProbe','39PackR2']
for ns,b in ((DEV,''),(TRANSFER,'T')):
    for stem in 'Ar R S B C Q D Er F SB SC SQ SD SEr SF G I J M'.split():
        name='39'+stem+b;STAGES[name]=ns
        SUCCESS.append('39'+stem+('r' if stem in ('F','SF') else '')+b)
    for k in 'KLN':
        for x in ['', 'Input','Measure','Summary']+(['Motion'] if k!='N' else []):
            STAGES['39'+k+b+x]=ns
        for x in ('','E','F'):
            job='39'+k+x+b
            SUCCESS.append(job);STAGES[job]=ns
FAIL={**dict.fromkeys('39A 39E 39F 39H'.split(),1),
      **dict.fromkeys('39AT 39ET 39FT 39SE 39SET 39SF 39SFT'.split(),71)}
def points39(D):
    S=defaultdict(list);M={};V={}
    for a in D['formal']:
        s,n,k=a['stage_name'],int(a['scan']),a['arm']
        assert (s,n,k) not in M
        M[s,n,k]=a
    for a in D['views']:
        S[a['stage_name'],int(a['scan']),a['arm'],a['part']].append(a)
    keys='L5 L200 psnr ssim good_rate miss_rate render_seconds'.split()
    for (s,n,k,q),u in S.items():
        assert len(u)==len({x['camera'] for x in u})==25
        for region,v in [('all25',u),('other21',[x for x in u if x['subset']=='other']),('side4',[x for x in u if x['subset']=='side'])]:
            assert len(v) in (25,21,4)
            fields={j:float(np.mean([float(x[j]) for x in v])) for j in keys}
            assert all(np.isfinite(x) for x in fields.values())
            D['scenes'].append(dict(stage_name=s,scan=n,arm=k,part=q,region=region,**fields))
            V[s,n,k,q,region]=fields
    for ns,b in [(DEV,''),(TRANSFER,'T')]:
        def tag(j,readout):
            return '39'+j+(('Er' if not j or j=='S' else 'E') if readout else 'F')+b
        def vec(k,arm,h,q=None,w=None):
            j=tag(k,q is not None)
            return np.asarray([float((M[j,n,arm] if q is None else V[j,n,arm,q,w])[h]) for n in ns])
        def compare39(a,A,c,C,h,q=None,w=None):
            x=vec(a,A,h,q,w);y=vec(c,C,h,q,w)
            data=compare(x,y)
            D['paired'].append(dict(split='dev' if ns==DEV else 'transfer',left=tag(a,q is not None)+'/'+A,
                right=tag(c,q is not None)+'/'+C,part=q or '3D',region=w or 'surface',metric=h,
                relative_mean=abs(x.mean()-y.mean())/max(abs(y.mean()),1.e-12),
                relative_worst=float(np.max(abs(x-y)/np.maximum(abs(y),1.e-12))),**data))
        pairs=[(u,'Atlas',u,k) for u in ('','S') for k in ('Cross','Roll','Free')]
        pairs+=[('S',k,'',k) for k in ('Cross','Atlas','Roll','Free')]
        pairs+=[('K','Atlas','L','Atlas'),('K','Atlas','','Atlas'),('N','Cross','','Cross'),
                ('K','Atlas','N','Cross'),('L','Atlas','N','Cross')]
        for p in pairs:
            for h in 'keep mean cap20 F1 F5 d2s_keep s2d_keep'.split():compare39(*p,h)
            for q in sorted({a['part'] for a in D['views']}):
                for w in ['all25','other21','side4']:
                    for h in keys[:-1]:compare39(*p,h,q,w)
def bundle(version,pre):
    r=folder('R39')
    rc={p.stem:int(p.read_text()) for p in (r/'meta').glob('*.rc') if not p.stem.startswith('39Close')}
    assert {k:v for k,v in rc.items() if v}==FAIL,rc
    allow={s:ns for s,ns in STAGES.items() if not pre or s in (['39Hr']+
        ['39'+k+b for k in 'Ar R S B C Q D Er F SB SC SQ SD SEr G I J'.split() for b in ('','T')])}
    if not pre:
        assert all(rc[k]==0 for k in SUCCESS)
        assert {p.parent.parent.name for p in r.glob('39*/scan*/sealed.json')}==set(allow)
    index={s:freeze39([s],ns)[s] for s,ns in allow.items()}
    D=defaultdict(list);versions={io.sha(p) for p in r.glob('source/*/experiments/r39*.py')}
    jobs=[];released=0
    for s,ns in allow.items():
        assert len(list((r/s).glob('scan*/sealed.json')))==len(ns)
        for n in ns:
            d,q,h=receipt39(n,s)
            assert h==index[s][str(n)] and q['code'] in versions and q['support'] in versions,(n,s)
            for parent,lock in q['lock'].items():
                assert set(lock) in ({str(n)},set(map(str,ns))),(s,n,parent)
                assert all(index[parent][j]==sig for j,sig in lock.items()),(s,n,parent)
            assert q.get('video',0)==0
            if q.get('type')=='packed':
                assert set(q['states'])==set(q['arms'])
                for k,x in q['states'].items():
                    assert x['count']==3*504*672 and x['sha']==q['files'][k+'.npz']
            if q.get('type')=='grid':
                assert q['seed']==23
                for k,a in q['bank'].items():
                    assert q['files'][k+'.ply']==a['sha']
            D['stages'].append(dict(stage_name=s,scan=n,hash=h,code=q['code'],files=len(q['files']),peak=q['peak'],seconds=q['seconds']))
            for name,v in q['files'].items():
                p=scoped(d/name);assert d in p.parents and p.is_file()
                jobs.append((p,v))
                D['verified'].append(dict(stage_name=s,scan=n,name=name,sha=v,size=p.stat().st_size))
            for p in sorted(d.glob('*.csv')):
                assert p.name in q['files']
                with p.open() as f:
                    a=list(csv.DictReader(f))
                D[p.stem].extend(dict(stage_name=s,**row) for row in a)
    def check(p):
        io.verified(p[0],p[1]);return p[0].stat().st_size
    with ThreadPoolExecutor(4) as pool:size=sum(pool.map(check,set(jobs)))
    assert all(float(x[k])==0 for x in D['probe'] for k in ('rgb','z','alpha'))
    assert all(int(x['invalid'])==int(x['error'])==0 for x in D['rates'])
    for x in D['formal']:
        root=r/'recovery';p=root/(x['ledger']+'.json');u=io.read(p);v=io.read(p.with_suffix('.done'))
        assert v['ledger']==io.sha(p) and u['scan']==int(x['scan']) and int(x['seed'])==u['seed']==23
        assert len(u['sha'])==3 and int(x['released'])==v['released']
        out=scoped(Path(u['output']))
        assert out==r/x['stage_name']/('scan'+x['scan'])/x['arm']/'output'
        assert u['metrics']==io.sha(out/'metrics.json')
        assert not any((out/k).exists() for k in u['sha'])
        released+=v['released']
    if pre:
        print('PRE',len(index),len(jobs),size,{k:len(v) for k,v in D.items()},flush=True)
        return
    counts=dict(stages=394,formal=110,rates=110,probe=330,views=5500,view_hashes=2750,
                pixels=60,change=20,endtoend=30,ray_equal=1000)
    for k,value in counts.items():assert len(D[k])==value,(k,len(D[k]),value)
    assert len(set(q['ledger'] for q in D['formal']))==len(list((r/'recovery').glob('*.done')))==110
    assert len(set((q['stage_name'],q['scan'],q['view'],q['arm']) for q in D['view_hashes']))==2750
    assert not any(int(q['n']) for q in D['pixels']) and not any(int(q['processed']) for q in D['change'])
    points39(D)
    for n in cold.SCENES:
        for f in sorted((cold.BASE/f'scan{n}'/'metrics').glob('*/*/vis_*.ply.packed-v1.json')):
            q=io.read(f);p=Path(q['source']);z,a=cold.validate(p)
            assert a==f and q['archive']==str(z) and not p.exists()
            assert q['packed_bytes']==cold.sig(z)[0]
            assert io.sha(z)==q['compressed']
            D['visuals'].append(dict(source=str(p),archive=str(z),bytes=q['bytes'],
                   packed=q['packed_bytes'],digest=q['sha256'],compressed=q['compressed'],receipt=io.sha(f)))
    print('VISUALS',len(D['visuals']),sum(x['bytes']-x['packed'] for x in D['visuals']),flush=True)
    dest=r/f'closure-v{version}';dest.mkdir()
    tables={}
    for k,v in sorted(D.items()):
        file=dest/(k+'.csv');fields=list(dict.fromkeys(t for a in v for t in a))
        with file.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(v)
        tables[k]=io.sha(file)
    report=dict(index=index,counts={k:len(v) for k,v in D.items()},tables=tables,script=io.sha(Path(__file__)),rc=rc,
        dev=DEV,transfer=TRANSFER,bytes_checked=size,reclaimed=released,video=0,utc=datetime.now(timezone.utc).isoformat())
    io.put(dest/'verified.json',report)
    print('VERIFIED_TOTAL',len(index),len(jobs),size,released,report['counts'],flush=True)
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round39-verified-v{version}.tar.gz'
    assert not f.exists()
    listing={}
    for k in [*index,'logs','meta','recovery','inbox',dest.name]:
        for p in (r/k).rglob('*'):
            if p.is_symlink() or not p.is_file():continue
            if p.suffix in ('.csv','.json','.log','.jsonl','.rc','.sh','.py','.txt','.md','.done','.tsv','.sha256','.pid','.yaml','.yml') or p.name=='cfg_args':
                listing[p.relative_to(r).as_posix()]=p
    for p in [r/'runtime.sh']:
        if p.is_file():listing[p.relative_to(r).as_posix()]=p
    for p in r.glob('run*.sh'):listing[p.name]=p
    for p in r.glob('source/*/source-commit.txt'):listing[p.relative_to(r).as_posix()]=p
    for p in Path(__file__).resolve().parent.glob('*.py'):listing['exact-code/experiments/'+p.name]=p
    for p in Path(__file__).resolve().parents[1].joinpath('e1').glob('*.py'):listing['exact-code/e1/'+p.name]=p
    for p in (folder('R32')/'resume1494311').glob('telemetry.csv'):listing['machine/'+p.name]=p
    for p in r.glob('source/*/experiments/r39*.py'):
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
    a=argparse.ArgumentParser();a.add_argument('--version',type=int,required=True)
    a.add_argument('--pre',action='store_true')
    o=a.parse_args();bundle(o.version,o.pre)
