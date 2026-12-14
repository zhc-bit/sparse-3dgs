"""Revalidate frozen states, paired comparisons, replay provenance and compact evidence."""
from .r38_state import *
from .r34_wrap import compare
from .r33_close import digest as digest_bytes
import csv,argparse,json,tarfile,io as bio
from collections import defaultdict
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor


STAGES={'38'+k+b:ns for ns,b in ((DEV,''),(TRANSFER,'T')) for k in 'ABCDEFG'}
FAIL={}
def bundle(version):
    r=folder('R38')
    rc={p.stem:int(p.read_text()) for p in (r/'meta').glob('*.rc') if not p.stem.startswith('38Close')}
    assert {k:v for k,v in rc.items() if v}==FAIL,rc
    for s in STAGES:assert rc[s]==0
    assert {p.parent.parent.name for p in r.glob('38*/scan*/sealed.json')}==set(STAGES)
    index={s:freeze38([s],ns)[s] for s,ns in STAGES.items()}
    D=defaultdict(list);versions={io.sha(p) for p in r.glob('source/*/experiments/r38*.py')}
    jobs=[];verified_inputs={};refhash={};matches=0
    for s,ns in STAGES.items():
        assert len(list((r/s).glob('scan*/sealed.json')))==len(ns)
        for n in ns:
            d,q,h=receipt38(n,s)
            assert h==index[s][str(n)] and q['code'] in versions and q['support'] in versions
            assert q.get('violations',0)==0,(s,n,q.get('violations'))
            assert q['lock']==freeze38(list(q['lock']),ns),(s,n,'lock')
            if q['type']=='readout':
                assert q['common'] in versions and q['repeat']==50
                if s[2]=='G':
                    ref='34X' if ns==DEV else '34XT'
                    rename={'native':'native','shared':'shared'}
                else:
                    ref='37HCr' if ns==DEV else '37HCTr'
                    rename={'Parent':'Base','Pivot':'Pivot'}
                with sealed38(n,ref,'view_hashes.csv').open() as f:
                    reference={(rename[u['arm']],u['view']):u for u in csv.DictReader(f) if u['arm'] in rename}
                assert len(reference)==50
                with (d/'view_hashes.csv').open() as f:
                    vals=list(csv.DictReader(f))
                    assert len(vals)==len(q['arms'])*25==q['protected']
                    for row in vals:
                        field,option=row['arm'].split('_')
                        x=reference[field,row['view']]
                        assert x['median']==row['median'] and x['alpha']==row['alpha']
                        if option=='Linear':
                            assert x['rgb']==row['rgb'];matches+=1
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
    assert matches==1500
    for k,num in dict(stages=70,views=25000,view_hashes=12500,source=4500,folds=360,train=480,status=60).items():
        assert len(D[k])==num,(k,len(D[k]),num)
    strict=[x for x in D['source'] if x.get('strict','1')=='1']
    assert len(strict)==4140 and not any(float(x['rgb']) for x in strict)
    assert not any(int(x['bits']) or float(x['alpha']) for x in D['source'])
    assert len({(a['stage_name'],a['scan'],a['camera'],a['arm'],a['part']) for a in D['views']})==25000
    V=defaultdict(list);metrics={};base={};parts=defaultdict(float)
    def k(v):return v['stage_name'],int(v['scan']),v['arm'],v['camera']
    for x in D['zones']:parts[k(x)]+=float(x['dpsnr'])
    for x in D['views']:
        s,n,a,v=k(x);V[s,n,a,x['part']].append(x)
        if a.endswith('_Linear') and x['part']=='fg':base[s,n,a.split('_')[0],v]=float(x['psnr'])
    for x in D['views']:
        if x['part']!='fg':continue
        s,n,a,v=k(x)
        assert k(x) in parts and abs(parts[k(x)]+base[s,n,a.split('_')[0],v]-float(x['psnr']))<.00005
    keys='L5 L200 psnr ssim good_rate miss_rate render_seconds'.split()
    for (s,n,a,part),rows in sorted(V.items()):
        assert len(rows)==len(set(u['camera'] for u in rows))==25
        for region,subset in [('all25',rows),('new21',[x for x in rows if x['subset']=='other']),('old4',[x for x in rows if x['subset']=='side'])]:
            assert len(subset) in (4,21,25)
            rec={j:np.mean([float(u[j]) for u in subset]) for j in keys}
            D['scenes'].append(dict(stage_name=s,scan=n,arm=a,region=region,part=part,**rec))
            metrics[s,n,a,region,part]=rec
    for ns,suffix in [(DEV,''),(TRANSFER,'T')]:
        for region in ('all25','new21','old4'):
            for part in sorted({q['part'] for q in D['views']}):
                for metric in ('psnr','ssim'):
                    def values(stage,arm):
                        return np.array([metrics['38'+stage+suffix,n,arm,region,part][metric] for n in ns])
                    def pair(name,a,b):
                        D['paired'].append(dict(split='dev' if ns==DEV else 'transfer',region=region,part=part,
                            metric=metric,contrast=name,**compare(a,b)))
                    for letter in ('C','E','G'):
                        arms=receipt38(ns[0],'38'+letter+suffix)[1]['arms']
                        for arm in arms:
                            field,u=arm.split('_')
                            if u=='Linear':continue
                            pair(letter+'_'+arm+'-Linear',values(letter,arm),values(letter,field+'_Linear'))
                    for u in ['Linear','Mean','Gray','Unit','Pool','Empty','Coarse','Pyramid']:
                        a=values('E','Pivot_'+u);b=values('E','Base_'+u)
                        pair('Pivot-Base_'+u,a,b)
                        for f in ['native','shared']:
                            other=values('G',f+'_'+u)
                            pair('Pivot-'+f+'_'+u,a,other)
                            pair('Base-'+f+'_'+u,b,other)
                            if u!='Linear':pair('interaction_'+f+'_'+u,a-values('E','Pivot_Linear'),other-values('G',f+'_Linear'))
                    for f in ['Pivot','Base','native','shared']:
                        letter='E' if f in ('Pivot','Base') else 'G'
                        for u in ['Mean','Pool','Coarse','Empty']:
                            pair(f+'_Pyramid-'+u,values(letter,f+'_Pyramid'),values(letter,f+'_'+u))
    dest=r/f'closure-v{version}';dest.mkdir()
    tables={}
    for k,v in sorted(D.items()):
        file=dest/(k+'.csv');fields=list(dict.fromkeys(t for a in v for t in a))
        with file.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(v)
        tables[k]=io.sha(file)
    report=dict(index=index,counts={k:len(v) for k,v in D.items()},tables=tables,script=io.sha(Path(__file__)),rc=rc,
        dev=DEV,transfer=TRANSFER,bytes_checked=size,repeat_hashes=matches,protected=len(strict),changed=sum(int(u['bits']) for u in strict),video=0,utc=datetime.now(timezone.utc).isoformat())
    io.put(dest/'verified.json',report)
    print('VERIFIED_TOTAL',len(index),len(jobs),matches,size,len(strict),report['counts'],report['changed'],flush=True)
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round38-verified-v{version}.tar.gz'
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
    for p in r.glob('source/*/experiments/r38*.py'):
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
    o=a.parse_args();bundle(o.version)
