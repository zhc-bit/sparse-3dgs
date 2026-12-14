"""Revalidate frozen states, paired comparisons, replay provenance and compact evidence."""
from .r35_state import *
from .r35_formal import verify
from .r34_wrap import compare
from .r33_close import digest as digest_bytes
import csv,argparse,json,tarfile,io as bio
from collections import defaultdict
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor

STAGES='35A 35AMid 35B 35BMid 35X 35XMid 35XGrid 35XMidGrid 35BDTU 35BMidDTU 35C1 35C2 35C3 35C3Read'.split()
def bundle(version):
    r=folder('R35')
    rc={p.stem:int(p.read_text()) for p in (r/'meta').glob('*.rc') if not p.stem.startswith('35Close')}
    assert {k:v for k,v in rc.items() if v}=={'35X':1,'35XMid':1}
    for s in '35A 35AMid 35B 35BMid 35XRetry 35XMidReady 35BDTU 35BMidDTU 35BCache 35BMidCache 35C1 35C2 35C3 35C3Read 35Scalar'.split():assert rc[s]==0
    assert {p.parent.parent.name for p in r.glob('35*/scan*/sealed.json')}==set(STAGES)
    index=freeze35(STAGES,DEV)
    D=defaultdict(list);versions={io.sha(p) for p in r.glob('source/*/experiments/r35*.py')}
    jobs=[];unique=0
    for s in STAGES:
        assert len(list((r/s).glob('scan*/sealed.json')))==4
        for n in DEV:
            d,q,h=receipt35(n,s)
            assert h==index[s][str(n)] and q['code'] in versions and q['support'] in versions
            assert q.get('violations',0)==0
            lock={q['inputs']:q['lock']} if s.endswith('DTU') else q['lock']
            assert lock==freeze35(list(lock),DEV),(s,n,'lock')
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
            if s.endswith('DTU'):
                assert q['seed']==23 and len(q['arms'])==9
                a=list(csv.DictReader((d/'formal.csv').open()))
                assert [u['arm'] for u in a]==q['arms'] and len(set(u['canonical'] for u in a))==q['runs']
                unique+=q['runs']
                for u in a:
                    k=u['arm'];m=q['bank'][k]
                    assert m['sha']==u['mesh'];jobs.append((scoped(m['path']),m['sha']))
                    z=verify(n,u['canonical'],m,d,23)
                    assert u['verified']==q['files'][u['canonical']+'/verified.json']
                    for t in ('keep','mean','cap20','cap50','F1','F2','F5','F10','s2d_keep','d2s_keep'):
                        assert abs(float(u[t])-float(z[t]))<1.e-9
    def check(p):
        io.verified(p[0],p[1]);return p[0].stat().st_size
    with ThreadPoolExecutor(4) as pool:size=sum(pool.map(check,set(jobs)))
    assert len(D['formal'])==72 and unique==70 and len(D['stages'])==56
    assert len(D['views'])==3600 and len(D['view_hashes'])==1800 and len(D['repeat'])==200
    assert len({(a['stage_name'],a['scan'],a['camera'],a['arm'],a['part']) for a in D['views']})==3600
    assert len(D['repeat_metrics'])==400
    repeat={k:max(abs(float(a[k])) for a in D['repeat_metrics']) for k in ('L5','L200','psnr','ssim','miss','within5')}
    for name,tags,keys in [('views',['35X','35XMid'],'L5 L200 psnr ssim good_rate miss_rate'),('formal',['35BDTU','35BMidDTU'],'keep mean cap20 F1 F5 d2s_keep s2d_keep')]:
        for s in tags:
            a=[v for v in D[name] if v['stage_name']==s and v.get('part','fg')=='fg']
            arms=sorted(set(x['arm'] for x in a));assert len(arms)==9
            for k in keys.split():
                y={}
                for arm in arms:
                    y[arm]=[]
                    for n in DEV:
                        z=[float(u[k]) for u in a if u['scan']==str(n) and u['arm']==arm]
                        assert len(z)==(25 if name=='views' else 1)
                        y[arm].append(np.mean(z))
                for b in arms:
                    if b!='Pair':D['paired'].append(dict(stage_name=s,metric=k,method='Pair',ref=b,**compare(y['Pair'],y[b])))
    a=[v for v in D['outcomes'] if v['stage_name']=='35C3Read']
    assert len(a)==4500 and all(int(v['commit']) for v in a)
    assert len({(v['scan'],v['omitted'],v['arm'],v['region']) for v in a})==len(a)
    assert all(int(v['after'])-int(v['before'])==int(v['net'])==int(v['gain'])-int(v['loss']) for v in a)
    for region in ('hidden','all','observed'):
        z=[v for v in a if v['region']==region]
        y={arm:[sum(int(v['net']) for v in z if v['arm']==arm and v['scan']==str(n)) for n in DEV] for arm in sorted(set(v['arm'] for v in z))}
        assert len(y)==125
        for label,ref in [('Exclusive_N','Sum_N'),('Exclusive_N','Near_N'),('Exclusive_N','OldNear_N'),('AllOracle','Exclusive_N'),('Oracle_Depth','No_Depth'),('RGB_Depth','No_Depth'),('Prior_Depth','No_Depth')]:
            D['paired'].append(dict(stage_name='35C3Read',metric=region,method=label,ref=ref,**compare(y[label],y[ref])))
    ledger=list((r/'recovery').glob('*.json'));assert len(ledger)==unique
    for p in ledger:assert p.with_suffix('.done').is_file()
    total=sum(sum(v[2] for v in io.read(p)['stat'].values()) for p in ledger)
    dest=r/f'closure-v{version}';dest.mkdir()
    tables={}
    for k,v in sorted(D.items()):
        file=dest/(k+'.csv');fields=list(dict.fromkeys(t for a in v for t in a))
        with file.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(v)
        tables[k]=io.sha(file)
    report=dict(index=index,counts={k:len(v) for k,v in D.items()},tables=tables,script=io.sha(Path(__file__)),rc=rc,
        dev=DEV,bytes_checked=size,unique_official_evals=unique,reclaimed=total,repeat_max=repeat,video=0,utc=datetime.now(timezone.utc).isoformat())
    io.put(dest/'verified.json',report)
    print('VERIFIED_TOTAL',len(index),len(jobs),unique,size,total,report['counts'],repeat,flush=True)
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round35-verified-v{version}.tar.gz'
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
    for p in r.glob('source/*/experiments/r35*.py'):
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
