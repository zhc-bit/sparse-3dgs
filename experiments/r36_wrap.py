"""Revalidate frozen states, paired comparisons, replay provenance and compact evidence."""
from .r36_state import *
from .r34_wrap import compare
from .r33_close import digest as digest_bytes
import csv,argparse,json,tarfile,io as bio
from collections import defaultdict
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor

STAGES={k:ns for ns,b in ((DEV,''),(TRANSFER,'T')) for k in
    ['36'+a+b for a in ['A','B','C','D','DX','E']]+
    ['36F'+str(i)+b+t for i in range(1,5) for t in ('','D','X')]}
def bundle(version):
    r=folder('R36')
    rc={p.stem:int(p.read_text()) for p in (r/'meta').glob('*.rc') if not p.stem.startswith('36Close')}
    assert {k:v for k,v in rc.items() if v}=={},rc
    for s in STAGES:assert rc[s]==0
    assert {p.parent.parent.name for p in r.glob('36*/scan*/sealed.json')}==set(STAGES)
    index={s:freeze36([s],ns)[s] for s,ns in STAGES.items()}
    D=defaultdict(list);versions={io.sha(p) for p in r.glob('source/*/experiments/r36*.py')}
    jobs=[];verified_inputs={};refhash={};matches=0
    for s,ns in STAGES.items():
        assert len(list((r/s).glob('scan*/sealed.json')))==len(ns)
        for n in ns:
            d,q,h=receipt36(n,s)
            assert h==index[s][str(n)] and q['code'] in versions and q['support'] in versions
            assert q.get('violations',0)==0,(s,n,q.get('violations'))
            assert q['lock']==freeze36(list(q['lock']),ns),(s,n,'lock')
            if q['type']=='support':
                assert all(a['error']<1.e-8 for a in q['checks'].values())
            if q['type']=='extension':
                with np.load(sealed36(n,s,'bank.npz'),allow_pickle=False) as f:
                    ids=f['diag_id'];assert len(ids)==q['stats']['picked']==len(set(ids.tolist()))
                    verified_inputs[n,s]=ids
            if q['type']=='readout':
                with (d/'view_hashes.csv').open() as f:
                    for row in csv.DictReader(f):
                        k=n,row['view'],row['arm']
                        if row['arm']=='Parent' or (s in ['36B','36BT','36DX','36DXT'] and row['arm'] in ('Raw','Tangent','Near')):
                            if k in refhash:assert refhash[k]==row;matches+=1
                            else:refhash[k]=row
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
    assert matches==2000,matches
    for n in [*DEV,*TRANSFER]:
        b='T' if n in TRANSFER else ''
        pool=verified_inputs[n,'36F4'+b]
        assert all(np.isin(a,pool).all() for (i,t),a in verified_inputs.items() if i==n)
        assert np.isin(verified_inputs[n,'36F3'+b],verified_inputs[n,'36F1'+b]).all()
    for k,num in dict(stages=180,views=35500,view_hashes=17750,safety=9450,motion=24840,coverage=200,precision=1600,rotation=30).items():
        assert len(D[k])==num,(k,len(D[k]),num)
    assert all(float(x['error'])==0. for x in D['rotation'])
    strict=[v for v in D['safety'] if int(v['strict'])]
    assert len(strict)==7650 and not any(int(u['bad']) for u in strict)
    assert len({(a['stage_name'],a['scan'],a['camera'],a['arm'],a['part']) for a in D['views']})==35500
    stats=defaultdict(dict);V=defaultdict(list);A=defaultdict(list)
    def key(v):return v['stage_name'],int(v['scan']),v['arm']
    for v in D['zones']:
        assert float(v['net'])==float(v['gain'])-float(v['loss'])==float(v['final'])-float(v['initial'])
        if v['zone']=='blocked':A[key(v)].append(v)
    for v in D['views']:
        if v['part']=='fg':V[key(v)].append(v)
    keys='L5 L200 psnr ssim good_rate miss_rate'.split()
    for (s,n,a),rows in sorted(V.items()):
        assert len(rows)==len(set(u['camera'] for u in rows))==25
        z=A[s,n,a]
        r={k:np.mean([float(u[k]) for u in rows]) for k in keys}
        r.update({k:int(sum(float(u[k]) for u in z)) for k in ['n','net','loss','gain','fill','fill5']})
        assert r['n']>0
        stats[s,n,a]=r
        D['scenes'].append(dict(stage=s,scan=n,arm=a,**r))
    for ns,b in [(DEV,''),(TRANSFER,'T')]:
        seeds=['36DX'+b,'36F1'+b+'X','36F2'+b+'X']
        for s in ['36B'+b,*seeds,'36F3'+b+'X','36F4'+b+'X','seeds'+b]:
            env=seeds if s=='seeds'+b else [s]
            arms=sorted(a for t,i,a in stats if t==env[0] and i==ns[0])
            for metric in keys+['net','loss','fill','fill5']:
                Y={k:np.array([[stats[t,n,k][metric] for t in env] for n in ns]) for k in arms}
                main='Near' if s.startswith('36B') else 'Local'
                for k in arms:
                    if k==main:continue
                    y=Y[main]-Y[k]
                    D['paired'].append(dict(stage=s,metric=metric,method=main,ref=k,
                       **compare(Y[main].mean(1),Y[k].mean(1))))
                    if len(env)>1:
                        for n,v,a in zip(ns,y,Y[main]):
                            D['seeds'].append(dict(stage=s,scan=n,metric=metric,method=main,ref=k,mean=v.mean(),
                               deviation=v.std(ddof=1),lowest=v.min(),highest=v.max(),raw_sd=a.std(ddof=1),
                               above=int((v>0.).sum()),below=int((v<0.).sum()),values=' '.join(map(str,v))))
    r=folder('R36')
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
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round36-verified-v{version}.tar.gz'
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
    for p in r.glob('source/*/experiments/r36*.py'):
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
