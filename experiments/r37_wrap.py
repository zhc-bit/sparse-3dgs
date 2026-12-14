"""Revalidate frozen states, paired comparisons, replay provenance and compact evidence."""
from .r37_state import *
from .r34_wrap import compare
from .r33_close import digest as digest_bytes
import csv,argparse,json,tarfile,io as bio
from collections import defaultdict
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor


STAGES={k:ns for ns,b in ((DEV,''),(TRANSFER,'T')) for k in
    ['37'+a+b for a in 'Ar B HB D HD E EB ELB EX ELX FB FX FD'.split()]+
    ['37'+a+b+'r' for a in ('C','HC')]}
FAIL={'37A':1,'37AT':71,'37C':1,'37CT':71,'37HC':71,'37HCT':71}
def bundle(version):
    r=folder('R37')
    rc={p.stem:int(p.read_text()) for p in (r/'meta').glob('*.rc') if not p.stem.startswith('37Close')}
    assert {k:v for k,v in rc.items() if v}==FAIL,rc
    for s in STAGES:assert rc[s]==0
    assert {p.parent.parent.name for p in r.glob('37*/scan*/sealed.json')}==set(STAGES)
    index={s:freeze37([s],ns)[s] for s,ns in STAGES.items()}
    D=defaultdict(list);versions={io.sha(p) for p in r.glob('source/*/experiments/r37*.py')}
    jobs=[];verified_inputs={};refhash={};matches=0
    for s,ns in STAGES.items():
        assert len(list((r/s).glob('scan*/sealed.json')))==len(ns)
        for n in ns:
            d,q,h=receipt37(n,s)
            assert h==index[s][str(n)] and q['code'] in versions and q['support'] in versions
            assert q.get('violations',0)==0,(s,n,q.get('violations'))
            assert q['lock']==freeze37(list(q['lock']),ns),(s,n,'lock')
            if q['type']=='cloud':
                assert all(a['error']<1.e-8 for a in q['checks'].values())
            if q['type']=='commit':
                cap=3*H*W//q['ratio']
                with np.load(sealed37(n,s,'decision.npz'),allow_pickle=False) as f:
                    for k in q['arms'][1:]:
                        ids=f['id_'+k];assert len(ids)==cap==len(set(ids.tolist()))
                        key=(n,cap,k)
                        if key in verified_inputs and k in ('Random','Pivot','Share'):
                            assert q['identity'][k]==verified_inputs[key],(s,n,k)
                        verified_inputs[key]=q['identity'][k]
            if q['type']=='readout':
                cap=receipt37(n,q['src'])[1]['ratio']
                with (d/'view_hashes.csv').open() as f:
                    for row in csv.DictReader(f):
                        k=n,row['view'],row['arm'],0 if row['arm']=='Parent' else cap
                        if row['arm'] in ('Parent','Raw','Random','Pivot','Share'):
                            if k in refhash:assert refhash[k]==row,(s,n,k);matches+=1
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
    assert matches==2250,matches
    for k,num in dict(stages=150,views=31500,view_hashes=15750,safety=5220,cloud=720,virtual=720,choices=420).items():
        assert len(D[k])==num,(k,len(D[k]),num)
    strict=D['safety']
    assert not any(int(u['bad']) for u in strict)
    assert len({(a['stage_name'],a['scan'],a['camera'],a['arm'],a['part']) for a in D['views']})==31500
    assert all(float(x['Pivot'])==int(x['fill']) and int(x['base'])==int(x['dif'])==0 for x in D['virtual'])
    for a in D['used']:
        ref=next(z for z in D['virtual'] if z['scan']==a['scan'] and z['idx']==a['idx'])
        assert int(a['won'])==int(ref['fill']) and int(a['joint'])==int(ref['together'])
    stats=defaultdict(dict);V=defaultdict(list);A=defaultdict(list);allz=defaultdict(list)
    def key(v):return v['stage_name'],int(v['scan']),v['arm']
    for v in D['zones']:
        assert float(v['net'])==float(v['gain'])-float(v['loss'])==float(v['final'])-float(v['initial'])
        if v['zone']=='blocked':A[key(v)].append(v)
        allz[key(v)].append(v)
    for v in D['views']:V[(*key(v),v['part'])].append(v)
    keys='L5 L200 psnr ssim good_rate miss_rate'.split()
    sums=['n','net','loss','gain','fill','fill5']
    for (s,n,a,part),rows in sorted(V.items()):
        assert len(rows)==len(set(u['camera'] for u in rows))==25
        z=A[s,n,a];b=allz[s,n,a]
        for region,subset in [('all25',rows),('new21',[x for x in rows if x['subset']=='other']),('old4',[x for x in rows if x['subset']=='side'])]:
            assert len(subset) in (4,21,25)
            rec={k:np.mean([float(u[k]) for u in subset]) for k in keys}
            rset=set(q['camera'] for q in subset)
            rec.update({k:int(sum(float(u[k]) for u in z if u['camera'] in rset)) for k in sums})
            rec.update({'all_'+k:int(sum(float(u[k]) for u in b if u['camera'] in rset)) for k in sums})
            if part=='fg' and region=='all25':stats[s,n,a]=rec
            D['scenes'].append(dict(stage=s,scan=n,arm=a,part=part,region=region,**rec))
    def compare37(s,key,data,main):
        for k,v in data.items():
            if k==main:continue
            D['paired'].append(dict(stage=s,metric=key,method=main,ref=k,**compare(data[main],v)))
    for ns,b in [(DEV,''),(TRANSFER,'T')]:
        for s,main in [('37C'+b+'r','Pivot'),('37HC'+b+'r','Pivot'),('37EX'+b,'Signed'),('37ELX'+b,'Signed'),('37FX'+b,'Grid')]:
            arms=sorted(a for t,i,a in stats if t==s and i==ns[0])
            for metric in keys+['net','loss','fill','fill5','all_net','all_loss']:
                y={k:np.array([stats[s,n,k][metric] for n in ns]) for k in arms}
                if main=='Signed':
                    for tail in ['','Share']:
                        y['RndMean'+tail]=np.mean([y['Rnd'+str(i)+tail] for i in range(1,4)],0)
                    for ref in ['Pose','Distance','Total','RndMean']:
                        z=(y[main]-y[ref])-(y[main+'Share']-y[ref+'Share'])
                        D['interactions'].append(dict(stage=s,metric=metric,ref=ref,**compare(z,np.zeros(len(z)))))
                compare37(s,metric,y,main)
        for s in ('37D'+b,'37HD'+b,'37FD'+b):
            c=[v for v in D['cloud'] if v['stage_name']==s and v['selection']=='geometry']
            for key2 in 'p1 p2 p5 new1 new2 new5 mm bad after c20'.split():
                y={k:np.array([float(next(u for u in c if u['arm']==k and int(u['scan'])==n)[key2]) for n in ns]) for k in sorted(set(u['arm'] for u in c))}
                compare37(s,key2,y,'Grid' if s.startswith('37F') else 'Pivot')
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
    package=r/'milestones';package.mkdir(exist_ok=True);f=package/f'round37-verified-v{version}.tar.gz'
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
    for p in r.glob('source/*/experiments/r37*.py'):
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
