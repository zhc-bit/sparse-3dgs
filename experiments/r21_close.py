"""Round 21 dual-root closeout. Do not mutate the old job or follow directory aliases in tar."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
import os,sys,argparse,hashlib
from collections import defaultdict
OLD='21A1 21A2 21B1 21B2 21B2reg 21B3 21B4 21C3a 21C3b'.split()
NEW='21C1 21C1b 21C2 21C2pair 21C2stress 21C2b 21C2bpair 21C2d 21C2dreg 21C2r 21C2rreg 21C3c 21C3d 21C3dreg 21C4 21D1 21D2 21E1R 21E2 21E2pair 21E2stress 21E2joint 21E2area'.split()
MESH={'21B2':10,'21C2d':12,'21C2r':4,'21C3d':13}
def check(p,h):
    p=scoped(p)
    assert p.is_file() and io.sha(p)==h,p
def archive(ver):
    old=folder('OLD21');r=folder('R21');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'1391420':old,'13132146':r}
    # Identify stress output by the authenticated source instead of assuming a suffix.
    phases=[]
    for key,root in roots.items():
        for f in root.glob('21*/scan24/sealed.json'):
            x=f.parents[1]
            if x.is_symlink() or x.name=='21E1':continue
            phases.append(x.name)
    expected=set(OLD+NEW)
    assert expected<=set(phases),(expected-set(phases),set(phases)-expected)
    assert len(set(phases))==len(phases)
    print('STAGES',len(phases),sorted(phases),flush=True)
    for stage in phases:
        root=old if stage in OLD else r
        if stage in MESH:
            for k in ['build','seal','replay','weak']+(['score23'] if stage!='21B2' else []):rc(root/'meta'/(stage+k+'.rc'))
        else:rc(root/'meta'/(stage+'.rc'))
    for job in ['21B2r106','21B2rscore23']:rc(r/'meta'/(job+'.rc'))
    end=datetime.fromisoformat((r/"meta/end-observation").read_text().strip()); logs=list(csv.reader((r/"logs/telemetry.csv").open())); last=[datetime.strptime(x[0],"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc) for x in logs[-2:]]
    assert {int(x[1]) for x in logs[-2:]}=={0,1} and all(-1.<(end-a).total_seconds()<15 for a in last)
    assert int((r/'meta/21E1.rc').read_text())==1
    D=defaultdict(list);banks={};seen=set()
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    for n in NS:
        k=f'scan{n}';sig={}
        for s in sorted(phases):
            root=old if s in OLD else r;d=root/s/k
            x=io.read(d/'sealed.json');assert x['scan']==n
            sig[s]=io.sha(d/'sealed.json')
            add('stages',s,dict(scan=n,job=str(root.name),source=sig[s],files=len(x.get('files',{})),seconds=x.get('seconds'),code=x.get('code')))
            for f,h in x.get('files',{}).items():check(d/f,h)
            if s in ('21C2','21C2b','21E2'):
                check(d/'input.json',x['source'])
                u=io.read(d/'input.json')
                for f,h in u.get('files',{}).items():check(d/f,h)
                if 'stats' in u:check(d/'reach.csv',u['stats'])
                if s=='21C2b':
                    check(d/'raster.json',u['events'])
                    for f,h in io.read(d/'raster.json')['files'].items():check(d/f,h)
            if 'stage' in x and isinstance(x.get('source'),str) and isinstance(x['stage'],str) and x['stage'] in phases:
                check(r/x['stage']/k/'sealed.json',x['source'])
            if s.endswith('reg'):
                check(root/s[:-3]/k/'actual/verified.json',x['source']);assert x['cpu_error']<1.e-7
            for f in ['pair','area','budget','decision','joint','reach','regions','proof','bounds','profile','phase']:
                if (d/(f+'.csv')).exists():
                    for item in rows(d/(f+'.csv')):add(f,s,item)
            if s not in MESH:continue
            fr=root/('6F'+s)/'frozen.json';b=io.read(fr)[k];banks[s]=io.sha(fr)
            assert b==x['bank']
            for v in b.values():check(Path(v['path']),v['sha'])
            actual=d/'actual';rec=io.read(actual/'verified.json')
            assert rec['bank']==banks[s]
            for f,h in rec['files'].items():check(actual/f,h)
            keys=sorted(set(b)-{'A0','clean','x_pair_mix','x_raw_one'})
            assert len(keys)==MESH[s]
            reports=rows(actual/'report.csv');assert sorted(q['arm'] for q in reports)==keys
            for z in reports:add('actual',s,z)
            for z in rows(actual/'parts.csv'):add('partition',s,z)
            wk=[q for q in rows(root/s/'weak'/'weak.csv') if int(q['scan'])==n]
            assert len(wk)==len(keys)+2 and set(q['arm'] for q in wk)==set(keys+['A0','x_pair_mix'])
            for q in wk:
                assert q['mesh_sha']==b[q['arm']]['sha']
                add('weak',s,q)
            for arm in keys:
                valid=[u for u in ([old/'21B2',r/'21B2r'] if s=='21B2' else [root/s])
                              if (u/'uncut'/arm/k/'verified.json').is_file()]
                assert len(valid)==1,(s,n,arm,valid)
                u=valid[0];a=io.read(u/'uncut'/arm/k/'verified.json')['row']
                rowid=(s,arm,n);assert rowid not in seen;seen.add(rowid)
                f=u/'dtu'/arm/k;rc(f/'score.rc')
                check(f/'output'/'dtueval-trace.json',a['trace_sha'])
                p=io.read(f/'output'/'dtueval-trace.json')['inputs']
                assert int(p['seed'])==23 and int(p['scan'])==n and a['mesh']==p['mesh']==b[arm]['sha']
                assert a['arm']==arm and int(a['scan'])==n and np.isfinite(a['keep'])
                add('formal',s,dict(a,origin=str(u.relative_to(u.parent.parent)),seed=23))
            if s!='21B2':
                a=d/'actual'/'hits.npz';p=r/({'21C2d':'21C2bpair','21C2r':'21C2pair','21C3d':'21C3c'}[s])/k/'hits.npz'
                with np.load(a) as A,np.load(p) as P:
                    for arm in keys:
                        y,z=A[arm],P[arm];valid=np.isfinite(y)&np.isfinite(z)
                        diff=np.abs(y[valid]-z[valid]);assert y.shape==z.shape and not np.isnan(y).any()
                        add('replay_check',s,dict(scan=n,arm=arm,N=len(y),miss=int((np.isfinite(y)^np.isfinite(z)).sum()),
                            over01=int((diff>.1).sum()),max_mm=float(diff.max()),mean_mm=float(diff.mean())))
        print('CHECK',n,len(D['stages']),len(seen),flush=True)
    for key,count in dict(stages=len(phases)*4,formal=156,actual=156,weak=188,budget=648,replay_check=116).items():
        assert len(D[key])==count,(key,len(D[key]),count)
    geo={}
    for s in MESH:
        for name in sorted(set(q['arm'] for q in D['formal'] if q['stage_name']==s)):
            def get(t):return sorted([q for q in D[t] if q['arm']==name and q['stage_name']==s],key=lambda x:int(x['scan']))
            f=get('formal');w=get('weak');a=get('actual');assert len(f)==len(w)==len(a)==4
            line=dict(arm=name,mean_actual_L=float(np.mean([float(q['L']) for q in a])),
              weak_F5=float(np.mean([float(q['F5']) for q in w])),CD=float(np.mean([float(q['keep']) for q in f])))
            line.update({f'CD{n}':float(q['keep']) for n,q in zip(NS,f)})
            add('summary',s,line)
    for name,body in D.items():
        cols=list(dict.fromkeys(k for x in body for k in x))
        table(out/(name+'.csv'),[{k:x.get(k) for k in cols} for x in body])
    print('VERIFIED_TABLES',[(k,len(v)) for k,v in D.items()],flush=True)
    big=[];pack=[]
    for label,a in roots.items():
        for item in sorted(a.iterdir()):
            if item.name.startswith('closure') or item.name in ['tmp','milestones'] or item.is_symlink():continue
            if not (item.name.startswith(('21','6F','run')) or item.name in ('meta','inbox','source','logs','controls') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('21close') or p.name=='operations.log':continue
                name=label+'/'+str(p.relative_to(a))
                if p.suffix in ('.npy','.npz','.ply','.png','.bin','.pt','.pth') or p.stat().st_size>80_000_000:
                    big.append(dict(path=name,bytes=p.stat().st_size,sha256=io.sha(p)))
                elif p.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx','.toml','.yml'):
                    pack.append((p,name))
        if (a/'logs'/'operations.log').exists():
            (out/(label+'-operations.log')).write_bytes((a/'logs'/'operations.log').read_bytes())
        print('INVENTORY',label,len(big),len(pack),flush=True)
    table(out/'on_disk.csv',big)
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},video=False,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round21-verified-v{ver}.tar.gz'
    assert len(set(n for p,n in pack))==len(pack)
    with tarfile.open(dst,'x:gz',compresslevel=4) as z:
        for p,name in pack:z.add(p,arcname=name,recursive=False)
    with tarfile.open(dst,'r:gz') as z:
        assert len(z.getnames())==len(pack)
        assert json.loads(z.extractfile(str((out/'verified.json').relative_to(r))).read())==io.read(out/'verified.json')
        for k,h in status['tables'].items():
            assert hashlib.sha256(z.extractfile(str((out/(k+'.csv')).relative_to(r))).read()).hexdigest()==h
    h=io.sha(dst);dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('ARCHIVE',len(D['stages']),len(seen),len(big),len(pack),dst.stat().st_size,h,flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--version',type=int,default=1)
    archive(q.parse_args().version)
