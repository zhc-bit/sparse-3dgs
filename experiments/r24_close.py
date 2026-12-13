"""Verify the round-24 input/output chain, coverage controls, time controls and chart measurements."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib
PH='24A1 24A2 24B1 24B2 24B3 24B4 24B5 24B6 24C1 24C2 24C3 24C4V 24C5 24D0 24D1 24D2 24D3 24D3T'.split()
BASES={'24B4':('24B3',116),'24C2':('24C1',145),'24D3':('24D2',289)}
METHODS='matched response direct nullstep simple real4 wrong4'.split()
def archive(ver):
    r=folder('R24');k='24B6';out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=PH
    for name in PH+['24B6seal','24B6g0','24B6g1','24B6g2']:rc(r/'meta'/(name+'.rc'))
    D=defaultdict(list);banks={};seen=set();digests={}
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in NS} for s in PH}
    bank=io.read(r/'6F24B6/frozen.json');banks[k]=io.sha(r/'6F24B6/frozen.json')
    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            d=r/s/scan;q=io.read(d/'sealed.json');assert int(q['scan'])==num
            for file,h in q.get('files',{}).items():check(d/file,h)
            add('stages',s,dict(scan=num,seal=sig[s][n],files=len(q.get('files',{})),seconds=q.get('seconds'),code=q.get('code')))
            if s=='24A1':assert len(rows(d/'renders.csv'))==40
            if s in ['24A2','24B1','24B2','24C1','24C4V','24D0','24D1','24D2']:
                src={'24A2':'24A1','24B1':'24A2','24B2':'24B1','24C1':'24B2','24C4V':'24C1','24D0':'24A1','24D1':'24D0','24D2':'24D1'}[s]
                assert q['prior']==sig[src],s
            if s=='24B3':
                assert all(sig[b][n]==h for b,h in q['prior'].items())
                assert len(rows(d/'diagnostics.csv'))==8
            if s=='24C1':assert q['action_source']==sig['24B3'][n]
            if s=='24C5':
                assert q['prior']=={src:sig[src] for src in ('24B1','24C1')}
                assert len(rows(d/'policies.csv'))==180 and len(rows(d/'coverage.csv'))==72
            if s=='24D0':
                assert len(q['receipts'])==6
                assert len(rows(d/'poses.csv'))==96
            if s=='24D1':
                a=rows(d/'readout.csv');assert len(a)==144
                assert len({v['file'] for v in a if v['file']})==q['unique']
                assert all(v['file'] in q['files'] for v in a if int(v['used']))
            if s in BASES:
                src,nstate=BASES[s]
                assert q['prior']==sig[src] and q['stage']==src
                srcdir=r/src/scan
                assert len(rows(srcdir/'states.csv'))==nstate
                assert len(rows(srcdir/'source.csv'))==3*nstate
                assert len(rows(d/'rgb.csv'))==4*nstate and len(rows(d/'pair.csv'))==8*nstate
            if s in ['24B5','24C3']:
                assert q['results']==sig[q['src']] and q['plans']==sig['24B1']
            if s=='24D3T':
                assert q['prior']==sig['24D3'] and q['states']==sig['24D2']
            if s=='24C4V':
                # Compare every completed row in the unbounded control. In-progress controls stay separately recoverable.
                old=r/'24C4'/scan
                ok=(old/'sealed.json').exists()
                if (old/'support.csv').exists():
                    previous=rows(old/'support.csv');now=rows(d/'support.csv')
                    assert len(now)==120 and len(previous)<=120
                    field=lambda t:{a:b for a,b in t.items() if a!='err'}
                    assert all(field(x)==field(y) for x,y in zip(previous,now))
                    if ok:assert len(previous)==120
                    add('recheck',s,dict(scan=num,rows=len(previous),complete=int(ok)))
            if s==k:
                assert q['source']==sig['24B3'][n] and q['bank']==bank[scan]
                assert len(q['bank'])==1+len(METHODS)*len(TARGETS)
                keys={'std':('std',-1)}
                keys.update({m+str(c):(m,c) for m in METHODS for c in TARGETS})
                assert set(q['bank'])==set(keys)
                for j,(method,cam) in keys.items():
                    mesh=q['bank'][j];check(Path(mesh['path']),mesh['sha'])
                    f=r/s/'dtu'/j/scan;rc(f/'score.rc');a=io.read(r/s/'uncut'/j/scan/'verified.json')['row']
                    check(f/'output/dtueval-trace.json',a['trace_sha'])
                    u=io.read(f/'output/dtueval-trace.json')['inputs']
                    assert int(u['scan'])==num and int(u['seed'])==23 and a['mesh']==u['mesh']==mesh['sha']
                    assert a['arm']==j and int(a['scan'])==num and np.isfinite(a['keep'])
                    assert (num,j) not in seen;seen.add((num,j))
                    add('formal',k,dict(a,method=method,cam=cam,seed=23))
            for name in ('renders records scores trials coefficients choices states source diagnostics pair rgb decisions exposures policies layers support sets coverage plans readout matched poses').split():
                p=d/(name+'.csv')
                if p.is_file():
                    for x in rows(p):
                        add(name,s,x)
        print('CHECK',n,len(D['stages']),len(seen),len(digests),flush=True)
    for s in ['24B5','24C3','24D3T']:
        a=io.read(r/s/'verified.json');assert a['scans']==sig[s]
        for f,h in a['files'].items():
            check(r/s/f,h)
            for x in rows(r/s/f):add('group_'+Path(f).stem,s,x)
    pairs=defaultdict(dict)
    for x in D['decisions']:
        label=tuple(x[k] for k in ('stage_name','arm','part','kind','scan','pair'))
        pairs[label][x['policy']]=x
    for d in pairs.values():
        u=d['uniform']
        v=[float(d[a]['delta']) for a in ('left','right')]
        assert abs(np.mean(v)-float(u['delta']))<1.e-9
        u['strict_worse']=sum(t<0 for t in v)*.5
        u['exact_ties']=sum(t==0 for t in v)*.5
    for x in D['formal']:
        group=(x['scan'],x['method'],x['cam'])
        a=[t for t in D['pair'] if t['stage_name']=='24B4' and int(t['scan'])==int(x['scan']) and t['kind']=='median'
           and t['part']=='all' and t['arm']==x['method'] and int(t['cam'])==x['cam']]
        assert len(a)==1,group
        x.update(G=float(a[0]['L']),gain=float(a[0]['delta']),net5=int(a[0]['net5']),psnr=float(a[0]['psnr']))
    for m in ['std']+METHODS:
        a=[x for x in D['formal'] if x['method']==m]
        assert len(a)==(4 if m=='std' else 32)
        v=lambda c:float(np.mean([float(x[c]) for x in a]))
        record={f:v(f) for f in 'keep mean cap20 F5 d2s_keep s2d_keep G gain net5 psnr'.split()}
        add('cd',k,dict(method=m,count=len(a),**record))
        print('CD',m,*[round(record[t],6) for t in ['keep','cap20','F5','G','gain']],flush=True)
    counts={'stages':len(PH)*4,'formal':228,'states':2200,'source':6600,'rgb':8800,'pair':17600,'support':480,
            'coverage':288,'matched':9216,'readout':576,'records':236,'group_summary':6400,'group_main':96,'choices':240}
    for name,c in counts.items():assert len(D[name])==c,(name,c,len(D[name]))
    for name,body in D.items():
        cols=list(dict.fromkeys(k for x in body for k in x))
        table(out/(name+'.csv'),[{k:x.get(k) for k in cols} for x in body])
    print('VERIFIED_TABLES',[(k,len(v)) for k,v in D.items()],flush=True)
    big=[];pack=[]
    for label,a in roots.items():
        for item in sorted(a.iterdir()):
            if item.name=='24C4' and not (a/'meta/24C4.rc').exists():continue
            if item.name.startswith('closure') or item.name in ['tmp','milestones'] or item.is_symlink():continue
            if not (item.name.startswith(('24','6F','run')) or item.name in ('meta','inbox','source','logs','controls') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('24close') or p.name in ('operations.log','telemetry.csv'):continue
                name=label+'/'+str(p.relative_to(a))
                if p.suffix in ('.npy','.npz','.ply','.png','.bin','.pt','.pth') or p.stat().st_size>80_000_000:
                    big.append(dict(path=name,bytes=p.stat().st_size,sha256=digests.get(p) or io.sha(p)))
                elif p.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx','.toml','.yml'):
                    pack.append((p,name))
        if (a/'logs'/'operations.log').exists():
            (out/(label+'-operations.log')).write_bytes((a/'logs'/'operations.log').read_bytes())
        src=a/'logs/telemetry.csv'
        if src.exists():(out/(label+'-telemetry.csv')).write_bytes(src.read_bytes())
        print('INVENTORY',label,len(big),len(pack),flush=True)
    table(out/'on_disk.csv',big)
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},archived_video=True,new_generation=False,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round24-verified-v{ver}.tar.gz'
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
