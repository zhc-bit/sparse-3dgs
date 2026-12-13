"""25. Validate original and counterfactual chains, compare locked routes and package small outputs."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib
PH='25A1 25A2 25A3 25A4 25B1 25B2 25B3 25D1 25D2'.split()
def archive(ver):
    r=folder('R25');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=PH+['25A0','25C0','25C1','25C2','25C3','25deps','25deps2']
    for name in phases:rc(r/'meta'/(name+'.rc'))
    D=defaultdict(list);banks={};seen=set();digests={}
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in NS} for s in PH}
    sig['25C1']={str(j):io.sha(r/'25C1'/f'syn{j}'/'sealed.json') for j in range(1,9)}
    mp=r/'model/difix_ref/verified.json';mdl=io.read(mp);banks['model']=io.sha(mp)
    assert len(mdl['files'])==19
    for a in mdl['files']:
        p=mp.parent/a['path'];assert p.stat().st_size==a['size']
        check(p,a['sha256']);add('weights','25A0',a)
    (out/'model-verified.json').write_bytes(mp.read_bytes())
    def stage(s,d,n):
        p=d/('verified.json' if s=='25C2' else 'sealed.json')
        q=io.read(p)
        for f,h in q['files'].items():
            check(d/f,h)
            if f.endswith('.csv'):
                for u in rows(d/f):add(s+'_'+Path(f).stem,s,u)
        add('stages',s,dict(scan=n,seal=io.sha(p),files=len(q['files']),seconds=q['seconds'],code=q.get('code',q.get('source'))))
        return q
    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            d=r/s/scan;q=stage(s,d,num);assert int(q['scan'])==num
            if s=='25A1':
                for a,ss in q['prior'].items():
                    assert ss=={str(i):io.sha(folder('R24')/a/f'scan{i}'/'sealed.json') for i in NS}
            elif s in ('25A4','25B3'):
                assert q['prior']=={j:sig[j] for j in (('25A2','25A3') if s=='25A4' else ('25A2','25B1'))}
            else:assert q['prior']==sig[q['src']],s
            if s in ('25B2','25D2'):
                count=602 if s=='25B2' else 354
                assert len(rows(d/'pair.csv'))==8*count and len(rows(d/'rgb.csv'))==4*count
                assert len(rows(r/q['src']/scan/'states.csv'))==count
                if s=='25D2':assert q['anchor']==sig['25B2'][n]
        print('CHECK',n,len(D['stages']),len(digests),flush=True)
    for s in ['25C0','25C1','25C3']:
        for j in range(1,3 if s=='25C0' else 9):
            q=stage(s,r/s/f'syn{j}',j)
            if s=='25C3':assert q['prior']==sig['25C1'] and q['unique']==176
            else:
                assert q['model']==banks['model'] and q['ref']==mdl['ref'] and q['count']==(2 if s=='25C0' else 128)
    assert stage('25C2',r/'25C2',0)['prior']==sig['25C1']
    counts={'stages':55,'25A1_views':32,'25A1_pair':224,'25A2_tasks':76,'25A2_views':3648,'25A2_source':228,
       '25A3_poses':336,'25A3_tracks':552,'25A3_summary':138,'25A4_audit':621,'25A4_decisions':414,
       '25B1_states':2408,'25B1_source':7224,'25B2_pair':19264,'25B2_rgb':9632,'25B3_support':2400,'25B3_area':152,
       '25C0_outputs':4,'25C1_outputs':1024,'25C2_images':3072,'25C2_states':768,'25C2_summary':12,'25C3_pair':14336,
       '25D1_states':1416,'25D1_source':4248,'25D2_pair':11328,'25D2_rgb':5664}
    for name,c in counts.items():assert len(D[name])==c,(name,c,len(D[name]))
    for arm in ('25B2','25D2'):
        buckets=defaultdict(list)
        for x in D[arm+'_pair']:
            if x['arm']=='hold':continue
            buckets[tuple(x[k] for k in ['scan','parent','budget','arm','part','kind'])].append(x)
        for (n,p,b,a,m,k),u in buckets.items():
            assert len(u)=={'1':8,'4':16,'8':1}[b]
            by={t['idx']:t for t in u};options={'uniform':u}
            for x in D['25B1_choices']:
                if (x['scan'],x['budget'])==(n,b):options[x['policy']]=[by[x['idx']]]
            for label,t in options.items():
                safe=np.array([float(x['safe']) for x in t])
                vec=lambda name:np.array([float(x[name]) for x in t])
                stats={name:vec(name).mean() for name in ['L','delta','net5','db','rel','H','psnr','added']}
                guard={name+'_safe':(vec(name)*safe).mean() for name in ['delta','net5','db','H']}
                key=arm,n,p,b,a,m,k,label;assert key not in seen;seen.add(key)
                add('route',arm,dict(scan=n,parent=p,budget=b,arm=a,part=m,kind=k,policy=label,
                        safe=safe.mean(),maximum=vec('H').max(),**stats,**guard))
    totals=defaultdict(list)
    group=['stage_name','parent','budget','arm','part','kind','policy']
    for x in D['route']:totals[tuple(x[k] for k in group)].append(x)
    for key,t in totals.items():
        assert {int(x['scan']) for x in t}==set(NS) and len(t)==4
        a=dict(zip(group,key))
        a.update({k:np.mean([float(x[k]) for x in t]) for k in t[0] if k not in group+['scan','maximum']})
        a.update(worst=max(x['maximum'] for x in t),win=sum(x['delta']>0 for x in t))
        a.update({'s'+x['scan']:x['delta'] for x in t});D['summary'].append(a)
    for name,body in D.items():
        cols=list(dict.fromkeys(k for x in body for k in x))
        table(out/(name+'.csv'),[{k:x.get(k) for k in cols} for x in body])
    print('VERIFIED_TABLES',[(k,len(v)) for k,v in D.items()],flush=True)
    big=[];pack=[]
    for label,a in roots.items():
        for item in sorted(a.iterdir()):

            if item.name.startswith('closure') or item.name in ['tmp','milestones'] or item.is_symlink():continue
            if not (item.name.startswith(('25','6F','run')) or item.name in ('meta','inbox','source','logs','controls') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('25close') or p.name in ('operations.log','telemetry.csv'):continue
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
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},archived_video=False,synthetic_diffusion=1024,new_DTU_generation=False,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round25-verified-v{ver}.tar.gz'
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
