"""Round 23. Rebuild primary tables, link selection and measurement, and verify the evidence archive."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
import os,sys,argparse,hashlib
from collections import defaultdict
from .r23_pool import TARGETS
T='baseline unbound displaced regular globalfit tangent unsigned both unsigned_reg mixbase mixreg mixboth selfbase selfreg stay'
B={'23A2M':'std narrow small uniform fixed adaptive agree decisive half vis broad opposite shift',
   '23P1M':'original_joint original_color_span tf32_joint tf32_color_span fp32_joint fp32_color_span original_cross_joint original_cx_span fp32_cross_joint fp32_cx_span',
   '23B1aM':T,'23B1bM':T,
   '23C2M':'std '+' '.join(prefix+str(x) for x in TARGETS for prefix in ('cam','rev'))}
S={'23P1':13,'23A2':18,'23B1a':17,'23B1b':17,'23C2':17,'23C4b':57}
E={x+'Eval':x+'M' for x in S}
M=list(E.values())
PH=['23A0','23A1R','23C1','23C4a','23C3R','23C4c','23D1R','23D2']+[t for s in S for t in [s,s+'M',s+'Eval']]
def archive(ver):
    r=folder('R23');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=PH
    found={x.parents[1].name for x in r.glob('23*/scan24/sealed.json')}
    assert found>=set(PH),set(PH)-found
    for s in phases:
        for suffix in ((['build','seal']+(['weakW','score23'] if s in B else [])) if s in M else ['']):rc(r/'meta'/(s+suffix+'.rc'))
    for s in ['23A1','23C3','23D1']:assert int((r/'meta'/(s+'.rc')).read_text())!=0
    D=defaultdict(list);banks={};seen=set();digests={}
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    for n in NS:
        k=f'scan{n}';sig={s:io.sha(r/s/k/'sealed.json') for s in PH}
        for s in phases:
            d=r/s/k;x=io.read(d/'sealed.json');assert x['scan']==n
            add('stages',s,dict(scan=n,job=str(r.name),source=sig[s],files=len(x.get('files',{})),seconds=x.get('seconds'),code=x.get('code')))
            for f,h in x.get('files',{}).items():check(d/f,h)
            if s=='23A0':assert len(x['source'])==8
            if s=='23A1R':assert len(rows(d/'pairs.csv'))==6
            if s in S:
                assert len(x['states'])==S[s] and len(rows(d/'source.csv'))==3*S[s],(s,n,len(x['states']))
                assert all(y['N']==1016064 for y in x['states'].values())
                for k0,h in x['files'].items():
                    if not k0.endswith('/done.json'):continue
                    a=(d/k0).parent;re=io.read(d/k0)
                    assert re['identity']['steps']==180
                    for f,b in re['files'].items():check(a/f,b)
                    add('trained',s,dict(scan=n,arm=k0.split('/')[0],path=k0,sign=h))
                    for fn,tag in [('replay','train'),('trace','optim')]:
                        for z in rows(a/(fn+'.csv')):add(tag,s,dict(z,scan=n,run=k0))
            if s=='23A2':assert x['context']['pair']==sig['23A1R']
            if s in ('23B1a','23B1b'):assert x['context']['priors']['23A2']==sig['23A2']
            if s in ('23C1','23C4a'):
                assert x['base']==sig['23A2'] and len(rows(d/'choices.csv'))==44 and len(rows(d/'trials.csv'))==24
                if s=='23C4a':
                    assert sig['23C1']==x['prior']
                    assert all(float(z['move'])==0 for z in rows(d/'trials.csv') if z['world']=='unchanged')
            if s in ('23C2','23C4b'):
                y=x['context'];assert y['extra']==sig['23A0'] and y['prior']==sig['23A2']
                for i in NS:check(r/('23C1' if s=='23C2' else '23C4a')/f'scan{i}'/'sealed.json',y['choices'][str(i)])
                assert len(rows(d/'observed.csv'))==8
            if s in ('23C3R','23C4c'):
                for a,b in x['prior'].items():assert b==sig[a]
                a=io.read(r/s/'verified.json')
                check(r/s/'summary.csv',a['summary']);assert sig[s]==a['scans'][str(n)]
                if n==NS[0]:
                    for row in rows(r/s/'summary.csv'):add('policy',s,row)
            if s=='23D1R':
                for a,b in x['prior'].items():assert b==sig[a]
                assert len(rows(d/'states.csv'))==176 and len(rows(d/'source.csv'))==528
            if s=='23D2':
                assert x['prior'][str(n)]==sig['23D1R']
                for a,b in x['checks'].items():assert sig[a]==b
                assert len(rows(d/'components.csv'))==576 and len(rows(d/'rgb.csv'))==648
            if s in E:
                m=E[s];assert x['mesh']==banks[m]
                assert x['source']==sig[io.read(r/m/k/'sealed.json')['stage']]
                images=rows(d/'rgb.csv');assert len(images)==4*S[m[:-1]]
                assert len(rows(d/'pair.csv'))==39*S[m[:-1]]
            for name in 'calibration pairs source pair rgb observed comparison movement states attribute disagreement components scene choices trials scores reads actual decisions population'.split():
                p=d/(name+'.csv')
                if p.exists():
                    for q in rows(p):add(name,s,q)
            if s not in M:continue
            assert sig[x['stage']]==x['source']
            fr=r/('6F'+s)/'frozen.json';bank=io.read(fr)[k];banks[s]=io.sha(fr)
            assert x['bank']==bank and len(bank)==S[s[:-1]]
            for v in bank.values():check(Path(v['path']),v['sha'])
            if s not in B:continue
            ext=io.read(r/('6F'+s+'W')/'frozen.json')[k]
            assert all(ext[j]==v for j,v in bank.items())
            assert ext['A0']['sha']==io.read(r/'controls'/k/'registered.json')['A0']
            arms=B[s].split()
            wk=[z for z in rows(r/s/'weakW'/'weak.csv') if int(z['scan'])==n]
            assert {z['arm'] for z in wk}==set(arms+['A0']),(s,n,[q['arm'] for q in wk])
            for z in wk:
                assert z['mesh_sha']==ext[z['arm']]['sha']
                add('weak',s,z)
            for j in arms:
                a=io.read(r/s/'uncut'/j/k/'verified.json')['row'];f=r/s/'dtu'/j/k;rc(f/'score.rc')
                check(f/'output'/'dtueval-trace.json',a['trace_sha'])
                u=io.read(f/'output'/'dtueval-trace.json')['inputs']
                assert int(u['scan'])==n and int(u['seed'])==23 and a['mesh']==u['mesh']==bank[j]['sha']
                assert a['arm']==j and int(a['scan'])==n and np.isfinite(a['keep'])
                assert (s,n,j) not in seen;seen.add((s,n,j));add('formal',s,dict(a,seed=23))
        print('CHECK',n,len(D['stages']),len(seen),len(digests),flush=True)
    expected=sum(len(v.split()) for v in B.values())*4
    for key,count in dict(stages=len(phases)*4,formal=expected,weak=expected+len(B)*4,
                 trained=152,rgb=16*sum(S.values())+2592,choices=352,trials=192,
                 pair=sum(S.values())*39*4,observed=64,components=2304,policy=414).items():
        assert len(D[key])==count,(key,len(D[key]),count)
    for s in E:
        group=[v for v in D['pair'] if v['stage_name']==s]
        for kind,arm in sorted({(v['kind'],v['arm']) for v in group}):
            sub=[q for q in group if q['kind']==kind and q['arm']==arm]
            t=[v for v in sub if v['part']=='all']
            assert len(t)==4
            def val(c):return np.asarray([float(v[c]) for v in t])
            def L(p):
                a=[float(v['L']) for v in sub if v['part']==p and v['L']]
                return float(np.mean(a)) if a else None
            def avg(tag,c,stage):
                data=[float(y[c]) for y in D[tag] if y['arm']==arm and y['stage_name']==stage]
                return float(np.mean(data)) if data else None
            row=dict(arm=arm,kind=kind,N=len(t),L=L('all'),rel=100*val('rel').mean(),
                worst_H=100*val('H').max(),net5=int(val('net5').sum()),miss=int(val('miss').sum()),
                obj=L('object'),hidden=L('hidden'),psnr=avg('rgb','psnr_db',s),ssim=avg('rgb','ssim_rgb',s),
                weak=avg('weak','F5',E.get(s)),CD=avg('formal','keep',E.get(s)))
            add('summary',s,row)
    for name,body in D.items():
        cols=list(dict.fromkeys(k for x in body for k in x))
        table(out/(name+'.csv'),[{k:x.get(k) for k in cols} for x in body])
    print('VERIFIED_TABLES',[(k,len(v)) for k,v in D.items()],flush=True)
    big=[];pack=[]
    for label,a in roots.items():
        for item in sorted(a.iterdir()):
            if item.name.startswith('closure') or item.name in ['tmp','milestones'] or item.is_symlink():continue
            if not (item.name.startswith(('23','6F','run')) or item.name in ('meta','inbox','source','logs','controls') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('23close') or p.name in ('operations.log','telemetry.csv'):continue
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
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},video=False,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round23-verified-v{ver}.tar.gz'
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
