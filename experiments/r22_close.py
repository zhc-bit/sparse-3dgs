"""Comprehensive Round 22 checks. The operation and GPU logs are snapshots."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
import os,sys,argparse,hashlib
from collections import defaultdict
B=dict(
   **{'22B2':'std rev med own common','22B3M':'fix25 c3 c3mean nat25',
      '22C2M':'cross_joint joint atlas fake cross_fake cross_free free span',
      '22C4M':'cross_joint joint atlas fake cross_atlas cross_fake free span'},
   **{s:'color_span color_free color_fake cross_span cx_span cx_free cx_fake depth_atlas depth_span depth_free depth_fake' for s in ('22C6M','22C8M')})
E=dict(zip(['22B2eval','22B3Eval','22C2Eval','22C4Eval','22C6Eval','22C8Eval'],list(B)))
TR=['22C1','22C3','22C5','22C7']
PH='22A 22A2 22B1 22B2 22B2eval 22B3 22B3M 22B3Eval 22C1 22C2 22C2M 22C2Eval 22C3 22C4 22C4M 22C4Eval 22C5 22C6 22C6M 22C6Eval 22C7 22C8 22C8M 22C8Eval 22D1 22D2 22D2Eval 22D3'.split()
def archive(ver):
    r=folder('R22');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=PH
    found={x.parents[1].name for x in r.glob('22*/scan24/sealed.json')}
    assert found>=set(PH),set(PH)-found
    for s in phases:
        for suf in (['build','seal','weakW','score23'] if s in B else ['']):rc(r/'meta'/(s+suf+'.rc'))
    assert int((r/'meta/22B2weak.rc').read_text())!=0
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
            if s=='22A':
                assert len(x['frames'])==22
                for name,a in x['frames'].items():
                    check(d/(name+'.json'),a['record']);check(d/(name+'.npz'),a['data'])
            if s=='22A2':assert len(rows(d/'order.csv'))==41
            if s in ('22B1','22B3'):
                for name,h in x['prior'].items():assert sig[name]==h
            if s in TR:
                assert len(x['arms'])==11 and x['steps']==180
                for t,h in x['priors'].items():assert sig[t]==h
                for key in x['arms']:
                    arm=d/key;u=io.read(arm/'done.json')
                    assert u['identity']['code']==x['code'] and u['identity']['arm']==key and u['identity']['steps']==180
                    for f,h in u['files'].items():check(arm/f,h)
                    z=rows(arm/'replay.csv');assert len(z)==30
                    for q in z:add('train',s,q)
                    for q in rows(arm/'trace.csv'):add('optim',s,dict(q,arm=key,scan=n))
            if s in ('22C2','22C4','22C6','22C8'):
                assert sig[x['stage']]==x['prior'] and len(x['states'])==24
            if s in ('22D2','22D2Eval','22D3'):
                prior=x['prior'] if s=='22D2' else x['source']
                stage='22D1' if s=='22D2' else '22D2'
                for m in NS:check(r/stage/f'scan{m}'/'sealed.json',prior[str(m)])
                if s=='22D3':assert x['external']==sig['22D2Eval']
            if s in E:
                m=E[s];assert x['mesh']==banks[m]
                assert x['source']==sig[io.read(r/m/k/'sealed.json')['stage']]
            if s in E or s=='22D2Eval':
                traces=rows(d/'rgb.csv')
                expected={'22B2eval':48,'22B3Eval':64,'22D2Eval':300}.get(s,96)
                assert len(traces)==expected
                if s=='22D2Eval':
                    assert len(list(d.glob('p*.ply')))==27
                q=[p for p in rows(d/'pair.csv') if p['part']=='all' and p['kind']=='median']
                assert len(q)*4==len(traces) and all(np.isfinite(float(a['L'])) for a in q)
            for name in 'order delta source pair fixed rgb budget actions capacity readout support'.split():
                p=d/(name+'.csv')
                if p.exists():
                    for q in rows(p):add(name,s,q)
            if s not in B:continue
            assert sig[x['stage']]==x['source']
            fr=r/('6F'+s)/'frozen.json';bank=io.read(fr)[k];banks[s]=io.sha(fr)
            assert x['bank']==bank
            for v in bank.values():check(Path(v['path']),v['sha'])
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
    for key,count in dict(stages=len(phases)*4,formal=expected,weak=expected+len(B)*4,train=5280,
                          rgb=3184,budget=324,actions=300,capacity=48).items():
        assert len(D[key])==count,(key,len(D[key]),count)
    for s in list(E)+['22D2Eval']:
        group=[v for v in D['pair'] if v['stage_name']==s]
        for kind,arm in sorted({(v['kind'],v['arm']) for v in group}):
            sub=[q for q in group if q['kind']==kind and q['arm']==arm]
            t=[v for v in sub if v['part']=='all']
            assert len(t)==(12 if s=='22D2Eval' else 4)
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
            if not (item.name.startswith(('22','6F','run')) or item.name in ('meta','inbox','source','logs','controls') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('22close') or p.name in ('operations.log','telemetry.csv'):continue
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
    dst=target/f'round22-verified-v{ver}.tar.gz'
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
