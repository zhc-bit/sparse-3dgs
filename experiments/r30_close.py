"""Round 30. Verify camera intervention, model receipts, complete scenes, D3 aliases and input-aperture audit."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib

PH='30A1 30A2 30B0 30B1 30B2 30B3 30B4 30B5 30B6 30B7 30B8 30B9 30B10 30B11 30C1 30C1Mesh 30C1Eval 30C2 30C2Mesh 30C2Eval 30D1 30D2 30D3 30D4 30D5'.split()
def summaries(D,stages):
    for stage in stages:
        p=[x for x in D['pair'] if x['stage_name']==stage+'Eval'];rgb=[x for x in D['rgb'] if x['stage_name']==stage+'Eval']
        for k in sorted({x['arm'] for x in p}):
            keep=[v for v in p if v['arm']==k];images=[v for v in rgb if v['arm']==k]
            assert len(images)==16 and {int(x['scan']) for x in images}==set(NS)
            mean=lambda a,key:float(np.mean([float(x[key]) for x in a]))
            rec=dict(stage_name=stage,arm=k,PSNR=mean(images,'psnr_db'),SSIM=mean(images,'ssim_rgb'))
            for part in ['all','object','hidden','weak']:
                for kind in ['median','expected','mesh']:
                    sub=sorted([x for x in keep if x['kind']==kind and x['part']==part],key=lambda v:int(v['scan']))
                    assert len(sub)==4 and {int(x['scan']) for x in sub}==set(NS)
                    rec[kind+'_'+part]=mean(sub,'L')
                    if part=='all' and kind=='median':
                        rec.update(maxH=max(float(x['H']) for x in sub)*100.,net5=sum(int(x['net5']) for x in sub))
                        rec.update({'scene'+str(x['scan']):float(x['L']) for x in sub})
            f=[x for x in D['formal'] if x['stage_name']==stage and x['arm']==k]
            if f:
                assert len(f)==4 and {int(x['scan']) for x in f}==set(NS)
                rec.update({j:mean(f,j) for j in 'keep mean cap20 F5 d2s_keep s2d_keep'.split()})
                print('DTU',stage,k,*['%.6f'%rec[j] for j in ['keep','mean','cap20','F5','d2s_keep','s2d_keep']],flush=True)
            D['summary'].append(rec)
def formal28(r,s,scan,num,q,keys,check,seen,add):
    for j in keys:
        mesh=q['bank'][j];check(Path(mesh['path']),mesh['sha'])
        f=r/s/'dtu'/j/scan;rc(f/'score.rc');a=io.read(r/s/'uncut'/j/scan/'verified.json')['row']
        check(f/'output/dtueval-trace.json',a['trace_sha'])
        u=io.read(f/'output/dtueval-trace.json')['inputs']
        assert int(u['scan'])==num and int(u['seed'])==23 and a['mesh']==u['mesh']==mesh['sha']
        assert a['arm']==j and int(a['scan'])==num and np.isfinite(a['keep'])
        assert (s,num,j) not in seen;seen.add((s,num,j))
        add('formal',s,dict(a,seed=23))
def verified_train(d,q,check):
    done=io.read(d/'trained.json');all_arms=rows(d/'arms.csv')
    assert set(q['context']['arms'])==set(x['arm'] for x in all_arms)
    assert set(done)==set(x['arm'] for x in all_arms if not x.get('reuse'))
    for x in all_arms:
        k=x['arm'];ref=x.get('reuse')
        if ref:
            assert ref in done and int(x['nonzero'])==0
            assert x['state']==io.read(d/ref/'done.json')['files']['state.npz']
            assert q['states']['full_'+k]['state']==q['states']['full_'+ref]['state']
            continue
        p=d/k/'done.json';check(p,done[k]);ob=io.read(p);ident=ob['identity']
        assert int(ident['steps'])==180 and ident['arm']==k and ident['prior']==q['context']['priors']
        assert int(ident['scan'])==int(q['scan'])
        for f,sha in ob['files'].items():check(d/k/f,sha)
        assert int(io.read(d/k/'progress.json')['step'])==180
        assert int(rows(d/k/'trace.csv')[-1]['step'])==180 and len(rows(d/k/'replay.csv'))==30
    return len(done)
def archive(ver):
    r=folder('R30');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=[];fail={}
    broken={}
    for p in sorted((r/'meta').glob('*.rc')):
        if p.stem.startswith('30close'):continue
        if p.stem in broken:
            fail[p.stem]=int(p.read_text());continue
        rc(p);phases.append(p.stem)
    print('PHASES',phases,fail,flush=True)
    assert fail==broken
    assert set(PH+['30FormalC1','30FormalC2','30C1Seal','30C2Seal','30D1Seal'])<=set(phases)
    D=defaultdict(list);banks={};seen=set();digests={};runs=0
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    def scenes(s):return [40,106] if s=='30B2' else ([37,40,106] if s=='30B3' else NS)
    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in scenes(s)} for s in PH}
    for k in ('30C1Mesh','30C2Mesh','30D1'):banks[k]=io.sha(r/('6F'+k)/'frozen.json')
    parents={'30A2':'30A1','30B1':'30B0','30B2':'30B0','30B3':'30B0','30B4':'30B0','30B7':'30B6','30B10':'30B9'}
    logical=set();actual=set();new=0
    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            if num not in scenes(s):continue
            d=r/s/scan;q=io.read(d/'sealed.json');assert int(q['scan'])==num
            for file,h in q.get('files',{}).items():check(d/file,h)
            add('stages',s,dict(scan=num,seal=sig[s][n],files=len(q.get('files',{})),seconds=q.get('seconds'),code=q.get('code')))
            if s in parents:assert q['input']==sig[parents[s]][n],(s,num,q.get('input'))
            if s=='30A1':
                check(folder('R27')/'model'/'raft_large_C_T_SKHT_V2-ff5fadd5.pth',q['model'])
                for j,sha in zip([22,25,28],q['images']):check(folder('R1')/'data'/scan/'image'/f'{j:06d}.png',sha)
            if s in ['30B1','30B2','30B3','30B7','30B10']:
                check(folder('R1')/'models'/'256_cami2v.pt',q['checkpoint'])
                assert q['rows']==len(rows(d/'scores.csv'))
                for x in rows(d/'checks.csv'):
                    assert all(float(x[k])==0. for k in ['first_diff','vae_repeat','anchor_diff','repeat_max','repeat_mean'] if k in x)
            if s in ('30C1','30C2'):
                assert len(q['states'])==(26 if s=='30C1' else 18)
                runs+=verified_train(d,q,check)
            if s.endswith('Mesh'):
                assert q['source']==sig[s[:-4]][n]
                assert q['bank']==io.read(r/('6F'+s)/'frozen.json')[scan]
                for v in q['bank'].values():check(Path(v['path']),v['sha'])
                keys=sorted(p.name for p in (r/s/'uncut').iterdir() if p.is_dir() and (p/scan/'verified.json').exists())
                assert len(keys)==(14 if s=='30C1Mesh' else 16)
                formal28(r,s,scan,num,q,keys,check,seen,add)
            if s.endswith('Eval'):
                assert q['source']==sig[s[:-4]][n] and q['mesh']==banks[s[:-4]+'Mesh']
            if s=='30D1':
                bank={k:x['mesh'] for k,x in q['states'].items()};assert len(bank)==54
                assert bank==io.read(r/'6F30D1'/'frozen.json')[scan]
                for v in bank.values():check(Path(v['path']),v['sha'])
                for x in rows(d/'states.csv'):
                    a=q['states'][x['tag']];assert a['state']==x['state'] and a['state']==q['states'][a['canonical']]['state']
                    assert a['state']==a['restore'] if not a['passed'] else not a['rejected']
            if s=='30D2':
                assert q['locks']==sig['30D1'] and q['mesh']==banks['30D1']
                assert all(float(x['mm'])<.01 and int(x['changed'])==0 for x in rows(d/'repeat.csv'))
            if s=='30D3':
                assert q['mesh']==banks['30D1'] and q['rows']==54
                new+=int(q['runs'])
                for x in rows(d/'formal.csv'):
                    v,j=x['source_stage'],x['source_arm'];a=r/v/'uncut'/j/scan/'verified.json'
                    check(a,x['verified']);rc(r/v/'dtu'/j/scan/'score.rc')
                    rec=io.read(a)['row'];trace=r/v/'dtu'/j/scan/'output/dtueval-trace.json';check(trace,rec['trace_sha'])
                    proof=io.read(trace)['inputs'];assert int(proof['seed'])==23 and int(proof['scan'])==num
                    assert proof['mesh']==rec['mesh']==x['mesh']==bank[x['arm']]['sha']
                    assert all(abs(float(x[b])-float(rec[b]))<1.e-8 for b in 'keep cap20 mean F5'.split())
                    logical.add((num,x['arm']));actual.add((num,v,j))
            if s=='30D4':assert q['source']==sig['30D1'][n] and len(q['states'])==23+2*len(q['candidates'])
            if s=='30D5':assert q['locks']==sig['30D4'] and q['checks']==24
            for p in sorted(d.glob('*.csv')):
                key=s[2:]+'_'+p.stem
                for v in rows(p):add(key,s,v)
        print('CHECK',n,len(D['stages']),len(seen),len(digests),runs,flush=True)
    assert len(logical)==216 and len(seen)==120 and new==len([v for v in actual if v[1]=='30D1'])
    assert len(actual)==new+12
    tmp=defaultdict(list)
    for b in ['C1','C2']:
        for k in ['pair','rgb']:tmp[k].extend(D[b+'Eval_'+k])
    tmp['formal']=[dict(x,stage_name=x['stage_name'][:-4]) for x in D['formal']]
    summaries(tmp,['30C1','30C2']);D['summary']=tmp['summary']
    tmp=defaultdict(list);tmp['pair']=[dict(x,stage_name='30D1Eval') for x in D['D2_pair'] if x['reference']=='parent']
    tmp['rgb']=[dict(x,stage_name='30D1Eval') for x in D['D2_rgb']]
    tmp['formal']=[dict(x,stage_name='30D1') for x in D['D3_formal']]
    summaries(tmp,['30D1']);D['field']=tmp['summary']
    counts=dict(stages=97,formal=120,summary=44,field=54,A1_axis=1536,A2_coverage=792,
           B1_scores=1280,B2_scores=864,B3_scores=4104,B7_scores=4320,B10_scores=2880,
           B6_routes=112,B6_movies=180,B8_score=448,B8_audit=6720,B9_routes=32,B9_movies=168,B11_score=560,B11_audit=8400,
           C1_arms=92,C2_arms=64,C1Eval_pair=4056,C2Eval_pair=2808,C1Eval_rgb=416,C2Eval_rgb=288,
           D1_states=216,D2_repeat=36,D2_pair=16848,D2_rgb=864,D2_events=8640,D3_formal=216,D4_parts=52,D4_views=1092,
           D4_arms=196,D5_pair=1568,D5_events=7840)
    assert runs==156 and len({x['state'] for x in D['D1_states']})==78 and len({x['state'] for x in D['D4_arms']})==161
    print('OBSERVED',[(k,len(v)) for k,v in D.items()],flush=True)
    for name,c in counts.items():assert len(D[name])==c,(name,c,len(D[name]))
    for name,body in D.items():
        cols=list(dict.fromkeys(k for x in body for k in x))
        table(out/(name+'.csv'),[{k:x.get(k) for k in cols} for x in body])
    print('VERIFIED_TABLES',[(k,len(v)) for k,v in D.items()],flush=True)
    big=[];pack=[]
    for label,a in roots.items():
        for item in sorted(a.iterdir()):

            if item.name.startswith('closure') or item.name in ['tmp','milestones'] or item.is_symlink():continue
            if not (item.name.startswith(('30','6F','run','audit30')) or item.name in ('meta','inbox','source','logs','controls','model') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('30close') or p.name in ('operations.log','telemetry.csv'):continue
                name=label+'/'+str(p.relative_to(a))
                if p.suffix in ('.npy','.npz','.ply','.png','.bin','.pt','.pth','.pfm') or p.stat().st_size>80_000_000:
                    big.append(dict(path=name,bytes=p.stat().st_size,sha256=digests.get(p) or io.sha(p)))
                elif p.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.claim','.ptx','.toml','.yml'):
                    pack.append((p,name))
        if (a/'logs'/'operations.log').exists():
            (out/(label+'-operations.log')).write_bytes((a/'logs'/'operations.log').read_bytes())
        src=a/'logs/telemetry.csv'
        if src.exists():(out/(label+'-telemetry.csv')).write_bytes(src.read_bytes())
        print('INVENTORY',label,len(big),len(pack),flush=True)
    table(out/'on_disk.csv',big)
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},video_receipts=0,paired_scores=13448,formal_new=new+len(seen),formal_logical=len(seen)+len(logical),training_runs=runs,failed_attempts=fail,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round30-verified-v{ver}.tar.gz'
    assert len(set(n for p,n in pack))==len(pack)
    with tarfile.open(dst,'x:gz',compresslevel=4) as z:
        for p,name in pack:z.add(p,arcname=name,recursive=False)
    with tarfile.open(dst,'r:gz') as z:
        assert len(z.getnames())==len(pack)
        assert json.loads(z.extractfile(str((out/'verified.json').relative_to(r))).read())==io.read(out/'verified.json')
        for k,h in status['tables'].items():
            assert hashlib.sha256(z.extractfile(str((out/(k+'.csv')).relative_to(r))).read()).hexdigest()==h
    h=io.sha(dst);dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('ARCHIVE',len(D['stages']),len(seen)+new,len(big),len(pack),dst.stat().st_size,h,flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--version',type=int,default=1)
    archive(q.parse_args().version)