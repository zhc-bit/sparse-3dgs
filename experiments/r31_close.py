"""Round 31. Recheck each scan-stage, trained arm, conditional intervention and formal DTU receipt."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib


PH='31A1 31A2 31B1 31B2 31B3 31B4 31B5 31B6 31B7 31B8 31B9 31C1 31C1Mesh 31C1Eval 31C2a 31C2aMesh 31C2aEval 31C3 31C4a 31C5 31D1 31D2 31D3 31D4'.split()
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
    r=folder('R31');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=[];fail={}
    broken={'31C2':1,'31C2Mesh':71,'31C2Seal':71,'31C2Eval':71,'31FormalC2':71,'31D1':1,'31C4':1}
    for p in sorted((r/'meta').glob('*.rc')):
        if p.stem.startswith('31close'):continue
        if p.stem in broken:
            fail[p.stem]=int(p.read_text());continue
        rc(p);phases.append(p.stem)
    print('PHASES',phases,fail,flush=True)
    assert fail==broken

    assert (set(PH)-{'31D1'})|{'31D1r','31FormalC1','31FormalC2a','31C1Seal','31C2aSeal','31C3Seal'} <= set(phases)
    D=defaultdict(list);banks={};seen=set();digests={};runs=0
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))

    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in NS} for s in PH}
    for k in ('31C1Mesh','31C2aMesh','31C3'):banks[k]=io.sha(r/('6F'+k)/'frozen.json')
    parents=dict(zip(('31A2 31B1 31B2 31B4 31B6 31B8 31D2 31D3').split(),('31A1 31A2 31B1 31B1 31B1 31B1 31D1 31D2').split()))
    children=dict(zip('31B3 31B5 31B7 31B9 31C4a 31D4'.split(),'31B2 31B4 31B6 31B8 31C3 31D3'.split()))
    logical=set();actual=set();new=0
    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            d=r/s/scan;q=io.read(d/'sealed.json');assert int(q['scan'])==num
            for file,h in q.get('files',{}).items():check(d/file,h)
            add('stages',s,dict(scan=num,seal=sig[s][n],files=len(q.get('files',{})),seconds=q.get('seconds'),code=q.get('code')))
            if s in parents:assert q['source']==sig[parents[s]],(s,num,str(q['source'])[:66])
            if s in children:assert q['locks']==sig[children[s]],(s,num)
            if s in ('31C1','31C2a'):
                assert len(q['states'])==(18 if s=='31C1' else 12)
                runs+=verified_train(d,q,check)
            if s.endswith('Mesh'):
                assert q['source']==sig[s[:-4]][n]
                assert q['bank']==io.read(r/('6F'+s)/'frozen.json')[scan]
                for v in q['bank'].values():check(Path(v['path']),v['sha'])
                keys=sorted(p.name for p in (r/s/'uncut').iterdir() if p.is_dir() and (p/scan/'verified.json').exists())
                assert len(keys)==(16 if s=='31C1Mesh' else 10)
                formal28(r,s,scan,num,q,keys,check,seen,add)
            if s.endswith('Eval'):assert q['source']==sig[s[:-4]][n] and q['mesh']==banks[s[:-4]+'Mesh']
            if s=='31C3':
                bank={k:x['mesh'] for k,x in q['states'].items()};assert len(bank)==30
                assert bank==io.read(r/'6F31C3'/'frozen.json')[scan]
                for v in bank.values():check(Path(v['path']),v['sha'])
                for x in rows(d/'states.csv'):
                    a=q['states'][x['tag']];assert a['state']==x['state'] and a['state']==q['states'][a['canonical']]['state']
                    assert a['state']==a['restore'] if not a['passed'] else not a['rejected']
            if s=='31C4a':
                assert q['mesh']==banks['31C3']
                assert all(float(x['mm'])<.01 and int(x['changed'])==0 for x in rows(d/'repeat.csv'))
            if s=='31C5':
                assert q['mesh']==banks['31C3'] and q['rows']==30
                new+=int(q['runs'])
                for x in rows(d/'formal.csv'):
                    v,j=x['source_stage'],x['source_arm'];a=r/v/'uncut'/j/scan/'verified.json'
                    check(a,x['verified']);rc(r/v/'dtu'/j/scan/'score.rc')
                    rec=io.read(a)['row'];trace=r/v/'dtu'/j/scan/'output/dtueval-trace.json';check(trace,rec['trace_sha'])
                    proof=io.read(trace)['inputs'];assert int(proof['seed'])==23 and int(proof['scan'])==num
                    assert proof['mesh']==rec['mesh']==x['mesh']==bank[x['arm']]['sha']
                    assert all(abs(float(x[b])-float(rec[b]))<1.e-8 for b in 'keep cap20 mean F5'.split())
                    logical.add((num,x['arm']));actual.add((num,v,j))

            for p in sorted(d.glob('*.csv')):
                key=s[2:]+'_'+p.stem
                for v in rows(p):add(key,s,v)
        print('CHECK',n,len(D['stages']),len(seen),len(digests),runs,flush=True)
    assert len(logical)==120 and len(seen)==104 and new==len([v for v in actual if v[1]=='31C3'])
    assert len(actual)==new+12
    tmp=defaultdict(list)
    for b in ['C1','C2a']:
        for k in ['pair','rgb']:tmp[k].extend(D[b+'Eval_'+k])
    tmp['formal']=[dict(x,stage_name=x['stage_name'][:-4]) for x in D['formal']]
    summaries(tmp,['31C1','31C2a']);D['summary']=tmp['summary']
    tmp=defaultdict(list);tmp['pair']=[dict(x,stage_name='31C3Eval') for x in D['C4a_pair'] if x['reference']=='parent']
    tmp['rgb']=[dict(x,stage_name='31C3Eval') for x in D['C4a_rgb']]
    tmp['formal']=[dict(x,stage_name='31C3') for x in D['C5_formal']]
    summaries(tmp,['31C3']);D['field']=tmp['summary']
    counts=dict(stages=96,formal=104,summary=30,field=30,A1_cameras=64,A1_choices=640,A2_records=200,
           B1_counts=192,B2_states=896,B3_pairs=7168,B4_states=768,B5_pairs=6144,B6_states=240,B7_pairs=2880,B8_states=424,B9_pairs=5088,
           C1_arms=64,C2a_arms=40,C1Eval_pair=2808,C2aEval_pair=1872,C1Eval_rgb=288,C2aEval_rgb=192,
           C3_states=120,C4a_repeat=36,C4a_pair=9360,C4a_rgb=480,C4a_events=4800,C5_formal=120,D1_samples=224,D2_records=504,D3_states=928,D4_images=3712,D4_pairs=11136)
    assert runs==104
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
            if not (item.name.startswith(('31','6F','run','audit31')) or item.name in ('meta','inbox','source','logs','controls','model') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('31close') or p.name in ('operations.log','telemetry.csv'):continue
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
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},video_receipts=0,image_samples=len(D["D1_samples"]),formal_new=new+len(seen),formal_logical=len(seen)+len(logical),training_runs=runs,failed_attempts=fail,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round31-verified-v{ver}.tar.gz'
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