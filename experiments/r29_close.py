"""Verify raw images, model receipts, matched controls, optimizations and post-freeze geometry."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib


from .r29_observe import clips29
PH='29A1 29A2 29A3 29A4 29B1 29B1Mesh 29B1Eval 29B2 29B2Mesh 29B2Eval 29C1a 29C1b 29C2 29C3 29D0 29D2 29D3 29D4a2 29D4b2 29D4c 29D4d 29E1 29E2 29E3'.split()
FORM=['prioronly_'+s for s in 'hold stable2 inside outside clear joint direct2 stable1 away wrongcolor'.split()]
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
    r=folder('R29');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=[];fail={}
    broken={'29D4ag0':1,'29D4ag1':1,'29D4bg0':71,'29D4bg1':71}
    for p in sorted((r/'meta').glob('*.rc')):
        if p.stem.startswith('29close'):continue
        if p.stem in broken:
            fail[p.stem]=int(p.read_text());continue
        rc(p);phases.append(p.stem)
    print('PHASES',phases,fail,flush=True)
    assert fail==broken
    assert {'29FormalE1','29FormalE3','29E1Seal','29B1Seal','29B2Seal','29E3'}<=set(phases)
    D=defaultdict(list);banks={};seen=set();digests={};runs=0
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    def scenes(s):return [40,106] if s.startswith('29D') or s=='29A4' else NS
    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in scenes(s)} for s in PH}
    for k in ('29B1Mesh','29B2Mesh','29E1'):banks[k]=io.sha(r/('6F'+k)/'frozen.json')
    parents={'29C1a':'29A2','29C1b':'29A2','29D2':'29D0','29D3':'29D2','29D4a2':'29D0','29D4c':'29D0','29D4b2':'29D4a2','29D4d':'29D4c'}
    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            if num not in scenes(s):continue
            d=r/s/scan;q=io.read(d/'sealed.json');assert int(q['scan'])==num
            for file,h in q.get('files',{}).items():check(d/file,h)
            add('stages',s,dict(scan=num,seal=sig[s][n],files=len(q.get('files',{})),seconds=q.get('seconds'),code=q.get('code')))
            if q.get('src') in sig:assert q['input']==sig[q['src']][n]
            if s in parents:assert q['input']==sig[parents[s]][n]
            if s in ['29C1a','29C1b','29C3','29D2','29D4a2','29D4c']:
                check(folder('R27')/'model'/'raft_large_C_T_SKHT_V2-ff5fadd5.pth',q['model'])
            if s=='29C2':
                assert q['inputs']=={k:sig[k] for k in ['29C1a','29C1b']}
                aud=(r/'audit29' if num==24 else folder('R28')/'audit28')/scan
                meta=io.read(aud/'data.json');assert len(meta['views'])==8
                for v,obj in meta['views'].items():
                    check(aud/obj['file'],q['truth'][v]);assert obj['sha256']==q['truth'][v]
                    add('members',s,dict(obj,scan=num,view=v))
            if s in ('29B1','29B2'):
                assert len(q['states'])==(27 if s=='29B1' else 26)
                runs+=verified_train(d,q,check)
            if s.endswith('Mesh'):
                assert q['source']==sig[s[:-4]][n]
                assert q['bank']==io.read(r/('6F'+s)/'frozen.json')[scan]
                for v in q['bank'].values():check(Path(v['path']),v['sha'])
            if s.endswith('Eval'):
                assert q['source']==sig[s[:-4]][n] and q['mesh']==banks[s[:-4]+'Mesh']
            if s=='29D2':
                rec=rows(d/'ledger.csv')
                for i,(_,_,_,_,_,_,m) in enumerate(clips29(num)):
                    assert all(str(m[k])==rec[i][k] for k in ['scan','seed','mode','claim','status','images','checkpoint'])
                    check(folder('R1')/'models'/'256_cami2v.pt',m['checkpoint'])
            if s=='29E1':
                bank={k:x['mesh'] for k,x in q['states'].items()};assert len(bank)==45
                assert bank==io.read(r/'6F29E1'/'frozen.json')[scan]
                for x in rows(d/'states.csv'):
                    a=q['states'][x['tag']];assert a['state']==x['identity']
                    if not int(x['passed']):assert a['state']==a['restore'] and not int(x['final'])
                    else:assert not int(x['rejected'])
                formal28(r,s,scan,num,dict(bank=bank),FORM,check,seen,add)
            if s=='29E2':
                assert q['source']==sig['29E1'] and q['mesh']==banks['29E1']
                assert all(float(x['mm'])<.01 and int(x['changed'])==0 for x in rows(d/'repeat.csv'))
            if s=='29E3':assert q['inputs']=={k:sig[k] for k in ['29E2','29C2','29C3']}
            for p in sorted(d.glob('*.csv')):
                key=('' if s.startswith('29B') else s[2:]+'_')+p.stem
                for v in rows(p):add(key,s,v)
        print('CHECK',n,len(D['stages']),len(seen),len(digests),runs,flush=True)
    summaries(D,['29B1','29B2'])
    tmp=defaultdict(list);tmp['pair']=[dict(x,stage_name='29E1Eval') for x in D['E2_pair'] if x['reference']=='parent']
    tmp['rgb']=[dict(x,stage_name='29E1Eval') for x in D['E2_rgb']];tmp['formal']=D['formal']
    summaries(tmp,['29E1']);D['field']=tmp['summary']
    counts=dict(stages=80,formal=40,summary=53,field=45,source=636,pair=8268,rgb=848,arms=196,updates=588,
        A1_routes=112,A1_witness=504,A2_routes=112,A2_witness=56,A3_profile=3920,A3_rules=840,A4_profile=1680,A4_rules=360,
        C1a_pairs=224,C1b_pairs=224,C2_summary=6272,C2_options=1152,C3_profile=3420,C3_rules=228,members=32,
        D2_frames=256,D2_ledger=16,D2_pose=512,D3_pairs=43200,D4b2_pairs=21600,D4d_pairs=43200,D4b2_readout=110,
        E1_protection=1266,E1_states=180,E2_repeat=36,E2_pair=14040,E2_rgb=720,E3_events=13500,E3_physical=4560)
    assert len({x['images'] for x in D['D2_ledger']})==16 and runs==174
    assert len({x['identity'] for x in D['E1_states']})==149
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
            if not (item.name.startswith(('29','6F','run','audit29')) or item.name in ('meta','inbox','source','logs','controls','model') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('29close') or p.name in ('operations.log','telemetry.csv'):continue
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
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},video_receipts=16,source_frames=256,training_runs=runs,failed_attempts=fail,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round29-verified-v{ver}.tar.gz'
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