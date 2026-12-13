"""28. Verify all trajectories, counterfactual and real depth measurements, full-scene endpoints and DTU traces."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib

SIZES={'28C5':24,'28C7':31}
EVAL=list(SIZES)
PH=['28'+letter+str(i) for letter,num in [('A',4),('B',8),('C',4),('D',5)] for i in range(1,num+1)]
PH+=['28C6a','28C6b','28C6aEval','28C6bEval']+[k+s for k in EVAL for s in ('','Mesh','Eval')]
FORM='simple prioronly repeat randomarea alloverlap absolute native nativeflip adapter adapterflip adaptjoint anti'.split()
def summaries(D,stages):
    for stage in stages:
        p=[x for x in D['pair'] if x['stage_name']==stage+'Eval'];rgb=[x for x in D['rgb'] if x['stage_name']==stage+'Eval']
        for k in sorted({x['arm'] for x in p}):
            keep=[v for v in p if v['arm']==k];images=[v for v in rgb if v['arm']==k]
            assert len(images)==16 and {int(x['scan']) for x in images}==set(NS)
            mean=lambda a,key:float(np.mean([float(x[key]) for x in a]))
            rec=dict(stage_name=stage,arm=k,PSNR=mean(images,'psnr_db'),SSIM=mean(images,'ssim_rgb'))
            for part in ['all','object','hidden']:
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
        add('formal',s[:-4],dict(a,seed=23))
def verified_train(d,q,check):
    done=io.read(d/'trained.json');assert set(done)==set(q['context']['arms'])
    for k,h in done.items():
        p=d/k/'done.json';check(p,h);ob=io.read(p);ident=ob['identity']
        assert int(ident['steps'])==180 and ident['arm']==k and ident['prior']==q['context']['priors']
        assert int(ident['scan'])==int(q['scan'])
        for f,sha in ob['files'].items():check(d/k/f,sha)
        assert int(io.read(d/k/'progress.json')['step'])==180
        assert int(rows(d/k/'trace.csv')[-1]['step'])==180 and len(rows(d/k/'replay.csv'))==30
def archive(ver):
    r=folder('R28');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=[s for s in PH if s!="28D5"]+[k+'Seal' for k in EVAL]+['28FormalC5','28FormalC7','28RefA','28ScoreD5A']
    for name in phases:rc(r/'meta'/(name+'.rc'))
    D=defaultdict(list);banks={};seen=set();digests={}
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in NS} for s in PH}
    for k in EVAL:banks[k]=io.sha(r/('6F'+k+'Mesh')/'frozen.json')

    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            d=r/s/scan;q=io.read(d/'sealed.json');assert int(q['scan'])==num
            for file,h in q.get('files',{}).items():check(d/file,h)
            add('stages',s,dict(scan=num,seal=sig[s][n],files=len(q.get('files',{})),seconds=q.get('seconds'),code=q.get('code')))
            if s in ('28B1','28B2','28B3','28B4','28B5','28B6','28B7','28B8'):
                assert q['input']==sig[q['src']][n]
            if s.startswith('28A') or s=='28D1':
                check(folder('R27')/'model'/'raft_large_C_T_SKHT_V2-ff5fadd5.pth',q['model'])
            if s in ['28D2','28D3','28D4']:assert q['input']==sig[q['src']][n]
            if s=='28D5':
                assert q['inputs']==sig['28D3']
                if q['rows']:
                    aud=r/'audit28'/scan;meta=io.read(aud/'data.json')
                    assert meta['lock']==sig['28D3'] and len(meta['views'])==8
                    for v,obj in meta['views'].items():
                        check(aud/obj['file'],q['truth'][v]);assert obj['sha256']==q['truth'][v]
                        add('members',s,dict(obj,scan=num,view=v))
            if s in ('28C1','28C2','28C3','28C4'):assert q['parent']==sig[q['stage']]
            if s in ('28C6aEval','28C6bEval'):assert q['lock']==sig[q['stage']]
            if s in SIZES:
                assert len(q['states'])==SIZES[s] and len(rows(d/'source.csv'))==3*SIZES[s]
                verified_train(d,q,check)
                for k in ('std','half','init'):
                    assert q['states']['full_'+k]['state']==io.read(r/'28C5'/scan/'sealed.json')['states']['full_'+k]['state']
                if s=='28C7':
                    assert q['context']['priors']['28C6a']==sig['28C6a'][n]
                    U={v['arm']:int(v['active']) for v in rows(d/'arms.csv')}
                    assert len({U[k] for k in ['randomarea','repeat','prioronly','absolute','native','adapter','adaptjoint','anti']})==1
            if s.endswith('Mesh'):
                prev=s[:-4];assert q['source']==sig[prev][n]
                assert q['bank']==io.read(r/('6F'+s)/'frozen.json')[scan]
                for v in q['bank'].values():check(Path(v['path']),v['sha'])
                keys=FORM if prev=='28C7' else sorted(q['bank'])
                formal28(r,s,scan,num,q,keys,check,seen,add)
            if s.endswith('Eval') and s[:-4] in SIZES:
                prev=s[:-4];assert q['source']==sig[prev][n] and q['mesh']==banks[prev]
                assert len(rows(d/'pair.csv'))==39*SIZES[prev] and len(rows(d/'rgb.csv'))==4*SIZES[prev]
            for p in sorted(d.glob('*.csv')):
                if s in ('28C1','28C2','28C3','28C4') and p.stem.startswith('eval'):
                    count=sum(1 for _ in csv.DictReader(p.open()))
                    add('postseal',s,dict(scan=num,name=p.name,count=count,sha256=q['files'][p.name]))
                    continue
                key=('' if s in SIZES or s[:-4] in SIZES else s[2]+'_')+p.stem
                for v in rows(p):add(key,s,v)
        print('CHECK',n,len(D['stages']),len(seen),len(digests),flush=True)
    summaries(D,EVAL)
    counts=dict(stages=len(PH)*4,formal=144,summary=55,source=660,pair=8580,rgb=880,motion=36,arms=168,updates=324,
        A_frames=2008,A_pairs=6024,A_conditions=120,B_fits=80320,B_votes=48192,C_parent=96,C_selection=1440,C_choices=3744,
        C_audit=25920,D_pose=1984,D_frames=14384,D_distance=54,D_source=54,D_pairs=98712,D_priority=59,
        D_profile=4050,D_projection=216,D_rules=810,D_views=144,D_truth=162,D_decisions=810,members=24)
    assert sum(x['count'] for x in D['postseal'])==289152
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
            if not (item.name.startswith(('28','6F','run','audit28')) or item.name in ('meta','inbox','source','logs','controls','model') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('28close') or p.name in ('operations.log','telemetry.csv'):continue
                name=label+'/'+str(p.relative_to(a))
                if p.suffix in ('.npy','.npz','.ply','.png','.bin','.pt','.pth','.pfm') or p.stat().st_size>80_000_000:
                    big.append(dict(path=name,bytes=p.stat().st_size,sha256=digests.get(p) or io.sha(p)))
                elif p.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx','.toml','.yml'):
                    pack.append((p,name))
        if (a/'logs'/'operations.log').exists():
            (out/(label+'-operations.log')).write_bytes((a/'logs'/'operations.log').read_bytes())
        src=a/'logs/telemetry.csv'
        if src.exists():(out/(label+'-telemetry.csv')).write_bytes(src.read_bytes())
        print('INVENTORY',label,len(big),len(pack),flush=True)
    table(out/'on_disk.csv',big)
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},archived_video=True,synthetic_diffusion=0,new_DTU_generation=False,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round28-verified-v{ver}.tar.gz'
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
