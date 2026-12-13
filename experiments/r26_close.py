"""26. Verify inputs, held-out endpoints, actual-vs-mismatched routes and DTU traces before publication."""
from .r20_close import rows,rc,datetime,timezone,Path,io,NS,table,folder,scoped,csv,tarfile,json,np
from .r23_pool import TARGETS
from collections import defaultdict
import argparse,hashlib

SIZES={'26A2':28,'26B1':15,'26D1':16,'26D2S':16}
EVAL=['26A2','26B1','26D2S']
PH=['26A1',*SIZES,'26C1','26C2','26C3']+[k+s for k in EVAL for s in ('Mesh','Eval')]
FORM='std half projected reject keep transfer affine wrongtransfer variance high median'.split()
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
def formal26(r,s,scan,num,q,keys,check,seen,add):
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
    r=folder('R26');out=r/f'closure-v{ver}';out.mkdir(exist_ok=True)
    assert not (out/'verified.json').exists()
    roots={'13132146':r};phases=PH+[k+'Seal' for k in EVAL]+['26FormalA','26FormalB','26FormalD']
    for name in phases:rc(r/'meta'/(name+'.rc'))
    D=defaultdict(list);banks={};seen=set();digests={}
    def check(p,h):
        p=scoped(p)
        if p not in digests:digests[p]=io.sha(p)
        assert digests[p]==h,(p,h,digests[p])
    def add(field,phase,x):D[field].append(dict(x,stage_name=phase))
    sig={s:{str(n):io.sha(r/s/f'scan{n}'/'sealed.json') for n in NS} for s in PH}
    for k in EVAL:banks[k]=io.sha(r/('6F'+k+'Mesh')/'frozen.json')
    for label in ('26D2','26D2R'):
        assert int((r/'meta'/(label+'.rc')).read_text())!=0
        for suffix in ['Mesh','Seal','Eval']:assert int((r/'meta'/(label+suffix+'.rc')).read_text())!=0
    for num in NS:
        n=str(num);scan='scan'+n
        for s in PH:
            d=r/s/scan;q=io.read(d/'sealed.json');assert int(q['scan'])==num
            for file,h in q.get('files',{}).items():check(d/file,h)
            add('stages',s,dict(scan=num,seal=sig[s][n],files=len(q.get('files',{})),seconds=q.get('seconds'),code=q.get('code')))
            if s=='26A1':
                assert len(rows(d/'records.csv'))==141
                check(folder('R24')/'24A1'/scan/'sealed.json',q['prior'][n])
            if s in SIZES:
                assert len(q['states'])==SIZES[s] and len(rows(d/'source.csv'))==3*SIZES[s]
                if s in ['26B1','26D2S']:
                    prev='26A2' if s=='26B1' else '26D1'
                    assert q['context']['priors'][prev]==sig[prev][n]
                    verified_train(d,q,check)
                else:assert q['context']['prior']==sig['26A1' if s=='26A2' else '26A2'][n]
                for k in ('std','half'):
                    assert q['states']['full_'+k]['state']==io.read(r/'26A2'/scan/'sealed.json')['states']['full_'+k]['state']
            if s.endswith('Mesh'):
                prev=s[:-4];assert q['source']==sig[prev][n]
                assert q['bank']==io.read(r/('6F'+s)/'frozen.json')[scan]
                for v in q['bank'].values():check(Path(v['path']),v['sha'])
                keys=FORM if prev=='26A2' else sorted(set(q['bank'])-{'std','half'})
                formal26(r,s,scan,num,q,keys,check,seen,add)
            if s.endswith('Eval'):
                prev=s[:-4];assert q['source']==sig[prev][n] and q['mesh']==banks[prev]
                assert len(rows(d/'pair.csv'))==39*SIZES[prev] and len(rows(d/'rgb.csv'))==4*SIZES[prev]
            if s=='26C1':assert q['inputs']['26A2']==sig['26A2'][n]
            if s=='26C2':
                assert q['prior']==sig['26C1'] and len(rows(d/'states.csv'))==177
                for j,k in [('24B2','extra'),('24B3','anchor')]:check(folder('R24')/j/scan/'sealed.json',q[k])
            if s=='26C3':
                assert q['prior']==sig['26C2'] and q['stage']=='26C2'
                check(folder('R23')/'23A2Eval'/scan/'sealed.json',q['base'])
            for p in sorted(d.glob('*.csv')):
                key=('route_' if s.startswith('26C') else '')+p.stem
                for v in rows(p):add(key,s,v)
        print('CHECK',n,len(D['stages']),len(seen),len(digests),flush=True)
    summaries(D,EVAL)
    counts=dict(stages=56,formal=152,summary=59,records=564,arms=108,source=900,pair=9204,rgb=944,
                route_audit=704,route_choices=416,route_states=708,route_source=2124,route_pair=5664,route_rgb=2832)
    for name,c in counts.items():assert len(D[name])==c,(name,c,len(D[name]))
    for name,body in D.items():
        cols=list(dict.fromkeys(k for x in body for k in x))
        table(out/(name+'.csv'),[{k:x.get(k) for k in cols} for x in body])
    print('VERIFIED_TABLES',[(k,len(v)) for k,v in D.items()],flush=True)
    big=[];pack=[]
    for label,a in roots.items():
        for item in sorted(a.iterdir()):

            if item.name.startswith('closure') or item.name in ['tmp','milestones'] or item.is_symlink():continue
            if not (item.name.startswith(('26','6F','run')) or item.name in ('meta','inbox','source','logs','controls') or item.suffix=='.sh'):continue
            for p in (sorted(item.rglob('*')) if item.is_dir() else [item]):
                if p.is_symlink() or not p.is_file() or a not in p.resolve().parents:continue
                if p.name.startswith('26close') or p.name in ('operations.log','telemetry.csv'):continue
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
    status=dict(roots={k:str(v) for k,v in roots.items()},counts={k:len(x) for k,x in D.items()},archived_video=False,synthetic_diffusion=0,new_DTU_generation=False,
             dev=NS,stages=sorted(phases),banks=banks,tables={k:io.sha(out/(k+'.csv')) for k in D},
             inventory=io.sha(out/'on_disk.csv'),large=len(big),disk_bytes=sum(x['bytes'] for x in big),
             utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack.extend((p,str(p.relative_to(r))) for p in sorted(out.iterdir()) if p.is_file())
    target=r/'milestones';target.mkdir(exist_ok=True)
    dst=target/f'round26-verified-v{ver}.tar.gz'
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
