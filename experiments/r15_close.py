"""Round 15 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r12_exact import measure
STAGES=["15A","15B","15C2","15D"]
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def test_paths(name):
    out={}
    for stage,root,trial in [('12C2','R12','12C3R'),('13A','R13','13B'),('14C1','R14','14C2'),('14E1','R14','14E2')]:
        for rank in [0,1]:
            d=folder(root)/trial/name/f'rank{rank}';tag=io.read(d/'sealed.json')
            for k,h in tag['files'].items():
                f=d/f'task{k}';q=io.read(io.verified(f/'verified.json',h))
                sha=q['scores'] if stage=='12C2' else q['files']['tested.csv']
                z=rows(io.verified(f/'tested.csv',sha));z=[x for x in z if x['source']==x['start'] and not x['family'].startswith('long')]
                assert len(z)==50 and k==z[0]['ix'] and (stage,k) not in out
                out[stage,k]=dict(recover=any(int(x['n0'])>0 for x in z),resolve=any(int(x['n1'])>0 for x in z),proof=sha)
    return out
def close():
    r=folder('R15');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    for stage in STAGES+['gpu-observe']:rc(r/f'meta/{stage}.rc')
    assert int((r/'meta/15C.rc').read_text())==1
    actions=[];bound=[];support=[];fields=[];cap=[];cross=[];stats0=[]
    for n in NS:
        name=f'scan{n}'
        a,b,c,d=[r/stage/name for stage in STAGES]
        for p in [a,b,c,d]:
            z=io.read(p/'sealed.json')
            for k,h in z['files'].items():io.verified(p/k,h)
            stats0.append(dict(scan=n,stage=p.parent.name,seconds=z['seconds'],peak=z['peak'],sha=io.sha(p/'sealed.json')))
        h=io.read(b/'sealed.json')
        assert h['source']==io.sha(a/'sealed.json') and h['cpu_error']<1.e-7
        assert io.read(c/'sealed.json')['source']==io.sha(folder('R14')/'14B1'/name/'sealed.json')
        assert io.read(d/'sealed.json')['source']==io.sha(folder('R14')/'14A'/name/'sealed.json')
        reg=io.read(a/'frozen.json')
        for t in reg['actions']:io.verified(Path(t['path']),t['sha'])
        z=rows(a/'actions.csv');B=rows(a/'bound.csv')
        u=rows(b/'support.csv');g=rows(c/'cells.csv');v=rows(d/'capacity.csv')
        assert len(z)==len(reg['actions'])*8 and len(u)==len(reg['actions'])*2
        assert len(B)==200 and len(g)==15 and len(v)==24
        key=lambda t:(t['stage'],t['id'],t['mode'])
        base={key(t):t for t in z if t['part']=='all'}
        assert len(base)==len(reg['actions'])
        extended=test_paths(name);tot=0
        for t in u:
            x=base[key(t)]
            assert x['safe']==t['safe'] and abs(float(t['total'])-float(x['area']))<1.e-4*float(x['area'])
            if t['order']!='4' or t['safe']!='True':continue
            tot+=1
            q=extended[t['stage'],t['id']]
            cross.append(dict(**t,**q,**{k:x[k] for k in ['changed','first','new5','new20','harm5','harm20','sum_gain_mm']}))
        assert tot==2*len(extended)
        for gate in ('all','safe','joint','pixel'):
            gate_rows=[x for x in B if x['stage']=='union' and x['gate']==gate];k0=next(x for x in gate_rows if x['part']=='all')
            val=sum(float(x['ceiling']) for x in gate_rows if x['part'] in ('crop_visible','new_visible','full_occ','uncertain','full_out'))
            assert abs(val-float(k0['ceiling']))<1.e-7
        print('SCENE',n,len(reg['actions']),h['points'],h['visibility_deltas'],len(extended),flush=True)
        actions.extend(z);bound.extend(B);support.extend(u);fields.extend(g);cap.extend(v)
    assert len(actions)==3884*8 and len(cross)==298
    for gate in ['recover','resolve']:
        for n in NS:
            z=[x for x in cross if x[gate] and int(x['scan'])==n]
            print('EXT',gate,n,len(z),*[round(sum(float(x[k]) for x in z),3) for k in ['total','valid','hit5','new_robust','changed','sum_gain_mm']])
    blocks=dict(actions=actions,bound=bound,support=support,cells=fields,capacity=cap,matched=cross,stages=stats0)
    for k,x in blocks.items():table(out/(k+'.csv'),x)
    stats=dict(counts={k:len(x) for k,x in blocks.items()},dev_scans=NS,evaluation_only=True,video=False,holdout_scenes_opened=0,
        tables={k:io.sha(out/(k+'.csv')) for k in blocks})
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["15A","15B","15C2","15D","15C",'meta','inbox','source','logs']:
        for src in sorted((r/name).rglob('*')):
            if not src.is_file() or src.is_symlink() or r not in src.resolve().parents:continue
            if src.suffix in ('.ply','.npz','.npy','.png'):
                big.append(dict(path=str(src.relative_to(r)),bytes=src.stat().st_size,sha256=io.sha(src)))
            elif src.suffix in ('.csv','.json','.log','.sh','.rc','.sha256','.txt','.py','.bundle','.pid','.md','.yaml','.ptx'):
                pack.append(src)
    if big:table(out/'on_disk.csv',big)
    else:(out/'on_disk.csv').write_text('path,bytes,sha256\n')
    status=dict(**stats,omitted_large_files=len(big),
                large_inventory=io.sha(out/'on_disk.csv'),utc=datetime.now(timezone.utc).isoformat(),code=io.sha(Path(__file__)))
    io.put(out/'verified.json',status)
    pack+=sorted(r.glob('*.sh'))+sorted(out.glob('*'))
    m=r/'milestones';m.mkdir(exist_ok=True)
    dst=m/'round15-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

