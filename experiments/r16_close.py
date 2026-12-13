"""Round 16 archival checks. Extra evidence files remain in the experiment directory."""
from pathlib import Path
from datetime import datetime,timezone
import os,csv,sys,json,tarfile
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,folder
from .r6_weak_fast import table
from .r12_exact import measure
STAGES=["16A","16B","16C1","16C2","16C3","16C4","16D1","16D2","16D3","16D4","16E"]
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def rc(p):
    assert p.exists() and int(p.read_text().strip())==0,p
def close():
    r=folder('R16');out=r/'closure-v1';out.mkdir(exist_ok=True)
    if (out/'verified.json').exists():raise FileExistsError(out)
    for stage in STAGES+['gpu-observe']:rc(r/f'meta/{stage}.rc')
    manifest=[];cap=[];fields=[];paths=[];acts=[];summary=[];support=[];groups=[];bound=[];actions=[]
    for n in NS:
        name=f'scan{n}'
        D={st:r/st/name for st in STAGES}
        Z={st:io.read(p/'sealed.json') for st,p in D.items()}
        for st,p in D.items():
            a=Z[st]
            assert a['scan']==n
            manifest.append(dict(scan=n,stage=st,sec=a['seconds'],hash=io.sha(p/'sealed.json'),code=a['code']))
            if st in ('16B','16C4','16D3','16D4','16E'):
                for k,h in a['files'].items():io.verified(p/k,h)
        for key,h in Z['16A']['files'].items():
            loc=D['16A']/('cam'+key)
            tag=io.read(io.verified(loc/'verified.json',h))
            for k,sh in tag['files'].items():io.verified(loc/k,sh)
            paths.extend(dict(scan=n,camera=key,**u) for u in rows(loc/'preserved.csv'))
        assert Z['16B']['replay']==24
        cap+=rows(D['16B']/'capacity.csv')
        for key,hashes in Z['16C1']['files'].items():
            loc=D['16C1']/('cam'+key)
            for k,h in hashes.items():io.verified(loc/k,h)
        fields+=rows(io.verified(D['16C1']/'summary.csv',Z['16C1']['summary']))
        plan=io.read(io.verified(D['16C2']/'planned.json',Z['16C2']['plan']))
        ids=plan['ix'];assert sorted(set(j for a in plan['orders'].values() for j in a))==ids
        with np.load(io.verified(D['16C2']/'ratings.npz',plan['ratings'])) as src:
            X=src['X'];F=src['F'];assert np.isfinite(F).all() and len(F)==Z['16C2']['count']
        ref=None
        for st,sc in [('16C3','16C4'),('16D1','16D3'),('16D2','16D4')]:
            d=D[st];tag=Z[st];z=Z[sc]
            assert tag['source']==io.sha(D['16C2']/'sealed.json') and set(map(int,tag['files']))==set(ids)
            assert z['source']==io.sha(d/'sealed.json')
            groups.extend(dict(stage=st,**q) for q in rows(D[sc]/'strategies.csv'))
            if ids:
                a=rows(D[sc]/'support.csv');assert len(a)==len(ids)*4 and not z['visibility_deltas'] and z['cpu_error']<1e-7
                support+=a
            pix=set();pts=[];separated=[];N=0;B=0;pair=0;common=0
            for i in ids:
                p=d/f'task{i}'
                q=io.read(io.verified(p/'joint.json',tag['files'][str(i)]))
                both=True;centers=[];u=q['task'].get('crop',dict(kept=576,fallback=False))
                for k,h in q['audit'].items():
                    g=io.read(io.verified(p/k/'audit.json',h))
                    v=io.verified(p/k/'patch.ply',g['patch'])
                    import open3d as o
                    obj=o.io.read_triangle_mesh(str(v))
                    centers.append(np.asarray(obj.vertices).mean(0))
                    assert len(obj.triangles)==2*u['kept'] and g['added']==u['kept']
                    io.verified(p/k/'delta.npz',g['gaussian']['delta_sha256'])
                    assert not g['generation'] and g['gaussian']['rollback_rows_shared']
                    if k in q['exported']:
                        b=q['exported'][k]['mesh'];io.verified(p/k/'assembled.ply',b['sha'])
                    both=both and g['isolated']
                    N+=int(k=='N' and g['isolated']);B+=int(k=='F' and g['isolated'])
                    acts.append(dict(scan=n,stage=st,id=i,mode=k,passed=g['isolated'],fail=','.join(g['failures']),joint=q['common'],pixel=q['pixel'],
                         added=g['added'],area=g['area_mm2'],fallback=u['fallback'],n0=q['values'][0],n1=q['values'][2],n2=q['values'][3],
                         **{nm:int(i in order) for nm,order in plan['orders'].items()}))
                pair+=int(both);common+=int(q['common'])
                if q['pixel']:
                    assert both and q['common'] and q['values'][2]>0 and q['winner']['anchors']>=max(12,q['anchors']*.5)
                    pix.add(i)
                    x=np.stack(centers)
                    if not pts or np.linalg.norm(np.concatenate(pts)[:,None]-x,axis=2).min()>=.03:pts.append(x);separated.append(i)
            if ref is None:ref=pix
            assert len(pix)==tag['stats'].get('pixel',0)
            v=dict(scan=n,stage=st,total=len(ids),N=N,F=B,both=pair,common=common,pixel=len(pix),new=len(pix-ref),lost=len(ref-pix),spaced=len(pts),
                fallback=tag['stats'].get('fallback',0),shrink=tag['stats'].get('shrink',0),cells=tag['stats'].get('cells',len(ids)*576))
            print('PAIR',*v.values(),flush=True)
            summary.append(v)
        assert Z['16E']['actions']==len(ids)*6
        bound+=rows(D['16E']/'bound.csv')
        actions+=rows(D['16E']/'actions.csv')
    tables=dict(stages=manifest,capacity=cap,field=fields,paths=paths,audit=acts,paired=summary,support=support,strategies=groups,bound=bound,actions=actions)
    stats={k:len(a) for k,a in tables.items()}
    assert len(acts)==1482 and len(paths)==936 and len(support)==len(acts)*2 and len(actions)==len(acts)*8
    for key,a in tables.items():table(out/(key+'.csv'),a)
    # Verify code, arrays and exported surfaces without packaging duplicate PLY/NPZ.
    big=[];pack=[]
    for name in ["16A","16B","16C1","16C2","16C3","16C4","16D1","16D2","16D3","16D4","16E",'meta','inbox','source','logs']:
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
    dst=m/'round16-verified-v1.tar.gz'
    with tarfile.open(dst,'x:gz',compresslevel=4) as t:
        for f in pack:t.add(f,arcname=f.relative_to(r),recursive=False)
    with tarfile.open(dst,'r:gz') as a:
        assert len(a.getnames())==len(pack)
        assert json.loads(a.extractfile('closure-v1/verified.json').read())==io.read(out/'verified.json')
    h=io.sha(dst)
    dst.with_suffix('.gz.sha256').write_text(h+'  '+str(dst.relative_to(r))+'\n')
    print('VERIFIED',stats,'omitted',len(big),'archive',len(pack),dst.stat().st_size,h)
if __name__=='__main__':close()

