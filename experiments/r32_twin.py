"""32F. Supply missing MAtCha counterpart in each split without changing the primary run.
Audit both initial-count settings against the exact same chart and camera file.
"""
from . import r32_audit as audit,r32_equal as eq,r32_fair as fair,matcha_stage as official
from .r32_fit import *
from .r32_formal import historical
from unittest.mock import patch
import sys,json

def paths(n,tag):
    root=(folder('R3')/'e2' if n in DEV else folder('R2')/'e2/e2')/f'scan{n}'
    base=scene(n,tag) if n in DEV else folder('R2')/'e2-surface-v2/e2'/f'scan{n}'
    return root,base,('native' if n in DEV else 'shared_native')

def identification(n,tag):
    root,base,key=paths(n,tag);front=root/'native'
    align=io.read(scoped(front/'round2-align.json'))
    assert align['fingerprint']['official']==official.OFFICIAL_SHA
    charts=io.sha(scoped(front/'charts_data.npz'));cameras=io.sha(scoped(front/'cameras.json'))
    assert charts==align['artifacts']['charts_data.npz']
    prev=historical(n)
    pairs={};file='point_cloud/iteration_7000/point_cloud.ply';info={}
    for path,k in [(root,prev['name']),(base,key)]:
        model=path/'models'/k;mesh=path/'final_meshes'/k
        rec=io.read(scoped(model/'round2-refine.json'));fp=rec['fingerprint']
        assert fp['charts']==charts and fp['cameras']==cameras
        assert fp['initial_count']==(100000 if k=='shared_native' else None)
        assert fp['official']==official.OFFICIAL_SHA and fp['adapter']==io.sha(Path(official.__file__))
        chk=io.verified(scoped(model/file),rec['artifacts'][file])
        cmd=next(x['argv'] for x in map(json.loads,(model/'round2-refine.jsonl').read_text().splitlines()) if 'argv' in x)
        assert cmd[1].endswith('train_with_charts.py') and cmd[cmd.index('--iterations')+1]=='7000'
        assert '--use_mip_filter' in cmd
        meta=io.read(scoped(mesh/'round2-mesh.json'));fn='tetra_mesh_binary_search_7.ply'
        src=io.verified(scoped(mesh/fn),meta['artifacts'][fn])
        assert meta['fingerprint']['cloud']==rec['artifacts'][file]
        assert meta['fingerprint']['official']==official.OFFICIAL_SHA
        config=scoped(model/'cfg_args')
        data=dict(path=str(src),sha=meta['artifacts'][fn],ckpt=rec['artifacts'][file],config=io.sha(config),name=k,steps=7000)
        if k==prev['name']:assert data==prev
        with chk.open('rb') as f:
            number=int(next(l for l in f if l.startswith(b'element vertex ')).split()[-1])
        info[k]=dict(**data,count=number,command=cmd,charts=charts,cameras=cameras,initial=fp['initial_count'],
               recipe=io.sha(model/'round2-refine.json'),mesh_recipe=io.sha(mesh/'round2-mesh.json'))
        pairs[k]=data
    assert set(info)=={'native','shared_native'}
    assert info['native']['command'][6:]==info['shared_native']['command'][6:]
    return pairs[key],info

@torch.no_grad()
def compare_twin(n,stage,root):
    precise();t=time.monotonic()
    if (scene(n,stage)/'sealed.json').exists():
        assert receipt(n,stage)[1]['models']==identification(n,root)[1]
        sealed(n,stage,'pair.csv');return
    rec,info=identification(n,root);d=out(n,stage);files={}
    source='32DInput' if n in TRANSFER else '32A2'
    w=get(n,source,'full_std');sizes=w['z'].shape[-2:]
    R,Y,parts,sides,keep,records,proof=audit.cohort(n,d)
    cams=[calibration(k,e,*sizes) for k,e in zip(w['K'],w['E'])]
    with patch.object(audit,'historical',return_value=rec),patch.object(eq,'historical',return_value=rec):
        rgb,z,e,old=audit.matcha(n,d,records,keep)
        G,identity=eq.official(n)
        assert identity==old==rec and len(G[0])==info[rec['name']]['count']
        normal,scope=eq.resample(n,'other',G,cams,'depth')
    files['matcha.npz']=io.sha(d/'matcha.npz')
    archive(d,files,'other',z=normal)
    bank=dict(original=rec,grid=r7_mesh.write_mesh(d/'grid.ply',grid(w,normal)))
    files['grid.ply']=bank['grid']['sha']
    rows=[]
    for kind,h in [('median',z),('expected',e),('mesh',audit.mesh32(rec,R))]:
        rows+=audit.details(n,'matcha',kind,h,Y,parts,h)
    table(d/'scope.csv',scope);table(d/'pair.csv',rows);table(d/'rgb.csv',rgb)
    if (d/'knn-cost.json').is_file():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish(n,stage,d,files,__file__,source=source,models=info,bank=bank,extra=rec['name'],proof=proof,
           seconds=time.monotonic()-t)
    print('DONE',n,rec['name'],len(G[0]),len(rows),round(time.monotonic()-t,3),flush=True)
def extend(n,twin):
    src,field,arms=fair.layout(n)
    identity=receipt(n,twin)[1]['extra']
    a=arms.pop('official');arms['shared' if n in DEV else 'native']=a
    arms['native' if n in DEV else 'shared']=(twin,'matcha',twin,'other')
    assert identity==('native' if n in DEV else 'shared_native') and len(arms)==15
    return src,field,arms
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--src',default='32FNative');p.add_argument('--common',action='store_true')
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    if a.common:
        src,field,arms=extend(ns[0],a.src)
        stages={src,field,'32DCheck' if ns==TRANSFER else '32C3AllCheck'}
        for s,k,t,g in arms.values():stages.update([s,t])
        lock={s:freeze(s,ns) for s in sorted(stages)}
        with patch.object(fair,'layout',return_value=(src,field,arms)):
            for n in a.scan:fair.full(n,a.out,lock)
    else:
        for n in a.scan:compare_twin(n,a.out,a.src)
