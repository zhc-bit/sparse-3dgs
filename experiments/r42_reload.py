"""R42A. Reuse the frozen renderer, hash all outputs and isolate numerical refit variation."""
import os, csv, sys, time, json
from pathlib import Path
import numpy as np
import torch, cv2
from . import r41_triplet as k
from .r41_state import DEV,precise,folder,scoped,io,arr
from .r34_fov import target,ready,bank34,msha,measure
from .r32_sources import table
from .r41_interface import prepare

def rows(f):
    with f.open() as r:return list(csv.DictReader(r))

def validated(f,manifest):
    q=io.read(f/'complete.json')
    assert q['identity']['manifest']==io.sha(manifest)
    assert q['mode']=='K' and q['video']==0 and q['field']['count']==1016064
    assert len(rows(f/'sensors.csv'))==8 and len(rows(f/'matches.csv'))==6
    assert set(q['inputs'])==set('rgb z center keep low high delta basis'.split())
    for key,h in q['files'].items():io.verified(scoped(f/key),h)
    return q

@torch.no_grad()
def check(n):
    assert n in (24,37,40,106)
    root=scoped(Path(os.environ['W'])/'results/42A')
    old=scoped(folder('R41')/'handoff')
    ref=old/'41Delivery'/f'scan{n}'
    f=old/'exports'/f'scan{n}/K'
    g=root/'independent'/f'scan{n}/K'
    path=old/'inputs'/f'scan{n}.json'
    # Reconstruct and compare the source manifest to the archived one.
    prepare(n,root/'input-audit')
    assert io.read(path)==io.read(root/'input-audit/inputs'/path.name)
    assert k.read_inputs(path)[1][2][0].shape==(1164,1552,3)
    q=validated(f,path);r=validated(g,path)
    assert q['identity']==r['identity']
    data={key:q['inputs'][key]==r['inputs'][key] for key in q['inputs']}
    proof=io.read(ref/'verified.json')
    io.verified(ref/'traces.csv',proof['files']['traces.csv'])
    hashes={int(x['camera']):x for x in rows(ref/'traces.csv') if x['arm']=='K'}
    assert len(hashes)==25
    d=root/'audit'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'ok.json').exists():
        v=io.read(d/'ok.json')
        for name,h in v['files'].items():io.verified(d/name,h)
        assert v['source']==io.sha(f/'complete.json') and v['fit']==io.sha(g/'complete.json')
        print('CACHED',n,flush=True);return
    fields=[k.points.read(t/'field.npz') for t in (f,g)]
    xyz=1000*np.linalg.norm(fields[0]['xyz'].astype('f8')-fields[1]['xyz'],axis=1)
    mods=list(map(k.points.cuda,fields))
    for j,t in enumerate([f,g]):
        with np.load(t/'median.npz',allow_pickle=False) as refcam:
            for i in range(3):
                with np.load(t/f'camera{i}.npz',allow_pickle=False) as cam:
                    assert np.array_equal(cam['K'],refcam['K'][i])
                    assert np.array_equal(cam['w2c'],refcam['E'][i])
                    a=k.points.rays(mods[j],cam['K'],cam['w2c'],504,672)
                    np.testing.assert_array_equal(arr(a['z']),refcam['z'][i])
                    if j==0 and i==0:
                        with np.load(root/f'reload{n}.npz',allow_pickle=False) as first:
                            for name in a:np.testing.assert_array_equal(first[name],arr(a[name]))
    print('RELOADED',n,int(sum(data.values())),float(xyz.mean()),flush=True)
    br=target(DEV);assert ready(DEV)==io.read(br/'eligibility.json')
    bank,inputs,_,hh=bank34(n,DEV,br)
    assert len(bank)==25
    shots=[];delta=[];traces=[]
    for v,l,e,im,y,sets in bank:
        pair=[]
        for label,mod in zip(['sealed','independent'],mods):
            t=time.monotonic()
            a=k.points.rays(mod,l,e,1200,1600);torch.cuda.synchronize()
            dt=time.monotonic()-t
            b=dict(scan=n,camera=v,arm=label,median=msha(a['z']),rgb=msha(a['rgb']),alpha=msha(a['alpha']))
            if label=='sealed':
                assert all(b[key]==hashes[v][key] for key in ('rgb','median','alpha')),(n,v,b,hashes[v])
            traces.append(b)
            for row in measure(n,label,v,dt,a['rgb'],a['z'],a['alpha'],im,y,sets):
                row.update(miss_rate=row['miss']/row['n'])
                shots.append(row)
            pair.append(a)
        delta.append(dict(scan=n,camera=v,**{key:float((pair[0][key]-pair[1][key]).abs().double().mean()) for key in ('rgb','z','alpha')}))
        if len(delta)%5==0:
            table(d/'traces.csv',traces);table(d/'views.csv',shots);table(d/'drift.csv',delta)
            print('CHECK',n,len(delta),flush=True)
    summary=[]
    for arm in ['sealed','independent']:
        s=[x for x in shots if x['arm']==arm and x['part']=='fg']
        assert len(s)==25
        summary.append(dict(arm=arm,**{j:float(np.mean([x[j] for x in s])) for j in ['L5','L200','miss_rate','psnr','ssim']}))
    assert len(shots)==100 and len(traces)==50
    table(d/'summary.csv',summary)
    z=dict(scan=n,input_match=data,xyz_mean_mm=float(xyz.mean()),xyz_p99_mm=float(np.quantile(xyz,.99)),summary=summary,
           files={p.name:io.sha(p) for p in d.glob('*.csv')},peak=torch.cuda.max_memory_allocated(),views=25,
           source=io.sha(f/'complete.json'),fit=io.sha(g/'complete.json'),code=io.sha(Path(__file__)),proof=hh)
    io.put(d/'ok.json',z)
    for a in summary:print('CHECK42',n,a['arm'],*[round(a[j],7) for j in ['L5','L200','miss_rate','psnr','ssim']],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1);precise()
    for n in [24,37,40,106]:check(n)
