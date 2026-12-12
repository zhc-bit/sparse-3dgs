"""10A: separate field of view, context and extension at the same angular step.
This module imports no scoring data. 'ring' keeps the actual original foreground.
"""
import argparse,time
from pathlib import Path
import numpy as np
from . import real_anchor_surface as io
from .r7_mesh import NS,IDS,scoped,folder,grid_mesh,write_mesh
from .r9_front import legacy
from .r9_direct import parent9
from .r9_connect import prior9,measure_area,compact

def parent10(n):
    a=parent9(n)
    a.update(prior9(n,['direct','native504']))
    a.update(prior9(n,['center','blend','donly'],'9D'))
    return a
def seal(stage):
    assert stage.isalnum()
    r=folder('R10');dest=r/('6F'+stage)/'frozen.json'
    if dest.exists():raise FileExistsError(dest)
    pool={}
    for n in NS:
        k=f'scan{n}';d=r/stage/k;z=io.read(d/'sealed.json')
        assert n==z['scan']
        for name,w in parent10(n).items():assert w['sha']==z['bank'][name]['sha']
        for q in z['bank'].values():io.verified(scoped(q['path']),q['sha'])
        if pool:assert set(next(iter(pool.values())))==set(z['bank'])
        pool[k]=z['bank']
        ctl=r/'controls'/k/'registered.json';prior=folder('R6')/'controls'/k/'registered.json'
        if not ctl.exists():io.put(ctl,io.read(prior))
        assert io.read(ctl)==io.read(prior)
    io.put(dest,pool)
    print('SEALED',stage,io.sha(dest),sorted(pool[k]),flush=True)

def pinned(n):
    A,path,old=legacy(n);r=folder('R10')/'front'/f'scan{n}'
    rec=io.read(r/'sealed.json')
    assert rec['scan']==n and rec['legacy']==old['npz_sha256']
    def read(file):
        with np.load(file,allow_pickle=False) as q:
            np.testing.assert_array_equal(q['views'],IDS)
            np.testing.assert_allclose(q['w2c_input'],A['extrinsics'],atol=1.e-6)
            return [dict(K=q['K_processed'][j].astype('f8'),w2c=q['w2c_input'][j],z=q['depth_z'][j],
                      c=q['confidence'][j],rgb=q['processed_rgb'][j]) for j in range(3)]
    allmaps={'native504':read(path)}
    for key,value in rec['frames'].items():
        p=io.read(io.verified(r/(key+'.json'),value['identity']))
        assert p['data']==value['file'] and p['scan']==n
        allmaps[key]=read(io.verified(r/(key+'.npz'),value['file']))
    return allmaps,io.sha(r/'sealed.json')
def block(v):
    z=v['z'];return grid_mesh(v,np.where((z>0)&np.isfinite(z),z,0.))
def central(v):
    z=v['z'];h,w=z.shape;b=w//8
    assert b*8==w and w-2*b==h
    k=v['K'].copy();k[0,2]-=b
    return dict(K=k,w2c=v['w2c'],**{x:v[x][:,b:-b].copy() for x in ['z','c','rgb']})
def extra(v):
    x,f=block(v)
    E=v['w2c'];w=v['z'].shape[1];b=w//8
    p=(x@E[:3,:3].T+E[:3,3])@v['K'].T
    u=np.rint(p[:,0]/p[:,2]).astype('i4')
    assert np.max(np.abs(p[:,0]/p[:,2]-u))<1e-3
    take=((u<b)|(u>=w-b))[f].any(1)
    return compact(x,f[take])
def build(n):
    t=time.monotonic();d=folder('R10')/'10A'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    bank=parent10(n);a,file=pinned(n)
    for name in ['wide','low','grey','reflect']:
        a[name+'_mid']=[central(v) for v in a[name]]
    report={}
    for name in ('wide_mid','grey_mid','reflect_mid','repeat'):
        stats=[]
        for j,u in enumerate(a[name]):
            o=a['native504'][j]
            np.testing.assert_allclose(o['K'],u['K'],atol=.0002,rtol=1e-6)
            rgb=np.abs(o['rgb'].astype(int)-u['rgb'].astype(int))
            err=np.abs(o['z']-u['z'])*1000.
            stats.append(dict(inside_rgb_changed=int((rgb[:,3:-3].max(-1)>0).sum()),
                       pixels_changed=int((rgb.max(-1)>0).sum()),rgb_max=int(rgb.max()),
                       quantiles_mm=np.nanquantile(err,[.1,.5,.9,.99]).tolist()))
        report[name]=stats
        print('CENTER',name,sum(r['pixels_changed'] for r in stats),sum(r['inside_rgb_changed'] for r in stats),
          round(np.mean([r['quantiles_mm'][1] for r in stats]),5),flush=True)
    src=[block(v) for v in a['native504']]
    ring=[extra(v) for v in a['wide']]
    wide=[block(v) for v in a['wide']]
    # Endpoints on the outer strip come from the wide estimate. No artificial bridges to the old crop.
    area={}
    for label in ['wide','low','wide_mid','low_mid','grey_mid','reflect_mid','repeat','ring','union']:
        chunks=src+ring if label=='ring' else (src+wide if label=='union' else [block(v) for v in a[label]])
        bank[label]=write_mesh(d/(label+'.ply'),chunks);area[label]=measure_area(chunks)
        print(label,area[label]['faces'],round(area[label]['area_mm2']),flush=True)
    assert sum(len(x[1]) for x in src)==bank['native504']['faces']
    assert area['wide']['faces']==area['wide_mid']['faces']+sum(len(x[1]) for x in ring)
    io.put(d/'sealed.json',dict(scan=n,bank=bank,area=area,center=report,front=file,
        code=io.sha(Path(__file__)),seconds=time.monotonic()-t))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['build','seal'])
    a.add_argument('--scan',choices=NS,type=int);a.add_argument('--stage',default='10A')
    p=a.parse_args()
    if p.mode=='build':build(p.scan)
    else:seal(p.stage)

