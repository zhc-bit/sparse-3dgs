"""Verified product readers shared by R52 export and scoring. No target access."""
import os,sys,json,math,csv,time
from pathlib import Path
from unittest.mock import patch
import r52_policy as Z,r52_scope as L,r52_factor as F
from r52_policy import R,J,B,O,S,D,ALL,SIX,VIEWS,HELD,LOCK
from experiments import r46_fifteen as K
from experiments.r43_record import sha,read,match
from functools import lru_cache
PAPER=J/'reports/52'
HERE=Path(__file__).resolve()
SOURCE=B/'exports'
FINAL=B/'all-sealed.json'
def cell(method,n,r=1):
    assert n in ALL and method in Z.METHODS and r in (1,2,3)
    assert method=='K5' or r==1
    return B/method/f'r{r}'
def kpath(method,n,r=1):
    assert method in ('K5','K5Center')
    p=cell(method,n,r);a=read(p/f'seal-{n}.json')
    d=p/f'fixed-{n}-c1/cold/products'
    assert a['scan']==n and sha(d.parents[1]/'monitor.json')==a['monitor']
    return a,d
def krun(method,n,r=1):
    a,d=kpath(method,n,r)
    src=K.SRC if method=='K5' else Z.SRC/'handoff/inputs'
    match(src/f'scan{n}.json',a['input'])
    if method=='K5':assert a['input']==Z.Q['manifest'][str(n)]
    else:assert a['input']==read(src/f'scan{n}.checks.json')['manifest']
    g=read(d/'field.json',a['model']);assert a['geometry']==g['geometry'] and g['count']==1016064 and g['degree']==3
    for f in ('geometry.npz','angles.bin'):match(d/f,g['files'][f])
    match(d/'surface.ply',a['mesh'])
    assert (d/'median.npz').is_file()
    q=read(d.parent/'verified.json')
    assert q['request']['scan']==n and q['request']['seed']==601 and q['request']['config']==Z.Q['model']['k5']
    assert q['request']['weights']==Z.Q['model']['weights'] and q['request']['source']==Z.Q['model']['commit']
    assert q['elapsed']==a['seconds'] and q['result']['model']==a['model']
    m=read(d.parents[1]/'monitor.json');assert m['exclusive'] and not m['errors']
    for f,h in m['receipts'].items():match(d.parents[1]/f,h)
    events={k:b['elapsed'] for k,b in q['events'].items() if 'elapsed' in b}
    return dict(scan=n,method=method,repeat=r,model=a['model'],mesh=a['mesh'],count=g['count'],model_bytes=a['bytes'],mesh_bytes=a['mesh_bytes'],
        source=a['input'],monitor=a['monitor'],seconds=a['seconds'],field=a['field'],gpu=a['gpu'],peak_mib=a['peak_mib'],peak_b=a['peak'],vertices=a['vertices'],
        grid=sha(d/'median.npz'),receipt=sha(d.parent/'verified.json'),**{'t_'+s:t for s,t in events.items()})
def ma(method,n):
    assert method in ('MAtCha','MAtChaDA3') and n in L.COMPARE
    r=cell(method,n)/f'scan{n}'
    done=read(r/'complete.json');d=r/done['path'];b=d/'run'
    q=read(d/'verified.json',done['verified']);raw=q['result'];arm='M0' if method=='MAtCha' else 'M1'
    assert q['request']['arm']==arm and q['request']['scan']==n and q['request']['input']==Z.Q['manifest'][str(n)]
    assert q['request']['plan']==LOCK and done['summary']==raw
    match(d/'train.log',done['log']);match(d/'gpu.csv',done['monitor'])
    def product(stage,sub,h):
        rel,=[rel for rel,x in read(d/(stage+'-artifacts.json'))['artifacts'].items() if x==h]
        return match(b/sub/rel,h)
    pc=product('refine','model',raw['model'])
    mesh=product('mesh','official',raw['native_mesh'])
    match(b/'common.ply',raw['mesh']);match(b/'median.npz',q['median'])
    return b,pc,mesh,q,arm
def matime(method,n):
    b,pc,mesh,q,arm=ma(method,n);v=q['result'];ev=q['events']
    sampled=[]
    for x in (b.parent/'gpu.csv').read_text().splitlines():
        s=x.split(',')
        if len(s)>=3 and s[1].strip().isdigit():sampled.append(int(s[1]))
    return dict(scan=n,method=method,repeat=1,count=v['points'],model=v['model'],mesh=v['native_mesh'],grid=v['mesh'],model_bytes=pc.stat().st_size,mesh_bytes=mesh.stat().st_size,
        peak_b=v['peak_b'],peak_mib=max(sampled) if sampled else None,source=q['request']['input'],field=ev['field']['elapsed'],seconds=q['elapsed'],native_s=v['official_s'],
        vertices=v['native_vertices'],receipt=sha(b.parent/'verified.json'),**{'t_'+s:a['elapsed'] for s,a in ev.items() if 'elapsed' in a})
def dp(n):
    assert n in L.COMPARE
    r=cell('DPGS',n);d=r/f'receipt/scan{n}';s=read(d/'sealed.json')
    q=read(d/'request.json',s['req']);assert q['lock']==LOCK and q['scan']==n and q['repeat']==1
    m=r/f'output/DTU/scan{n}_mast3r_sfm_small_overlap'
    p=match(m/'point_cloud/iteration_10000/point_cloud.ply',s['model'])
    y=match(m/'train/ours_10000/fuse_post.ply',s['post']['sha'])
    return m,p,y,s,d
def dptime(n):
    m,p,y,s,d=dp(n)
    for f,h in s['files'].items():match(m/f,h)
    for f,h in s['logs'].items():match(d/f,h)
    return dict(scan=n,method='DPGS',repeat=1,count=s['count'],model=s['model'],mesh=s['post']['sha'],vertices=s['post']['vertices'],
        model_bytes=p.stat().st_size,mesh_bytes=y.stat().st_size,peak_mib=s['peak'],field=s['train']['wall'],seconds=s['upper_wall'],
        native_s=s['started_to_mesh'],extraction_s=s['mesh']['wall'],nonfinite=s['nonfinite'],log_faults=s['log_faults'],
        receipt=sha(d/'sealed.json'),train_exclusive=s['train']['exclusive'],export_exclusive=s['mesh']['exclusive'])
def stats(phase):
    assert phase in ('first','six','full')
    rows=[]
    for n in ALL:
        for r in ((1,2,3) if phase=='full' or phase=='six' and n in SIX else (1,)):
            rows.append(krun('K5',n,r))
        rows.append(krun('K5Center',n))
        if n in L.COMPARE:
            rows.append(dptime(n))
            for name in ('MAtCha','MAtChaDA3'):rows.append(matime(name,n))
        print('BUILD_AUDIT',phase,n,len(rows),flush=True)
    d=PAPER/'timing'/phase
    R.table(d/'all.csv',rows)
    R.put(d/'timing.json',rows)
    R.seal(d,dict(phase=phase,program=sha(HERE),scope=L.verify()),[d/'all.csv',d/'timing.json'],total=len(rows))
    R.verify(d)
    print('TIMING',phase,len(rows),sha(d/'verified.json'),flush=True)
if __name__=='__main__':stats(sys.argv[1])
