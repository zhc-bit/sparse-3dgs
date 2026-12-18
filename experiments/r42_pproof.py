"""Read-only checks: compare timing inputs against the quality pipeline.
Run on CPU, after timing workers release their GPU. Numerical diagnostics are
saved only in new per-attempt directories under 42D. DEV scenes only.
"""
import argparse,os,sys,hashlib,json
from pathlib import Path
import numpy as np
from . import r42_pclock as pc,r42_archive as ar
from .r32_sources import DEV,io,folder,SOURCES
W=folder('W');T=W/'results/42D/paired'
def audit(n,arm,d,front):
    assert n in DEV and arm in ('M0','M1') and d==d.resolve(strict=True)
    assert T in d.parents
    v=io.read(d/'verified.json');q=v['request'];o=v['result'];ev=v['events']
    assert q['scan']==n and q['arm']==arm and q['front']==front and q['seed']==601
    assert q['device']==('0' if n in (24,40) else '1')
    a=o['phase_audit'];policy=a['phase'];s=a['state']
    assert a['base']==io.sha(pc.ORIGINAL)
    assert q['module']==io.sha(pc.SCRIPT)
    if not front:assert policy==pc.POLICY and a['variant']=='quality'
    for key in ['sfm','sfm_call','sfm_end']:
        assert s[key]['matmul']==policy['sfm']
    for key in ['align','align_call','align_end','priors','charts','depth_weights','fit22','fit25','fit28']:
        assert s[key]['matmul']==policy['align']
    if not front:assert not s['grid']['matmul'] and not s['grid_end']['matmul']
    f=io.read(io.verified(d/'sfm-artifacts.json',a['sfm']))['artifacts']
    c=io.read(io.verified(d/'chart-artifacts.json',a['charts']))['sha']
    src=W/'results/42C'/f'scan{n}'
    base=io.read(src/'shared/round2-sfm.json')['artifacts']
    assert set(f)==set(base) and len(f)==11
    # cameras.json includes the unique absolute path of the trial. Calibration
    # is checked via the native binary records and the three projected anchors.
    diff=[k for k in sorted(f) if k!='cameras.json' and f[k]!=base[k]]
    r=io.read(src/arm/'alignment.json')
    assert [p['view'] for p in r['prior']]==list(SOURCES)
    points=[p['anchor_hash'] for p in r['prior']]==a['anchor']
    old=io.verified(src/arm/'initial.npz',r['files']['initial.npz'])
    with np.load(old,allow_pickle=False) as h:
        truth={k:h[k] for k in ('z','disp')}
    assert [item['image_hash'] for item in r['prior']]==a['image']
    assert [item['tensor'] for item in r['prior']]==a['tensor']
    assert not diff and points,(diff,points)
    match={k:pc.digest(x)==a['inputs'][k] for k,x in truth.items()}
    result=dict(scan=n,arm=arm,rep=q['repeat'],front=front,receipt=io.sha(d/'verified.json'),
        variant=a['variant'],sfm=policy['sfm'],align=policy['align'],anchor=points,
        image=True,tensor=True,sfm_changed=diff,initial=match,cloud=f['points.ply'],charts=c,
        duration=ev['charts']['elapsed']-ev['priors']['elapsed'],sources=io.sha(src/arm/'alignment.json'),
        exact=not diff and points and all(match.values()))
    if front or arm=='M1':
        arrays={}
        with np.load(io.verified(d/'diagnostic.npz',a['diagnostic']),allow_pickle=False) as g:
            for k,z in truth.items():
                t=g[k];assert pc.digest(t)==a['inputs'][k] and z.shape==t.shape
                u=np.abs(z.astype('f8')-t.astype('f8'))
                assert np.isfinite(u).all() and (not np.any(u))==match[k]
                arrays[k]=dict(mean=float(u.mean()),max=float(u.max()),changed=int((u!=0).sum()),
                    per_view=[float(x.mean()) for x in u])
        result['delta']=arrays
    print('PROOF42',n,arm,d.name,a['variant'],len(diff),points,match['disp'],match['z'],
        round(result['duration'],5),f['points.ply'][:12],flush=True)
    if front or arm=='M1':print('NUM42',n,*[round(arrays[k][w],10) for k in ('disp','z') for w in ('mean','max')],flush=True)
    return result
def check(n,arm,tag,front):
    assert tag.isalnum()
    if front:
        parent=T/tag;slots=[parent/'cold',parent/'warm1']
    else:
        ar.timing([(n,arm,tag)])
        d=[T/f'{tag}-{n}-{arm}-c{i}' for i in [1,2,3]]
        slots=[p/'cold' for p in d]+[d[-1]/('warm'+str(i)) for i in [1,2,3]]
    data=[audit(n,arm,f,front) for f in slots]
    meta=dict(scan=n,arm=arm,tag=tag,front=front,exact=all(i['exact'] for i in data),checks=data,
              source=io.sha(Path(__file__)))
    out=W/'results/42D/consistency'/f'{tag}-{n}-{arm}.json'
    assert out==out.resolve() and W in out.parents
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():assert io.read(out)==meta
    else:io.put(out,meta)
    print('MATH42',n,arm,len(data),meta['exact'],io.sha(out),flush=True)
    if arm=='M0' and data[0]['variant']=='quality':assert meta['exact']
    if arm=='M1':
        # The frozen default attention backend is not bitwise repeatable even
        # with the same tensor. Report ALL changes, including maxima. Do not
        # filter timing samples by output agreement with the frozen model.
        assert all(x['image'] and x['tensor'] and x['anchor'] and not x['sfm_changed'] for x in data)
        print('REPLAY_AUDIT42',n,len(data),sum(x['exact'] for x in data),
              *[max(x['delta']['z'][f]*1000 for x in data) for f in ['mean','max']],flush=True)
def partial(n,arm,tag,i):
    assert n in DEV and arm in ('M0','M1') and tag.isalnum() and i in (1,2,3)
    d=T/f'{tag}-{n}-{arm}-c{i}'
    v=io.read(d/'monitor.json')
    assert v['exclusive'] and not v['errors']
    for name,h in v['receipts'].items():io.verified(d/name,h)
    data=[audit(n,arm,d/x['part'],False) for x in v['records']]
    assert len(data)==(4 if i==3 else 1)
    assert all(x['image'] and x['tensor'] and x['anchor'] and not x['sfm_changed'] for x in data)
    if arm=='M0':assert all(x['exact'] for x in data)
    print('SLOT42',n,arm,i,len(data),sum(x['exact'] for x in data),io.sha(d/'monitor.json'),flush=True)

def dry():
    import torch
    from . import r42_clock
    assert r42_clock.SCRIPT==pc.ORIGINAL and len(DEV)==4
    torch.set_num_threads(2)
    assert pc.POLICY==dict(sfm=True,align=True,grid=False)
    for start in (True,False):
        torch.backends.cuda.matmul.allow_tf32=start
        for k in ['sfm','align','grid','sfm','align','grid']:
            pc.choose(pc.POLICY[k]);pc.check(pc.POLICY[k])
    for n in DEV:
        for arm in ('M0','M1'):
            d=W/f'results/42C/scan{n}'
            old=io.read(d/'shared/round2-sfm.json')['artifacts']
            assert len(old)==11 and 'cameras.json' in old and 'points.ply' in old
            src=d/arm;q=io.read(src/'alignment.json')
            assert len(q['prior'])==3 and [p['view'] for p in q['prior']]==list(SOURCES)
            arr=io.verified(src/'initial.npz',q['files']['initial.npz'])
            with np.load(arr,allow_pickle=False) as h:
                assert h['z'].shape==h['disp'].shape and len(h['z'])==3
                print('EXPECTED42',n,arm,old['points.ply'][:12],pc.digest(h['disp'])[:12],pc.digest(h['z'])[:12],flush=True)
    print('PHASE_TEST42',pc.POLICY,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--scan',type=int,choices=DEV)
    p.add_argument('--arms',nargs='+',choices=['M0','M1']);p.add_argument('--front',action='store_true')
    p.add_argument("--slot",type=int,choices=(1,2,3))
    a=p.parse_args()
    if a.tag=='dry':dry()
    else:
        assert a.scan and a.arms
        for arm in a.arms:
            if a.slot:partial(a.scan,arm,a.tag,a.slot)
            else:check(a.scan,arm,a.tag,a.front)
