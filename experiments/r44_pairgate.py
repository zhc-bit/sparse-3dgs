"""Independent two-camera fit and two-camera veto for D1 and D2a.
The image-only arm reads no masks, depths, or reference projections.
The locked tasks never depend on these results.
"""
import argparse,gc
import numpy as np
import torch
from . import r44_sidepatch as side,r44_diagposes as poses,r44_writecheck as W
from .r44_writecheck import m,task,ind,B,f,R,L,sh,rk,rec
from .r34_span import target
from .r32_sources import _read
CAMPIN='e54b847db274189b9a0f9e40ae8dd20538d5a404e6aa1bf6f7502d71156ddad5'
PAIRS={'fit':(46,42),'check':(47,43)}
NAMES=('D2a','D1')
def controls():
    reg=W.root('control1')
    rec.match(reg/'verified.json','d416287e71c09d29181b420effb16c03124970cbf3850e1c3453e3b6005c420c')
    a=rec.verify(reg)['request']
    assert a['pin']==W.GROUP and a['arms']==list(W.KEYS)
    return m.book()
def where(n,tag,arm,stage):
    assert stage in PAIRS and arm in NAMES
    return rec.checked(R.location(n,tag,'44D-pair')/arm/stage)
def registry(tag,arm,stage):
    assert tag.isalnum() and arm in NAMES and stage in PAIRS
    return rec.checked(rec.base(44)/'results'/'44D-locked'/tag/arm/stage)
def cams(n,ids):
    where=poses.where('diag1');rec.match(where/'verified.json',CAMPIN)
    z=rec.verify(where)
    p=where/f'scan{n}.npz'
    ids0=rk.arr(p)
    k,e,source=poses.calibration(n,ids)
    assert z['request']['matrices'][str(n)]==source
    for j,i in enumerate(ids):
        idx,=np.where(ids0['camera']==i)[0]
        assert np.array_equal(k[j],ids0['K'][idx]) and np.array_equal(e[j],ids0['E'][idx])
    return k,e
def pictures(n,root,ids):
    assert n in rec.DEV and ids in PAIRS.values()
    rows=[];proof={}
    for i in ids:
        path=rec.checked(root/f'scan{n}/image'/f'{i:06d}.png')
        doc=rec.read(path.with_suffix('.json'))
        assert doc['scan']==n and doc['view']==i and doc['path'].endswith(f'/scan{n}/image/'+path.name)
        rec.match(path,doc['sha256']);proof[str(i)]=doc['sha256']
        rgb=_read(path,3)
        assert rgb.shape==(1200,1600,3) and rgb.dtype==np.uint8
        rows.append(rgb)
    return np.stack(rows),proof
def actual(n,stage,arm):
    ids=PAIRS[stage];k,e=cams(n,ids)
    root=target(rec.DEV);extra=[]
    if arm=='D1':
        from . import r44_d1ref as ref
        frame,proof=ref.privileged(n,root,ids);extra=[ref.__file__]
    else:
        assert arm=='D2a'
        frame,proof=pictures(n,root,ids)
        frame=frame.astype('f4')/255.
    assert sorted(map(int,proof))==sorted(ids)
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
    return T(k),T(e),T(frame),proof,extra
def verify(tag,arm,stage,pin):
    assert pin and len(pin)==64
    path=registry(tag,arm,stage)
    rec.match(path/'verified.json',pin)
    data=rec.verify(path)['request']
    assert data['stage']==stage and data['tag']==tag and data['arm']==arm
    assert data['cameras']==list(PAIRS[stage]) and data['anchor']==m.PIN
    for n in rec.DEV:
        t=where(n,tag,arm,stage)
        rec.match(t/'verified.json',data['book'][str(n)])
        r=rec.verify(t)
        assert r['request']['scan']==n and r['request']['previous']==data['previous']
        assert r['request']['arm']==arm and r['request']['stage']==stage
        assert r['request']['camera_pin']==CAMPIN and r['request']['commit']==data['generation']
    return data
def receipt(n,tag,arm,stage):
    d=where(n,tag,arm,stage);a=rec.verify(d)
    q=rk.arr(d/'decision.npz')
    assert L.digest(q)==a['digest'] and len(q['idx'])==len(q['accept'])
    assert np.array_equal(q['idx'][q['accept']],q['kept'])
    assert not (q['accept']&~q['yes']).any() and len(q['kept'])<=f.CAP
    assert (np.diff(q['idx'])>0).all()
    return q
def summary(n,arm,stage,h,data):
    rows=[];idx=data['idx']
    for i in range(-1,len(h['centres'])):
        q=np.ones(len(idx),bool) if i<0 else h['task'][idx]==i
        d=dict(scan=n,arm=arm,stage=stage,task=i,rows=int(q.sum()),parents=len(np.unique(h['id'][idx[q]])))
        for k in ('inside','inspect','signal','match','yes','accept','conflict','occluded','dual','left','right'):
            d[k]=int(data[k][q].sum()) if k in data else 0
        for j,t in enumerate(('N','T')):
            d[t]=int((q&data['accept']&(h['kind'][idx]==j)).sum())
        assert d['N']+d['T']==d['accept']<=d['yes']<=d['match']<=d['signal']<=d['inspect']<=d['inside']<=d['rows']
        d['cells']=len(np.unique(f.cells(h['x'][idx[q&data['accept']]]),axis=0))
        rows.append(d)
    assert sum(z['accept'] for z in rows[1:])==rows[0]['accept']
    return rows
@torch.no_grad()
def evaluate(n,args,book):
    tag=args.tag;stage=args.stage;arm=args.arm
    start=R.now();torch.cuda.reset_peak_memory_stats()
    o,h,z=W.source(n,'tasks1',book)
    gate=(h['task']>=0)&h['legal']&(h['kind']!=2)&h['visible'].any(0)
    if stage=='fit':
        assert not args.previous;idx=np.flatnonzero(gate).astype('i8')
    else:
        assert stage=='check' and args.previous
        idx=receipt(n,tag,arm,'fit')['kept']
        assert gate[idx].all()
    k,e,frame,proof,extra=actual(n,stage,arm)
    req=dict(scan=n,tag=tag,arm=arm,stage=stage,source=o['hash'],anchor=m.PIN,
        camera_pin=CAMPIN,cameras=list(PAIRS[stage]),observations=proof,previous=args.previous,
        candidates=L.digest(dict(ix=idx)),**W.protocol(__file__,side.__file__,poses.__file__,*extra))
    d=where(n,tag,arm,stage)
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSEPAIR44D',n,arm,stage,flush=True);return
    rec.put(d/'request.json',req)
    boxes=[]
    for j in range(0,max(len(idx),1),2048):
        ix=B.move(idx[j:j+2048])
        if not len(ix):
            assert stage=='check'
            # Preserve the empty task without synthesizing a match.
            box={k:np.zeros(0,bool) for k in ('inside','inspect','signal','match','yes')}
            box.update(a=np.zeros(0,'f4'),b=np.zeros(0,'f4'))
        else:
            if arm=='D1':ans=side.ideal(z[0][ix],k,e,frame)
            else:ans=side.photo(z[0][ix],z[1][ix],k,e,frame)
            box={k:sh.numpy(t) for k,t in ans.items()}
        boxes.append(box)
    result={k:np.concatenate([b[k] for b in boxes]) for k in boxes[0]}
    assert all(len(t)==len(idx) and np.isfinite(t).all() for t in result.values())
    yes=result['yes'].copy() if stage=='check' else side.choose(idx,h,result,f.CAP)
    kept=idx[yes]
    assert len(kept)==len(np.unique(h['id'][kept]))
    data=dict(**result,idx=idx,accept=yes,kept=kept)
    rows=summary(n,arm,stage,h,data)
    rk.pack(d/'decision.npz',**data);rec.table(d/'counts.csv',rows)
    stamp=L.digest(data);assert L.digest(rk.arr(d/'decision.npz'))==stamp
    rec.seal(d,req,[d/x for x in ('request.json','decision.npz','counts.csv')],summary=rows[0],digest=stamp,
          tasks=sum(z['accept']>0 for z in rows[1:]),seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    receipt(n,tag,arm,stage)
    print('PAIRS44D',n,arm,stage,rows[0],sum(z['accept']>0 for z in rows[1:]),flush=True)
def close(args,book):
    tag=args.tag;stage=args.stage;arm=args.arm
    seen=[];books={};commits=set()
    for n in rec.DEV:
        d=where(n,tag,arm,stage);a=rec.verify(d);r=a['request']
        assert r['tag']==tag and r['previous']==args.previous and r['stage']==stage and r['arm']==arm and r['scan']==n
        assert r['source']==book['book'][str(n)]['digest'] and r['camera_pin']==CAMPIN
        assert r['cameras']==list(PAIRS[stage]) and sorted(map(int,r['observations']))==sorted(PAIRS[stage])
        q=receipt(n,tag,arm,stage)
        assert len(q['kept'])==a['summary']['accept']
        if stage=='check':assert np.array_equal(q['idx'],receipt(n,tag,arm,'fit')['kept']) and np.array_equal(q['yes'],q['accept'])
        if arm=='D2a':assert 'r44_d1ref.py' not in r['code']
        commits.add(r['commit']);books[str(n)]=rec.sha(d/'verified.json')
        seen.append(dict(**a['summary'],tasks=a['tasks'],peak=a['peak'],seconds=a['seconds']))
    assert len(commits)==1
    req=dict(tag=tag,arm=arm,stage=stage,book=books,previous=args.previous,anchor=m.PIN,
          generation=next(iter(commits)),cameras=list(PAIRS[stage]),**W.protocol(__file__,side.__file__,poses.__file__))
    p=registry(tag,arm,stage);rec.table(p/'summary.csv',seen);rec.seal(p,req,[p/'summary.csv'])
    seal=rec.sha(p/'verified.json');verify(tag,arm,stage,seal)
    print('PAIRPIN44D',arm,stage,seal,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='pair1')
    p.add_argument('--stage',required=True,choices=PAIRS);p.add_argument('--arm',choices=NAMES,required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV);p.add_argument('--previous')
    p.add_argument('--seal',action='store_true')
    a=p.parse_args();w=controls()
    if a.stage=='fit':assert not a.previous
    else:verify(a.tag,a.arm,'fit',a.previous)
    if a.seal:
        assert not a.scan;close(a,w)
    else:
        assert a.scan;R.setup();side.smoke('cuda')
        for n in a.scan:evaluate(n,a,w);gc.collect();torch.cuda.empty_cache()
