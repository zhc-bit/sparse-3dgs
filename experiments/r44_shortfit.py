"""D2b proposal locks. RGB only, no check images, reference depths or scoring views."""
import argparse,time,gc
import torch
import numpy as np
from . import r44_pairgate as P
from .r44_pairgate import W,side,R,sh,rk,rec,B,L,f,poses
ARMS=('Side','ColorSide')
def where(n,tag,stage):
    assert stage in P.PAIRS
    return R.location(n,tag,'44D-short')/stage
def reg(tag,stage):
    assert stage in P.PAIRS and tag.isalnum()
    return rec.checked(rec.base(44)/'results'/'44D-short-ready'/tag/stage)
def probe(x,q,c,k,e,images):
    s=side.tensor(np.arange(-3,4)*.0008,x)
    b,a=torch.meshgrid(s,s,indexing='ij')
    u,v=side.xyz_axes(q)
    patch=x[:,None]+a.reshape(1,-1,1)*u[:,None]+b.reshape(1,-1,1)*v[:,None]
    terms=[]
    for K,E,I in zip(k,e,images):
        rgb,inside=side.color_patch(patch,K,E,I)
        avg=rgb.mean(-2,keepdim=True)
        texture=(rgb-avg).square().mean((-2,-1)).sqrt()
        diff=(avg[:,0]-c).abs().mean(-1)
        terms.append((inside,texture,diff))
    return {name:sh.numpy(torch.stack(z,1)) for name,z in zip(('frame','texture','color'),zip(*terms))}
def choose(o,arm):
    avail=o['frame']&(o['texture']>=.02)
    if arm=='ColorSide':avail&=o['color']<=.16
    ix=np.where(avail.any(1))[0]
    rank=[o[k][ix] for k in ('idx','kind','id')]+[-o['visible'][ix]]
    if arm=='ColorSide':rank.append(np.where(avail,o['color'],2.).min(1)[ix])
    order=ix[np.lexsort(tuple(rank))]
    first=np.unique(o['id'][order],return_index=True)[1]
    pos=np.sort(order[np.sort(first)[:f.CAP]])
    assert len(np.unique(o['id'][pos]))==len(pos)
    return pos,avail[pos]
def receipt(n,tag,stage):
    p=where(n,tag,stage);m=rec.verify(p)
    v=rk.arr(p/'state.npz')
    assert L.digest(v)==m['digest']
    for arm in ARMS:
        ids=v[arm+'_kept']
        assert len(ids)<=f.CAP and (np.diff(ids)>0).all()
        if stage=='fit':
            pos,side=choose(v,arm)
            assert np.array_equal(v['idx'][pos],ids) and np.array_equal(side,v[arm+'_side'])
    return v
def lock(tag,stage,pin):
    p=reg(tag,stage);rec.match(p/'verified.json',pin)
    q=rec.verify(p)['request']
    assert q['stage']==stage and q['tag']==tag and q['poses']==P.CAMPIN
    for n in rec.DEV:
        h=where(n,tag,stage)
        rec.match(h/'verified.json',q['book'][str(n)])
        r=rec.verify(h)['request']
        assert r['scan']==n and r['stage']==stage and r['tag']==tag and r['previous']==q['previous']
        assert r['commit']==q['commit'] and 'r44_d1ref.py' not in r['code']
    return q
def close(tag,stage,prev,book,extra=()):
    data={};rows=[]
    req=dict(tag=tag,stage=stage,previous=prev,poses=P.CAMPIN,book=data,**W.protocol(__file__,P.__file__,side.__file__,poses.__file__,*extra))
    p=reg(tag,stage)
    for n in rec.DEV:
        d=where(n,tag,stage);q=rec.verify(d);r=q['request']
        assert r['scan']==n and r['source']==book['book'][str(n)]['digest'] and r['commit']==req['commit']
        assert r['previous']==prev and r['stage']==stage and r['tag']==tag
        assert r['cameras']==list(P.PAIRS[stage]) and sorted(map(int,r['observations']))==sorted(P.PAIRS[stage])
        assert 'r44_d1ref.py' not in r['code']
        data[str(n)]=rec.sha(d/'verified.json')
        raw=receipt(n,tag,stage)
        for z in q['rows']:
            assert z['selected']==len(raw[z['arm']+'_kept'])
            rows.append(z)
        if stage=='check':
            first=receipt(n,tag,'fit')
            for a in ARMS:
                assert np.array_equal(raw[a+'_kept'],first[a+'_kept'][raw[a+'_yes']])
    rec.table(p/'summary.csv',rows);rec.seal(p,req,[p/'summary.csv'])
    pin=rec.sha(p/'verified.json');lock(tag,stage,pin)
    print('SHORTPIN44D',stage,pin,flush=True)
@torch.no_grad()
def fit(n,tag,book):
    t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    o,h,z=W.source(n,'tasks1',book)
    idx=np.flatnonzero((h['task']>=0)&h['legal']&(h['kind']!=2)&h['visible'].any(0)).astype('i8')
    k,e,images,proof,_=P.actual(n,'fit','D2a')
    d=where(n,tag,'fit')
    req=dict(scan=n,tag=tag,stage='fit',previous=None,source=o['hash'],cameras=list(P.PAIRS['fit']),poses=P.CAMPIN,
             observations=proof,**W.protocol(__file__,P.__file__,side.__file__,poses.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    cuts=[]
    for j in range(0,len(idx),2048):
        ix=B.move(idx[j:j+2048])
        cuts.append(probe(z[0][ix],z[1][ix],z[3][ix],k,e,images))
    a={v:np.concatenate([c[v] for c in cuts]) for v in cuts[0]}
    assert all(x.shape==(len(idx),2) and np.isfinite(x).all() for x in a.values())
    a.update(idx=idx,id=h['id'][idx],kind=h['kind'][idx],task=h['task'][idx],visible=h['visible'][:,idx].sum(0).astype('i4'))
    rows=[]
    for arm in ARMS:
        pos,valid=choose(a,arm)
        a[arm+'_side']=valid;a[arm+'_kept']=idx[pos]
        rows.append(dict(scan=n,arm=arm,pool=len(idx),inside=int(a['frame'].any(1).sum()),texture=int((a['frame']&(a['texture']>=.02)).any(1).sum()),
            compatible=int((a['frame']&(a['texture']>=.02)&(a['color']<=.16)).any(1).sum()),
            selected=len(pos),tasks=len(np.unique(a['task'][pos])),left=int(valid[:,0].sum()),right=int(valid[:,1].sum()),dual=int(valid.all(1).sum())))
    rk.pack(d/'state.npz',**a);rec.table(d/'counts.csv',rows)
    rec.seal(d,req,[d/'counts.csv',d/'state.npz'],digest=L.digest(a),rows=rows,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    receipt(n,tag,'fit')
    print('SHORTFIT44D',n,rows,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--seal',action='store_true');p.add_argument('--tag',default='side1')
    a=p.parse_args();book=P.controls()
    if a.seal:assert not a.scan;close(a.tag,'fit',None,book)
    else:
        assert a.scan;R.setup()
        for n in a.scan:fit(n,a.tag,book);gc.collect();torch.cuda.empty_cache()
