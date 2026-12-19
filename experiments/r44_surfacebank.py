"""Fixed all-layer camera bank from locked layers; no scoring data.
A virtual ray event stores an actual surface intersection, including old re-exposures.
"""
import argparse,gc,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from . import r44_nativeread as N
from .r44_nativeread import W,R,B,rec,sh,L,rk

def dest(n,tag='bankD1'):
    return R.location(n,tag,'44C-surface')

def store_view(d,j,store):
    path=d/f'f{j:02d}.npz'
    rk.pack(path,**store)
    assert L.digest(store)==L.digest(rk.arr(path))
    return path

def replay(n,tag,packs):
    d=dest(n,tag)
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    X,items,pins=N.read_layers(n,packs,tag)
    m=len(X.s.ids['uid']);assert m==1016064
    req=dict(scan=n,tag=tag,field=X.s.fingerprint,m=m,sets=pins,order=list(items),**W.protocol(__file__,N.__file__))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSEBANK',n,flush=True);return
    rec.put(d/'request.json',req)
    targets={};meta={};files=[];row=[];hashes=set()
    for src,book in packs.items():
        for a in book['arms']:
            p=W.dest(n,a,src)
            v=rec.verify(p)
            hashes.add(tuple(v['delete']))
            info,ids,tasks,ix=items[a]
            e=rk.arr(p/'credits.npz')
            assert np.array_equal(e['uid'],sh.numpy(info[1]['row']))
            targets[a]=e['median_Local']
            meta[a+'_task']=tasks.astype('i4');meta[a+'_action']=ix.astype('i4')
            assert targets[a].shape==(72,len(ix))
    assert len(hashes)==1
    base,=hashes
    rk.pack(d/'lookup.npz',**meta)
    assert L.digest(rk.arr(d/'lookup.npz'))==L.digest(meta)
    with ThreadPoolExecutor(max_workers=2) as pool:
        todo=[]
        for j,v in enumerate(X.actual+X.virtual):
            if len(todo)>3:files.append(todo.pop(0).result())
            ref=R.render(X.obj,v)
            sig=L.digest(R.cpu(ref));assert sig==base[j]
            assert ref['z'].shape==(v.height,v.width)
            out=dict(K=v.k,E=v.e,z=sh.numpy(ref['z']),id=sh.numpy(ref['id']))
            hv=int((ref['id']>=0).sum())
            cam,G=R.forward(X.obj,v)
            if j<12:
                assert v.role=='source'
                row.append(dict(view=v.key,frame=j,role=v.role,arm='K',hits=hv,change=0,appended=0,
                        old_shift=0,void_new=0,void_old=0,lost=0,base=sig,result=sig))
            else:
                for key,(info,ids,tasks,ix) in items.items():
                    a=info[1];u=B.weights(a,v,('Local',))['Local']
                    pred=B.render(v,cam,B.combine(G,a,u))
                    change=(ref['id']!=pred['id'])|(ref['z']!=pred['z'])
                    new=pred['id']>=m
                    count=torch.bincount((pred['id'][new]-m).long(),minlength=len(ix))
                    assert np.array_equal(sh.numpy(count),targets[key][j-12])
                    assert not (new&~change).any()
                    valid=pred['id']>=0;was=ref['id']>=0
                    px=sh.numpy(torch.where(change.flatten())[0]).astype('i4')
                    out[key+'_p']=px
                    out[key+'_z']=sh.numpy(pred['z'][change])
                    out[key+'_i']=sh.numpy(pred['id'][change])
                    pair=dict(z=sh.numpy(pred['z']),id=sh.numpy(pred['id']))
                    destsha=L.digest(pair)
                    orig={k:out[k].copy() for k in ('z','id')}
                    for k,t in zip(('z','id'),('_z','_i')):orig[k].flat[px]=out[key+t]
                    assert L.digest(orig)==destsha
                    if key=='Null':assert not len(px) and L.digest(R.cpu(pred))==sig
                    row.append(dict(view=v.key,frame=j,role=v.role,arm=key,hits=int(valid.sum()),change=len(px),
                        appended=int(new.sum()),old_shift=int((change&~new&valid&was).sum()),
                        void_new=int((~was&new).sum()),void_old=int((~was&~new&valid).sum()),
                        lost=int((was&~valid).sum()),base=sig,result=destsha))
                    del pred
            todo.append(pool.submit(store_view,d,j,out))
            if (j+1)%12==0:print('BANK44C',n,j+1,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated(),flush=True)
        files.extend(t.result() for t in todo)
    assert len(files)==84 and len(row)==12+72*len(items)
    sums=[]
    for a in items:
        r=[p for p in row if p['arm']==a]
        s={k:sum(t[k] for t in r) for k in ('hits','change','appended','old_shift','void_new','void_old','lost')}
        assert s['appended']==int(targets[a].sum())
        sums.append(dict(scan=n,arm=a,views=len(r),**s))
    rec.table(d/'views.csv',row);rec.table(d/'summary.csv',sums)
    rec.seal(d,req,files+[d/z for z in ['request.json','summary.csv','views.csv','lookup.npz']],summary=sums,
        seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),bytes=sum(f.stat().st_size for f in files))
    q=rec.verify(d,req)
    print('SEALBANK44C',n,rec.sha(d/'verified.json'),round(q['seconds'],2),q['bytes'],q['peak'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True);p.add_argument('--tag',default='bankD1')
    a=p.parse_args();R.setup();packs=N.all_locks(N.PINS)
    with torch.no_grad():
        for n in a.scan:replay(n,a.tag,packs);gc.collect();torch.cuda.empty_cache()
