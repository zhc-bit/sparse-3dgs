"""Read-only 72-view observations of sealed literal extensions. Never load targets.
Every delta reuses the exact unmodified parent bank; deletion is lossless.
"""
import argparse, time, gc
import numpy as np
import torch
from . import r44_rearbook as reg, r44_surfacebank as S, r44_submit as base, r44_scanbank as F
from .r44_backlayer import ind, R, rec, sh, L, rk, aperture
from .r44_rearbook import B
SEALS={"capSmall":"7f5d8ebb79fbead4d7e79a78a2d32a7f964599ca91a07256c6c2041f5412c923","capLarge":"90959289fa58eca77eacbb73317aa509ccf39cf08ca9f1efdc43923fcda8023a","local1":"62eb4f1d9d745afe1461892d7e4812b135dfbf38b4480b650309e3ad5e8b630f","angle1":"e34b275c03c282acd6b33d2bae0d3b93aa23f96fc4ba489e39a60b7cf83f3b85"}
def fields():
    for name,book in [('Low','capSmall'),('Mid','local1'),('High','capLarge')]:
        for key in ('Pivot','Plane','CapLive'):
            yield name+key,('angle1' if name=='Mid' and key=='CapLive' else book),key
def folder(n,tag='replayB1'):
    return R.location(n,tag,'44B-replay')
def parent(n):
    d=S.dest(n,'bankD1');rec.match(d/'verified.json',F.PINS[str(n)][0])
    return d,rec.verify(d)
@torch.no_grad()
def save(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    d=folder(n,tag)
    p,pr=parent(n)
    banks={k:base.read(k,s) for k,s in SEALS.items()}
    X,part,close=ind.parent(n);m=len(X.s.ids['uid'])
    assert m==1016064 and pr['request']['field']==X.s.fingerprint
    dev=aperture.engine(n,tag+'Driver')
    records={};items={};expect={};sources={}
    for arm,book,key in fields():
        b=banks[book];sc=b['scenes'][str(n)];meta=b['request'];cap=meta['cap']
        assert sc['base']==X.s.fingerprint and sc['parent']['parent']==close
        assert sc['parent']['source']==X.req and meta['seal']==ind.ORIGIN and meta['key']=='Parent'
        sub=sc['candidates'][key];assert sub['name']==key and sub['release']=='Local'
        path=B.outdir(n,meta['edit'],cap,key)
        state=reg.load(b,n,key)
        aperture.attach(state,X.obj,part['stable2'],dev)
        items[arm]=state;z=rk.arr(path/'contribution.npz')
        assert np.array_equal(z['row'],sh.numpy(state['row']))
        expect[arm]=z['median_Local']
        assert expect[arm].shape==(72,sub['kept'])
        records[arm]=dict(book=book,key=key,cap=cap,receipt=sub['receipt'],identity=sub['identity'])
        assert sources.setdefault(cap,sub['request'])==sub['request']
    q=dict(scan=n,tag=tag,sets=SEALS,banks=F.PINS[str(n)][0],m=m,field=X.s.fingerprint,
           records=records,order=list(items),**B.meta(__file__,reg.__file__,base.__file__,S.__file__,F.__file__))
    if (d/'verified.json').exists():rec.verify(d,q);return
    rec.put(d/'request.json',q)
    rows=[];files=[]
    for j,v in enumerate(X.virtual):
        ref=rk.arr(p/f'f{j+12:02d}.npz')
        assert np.array_equal(ref['K'],v.k) and np.array_equal(ref['E'],v.e)
        cam,G=R.forward(X.obj,v);fixed=R.render(X.obj,v)
        assert all(np.array_equal(sh.numpy(fixed[k]),ref[k]) for k in ('id','z'))
        out={};was=ref['id']>=0
        for arm,a in items.items():
            u=B.weights(a,v,('Local',))['Local']
            pred=B.render(v,cam,B.combine(G,a,u))
            change=(pred['id']!=fixed['id'])|(pred['z']!=fixed['z'])
            new=pred['id']>=m;valid=pred['id']>=0
            hits=torch.bincount((pred['id'][new]-m).long(),minlength=len(a['row']))
            assert np.array_equal(sh.numpy(hits),expect[arm][j]),(n,j,arm)
            px=sh.numpy(torch.where(change.flatten())[0]).astype('i4')
            out[arm+'_p']=px
            h={}
            for k,t in (('z','_z'),('id','_i')):
                out[arm+t]=sh.numpy(pred[k][change])
                h[k]=ref[k].copy();h[k].flat[px]=out[arm+t]
                assert np.array_equal(h[k],sh.numpy(pred[k]))
            rows.append(dict(scan=n,arm=arm,view=v.key,order=j,change=len(px),added=int(new.sum()),
                 new_void=int((~was&(h['id']>=m)).sum()),old_void=int((~was&(h['id']>=0)&(h['id']<m)).sum()),
                 lost=int((was&(h['id']<0)).sum()),signature=L.digest(h)))
        files.append(S.store_view(d,j+12,out))
        if j%12==11:print('REPLAYB',n,j+1,round(time.monotonic()-start,2),flush=True)
    rec.table(d/'views.csv',rows)
    rec.seal(d,q,files+[d/'request.json',d/'views.csv'],seconds=time.monotonic()-start,
       peak=torch.cuda.max_memory_allocated(),size=sum(f.stat().st_size for f in files))
    doc=rec.verify(d,q)
    print('BANKB44',n,len(rows),rec.sha(d/'verified.json'),doc['size'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='replayB1')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=rec.DEV)
    a=p.parse_args();R.setup()
    for n in a.scan:save(n,a.tag);gc.collect();torch.cuda.empty_cache()
