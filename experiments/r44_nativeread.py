"""Independent 21-camera readout of R44D controls and both extra-view interventions.
No camera used for a donor or a veto contributes to any readout or its denominator.
"""
import argparse,time,gc
import cv2,torch,numpy as np
from . import r44_writecheck as W,r44_rearscore as V,r44_assess as A
from .r44_assess import (scorepath,E,score43,rec,sh,sub,taxonomy,geo,v42,renderer,target,ready,
    bank34,EXAMPLES,predict,read_parent,regions,byte,msha,arr,R)
from .r44_writecheck import B,ind,L,rk,task
PINS={'control1':'d416287e71c09d29181b420effb16c03124970cbf3850e1c3453e3b6005c420c','confirmed1':'8a4355c4efe92a9cc6c3e26ad7aad99cb3569560809e14cb7a80b7a0bf45ff27'}
COMMON=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,45)
assert len(COMMON)==21 and set(COMMON).isdisjoint((22,25,28,42,43,46,47))
def all_locks(pins):
    books={}
    for tag,pin in pins.items():
        reg=W.root(tag);rec.match(reg/'verified.json',pin)
        doc=rec.verify(reg)['request'];assert tag==doc['tag']
        for n in rec.DEV:
            deletes=set()
            for a in doc['arms']:
                q=W.dest(n,a,tag);r=doc['sets'][f'{n}-{a}']
                rec.match(q/'verified.json',r)
                item=rec.verify(q);req=item['request']
                assert req['key']==a and req['scan']==n and req['tag']==tag
                assert req['pin']==doc['pin'] and req['commit']==doc['revision']
                assert item['summary']['valid'] and item['summary']['source_all_z']==0
                assert item['summary']['source_gained']==item['summary']['source_lost']==0
                assert len(item['delete'])==84
                deletes.add(tuple(item['delete']))
            assert len(deletes)==1
        books[tag]=doc
    return books
def read_layers(n,packs,out):
    ctx=W.common(n,out+'read')
    X,stable,pin,_,dev=ctx
    books=W.original();items={};hashes={};deletes=set()
    for tag,b in packs.items():
        for key in b['arms']:
            assert key not in items
            d=W.dest(n,key,tag)
            g=rec.verify(d);r=g['request'];src=r['input']
            o,h,z=W.source(n,src,books[src])
            assert r['actions']==o['hash'] and r['parent']==pin
            a,digest=W.restore(d,'layer.npz',X,stable,dev,h,z)
            assert digest==g['identity'] and len(a['ix'])==g['summary']['live']
            deletes.add(tuple(g['delete']))
            ids=B.table(len(X.s.ids['uid']),sh.numpy(a['row'])).ids
            ll=sh.numpy(a['ix'])
            tasks=h['task'][ll].copy()
            assert (tasks>=0).all()
            info=(X.obj,a,'CapLive','Local')
            items[key]=(info,ids,tasks,ll)
            hashes[key]=b['sets'][f'{n}-{key}']
            del z,h
    assert len(deletes)==1
    return X,items,hashes

def events(d,key,v,k,e,ref,render,mask,zone,y,tasks,ix,parent):
    newer=render['id'].long()-parent
    # Keep all altered medians including rays outside the published foreground mask.
    flag=(render['z']!=ref['z'])|(render['id']!=ref['id'])
    new=newer>=0
    assert not (new&~flag).any()
    idx=flag.flatten().nonzero().view(-1);who=arr(newer[flag])
    gt=arr(y[flag]);b=arr(ref['z'][flag]);c=arr(render['z'][flag])
    mapping=np.full(len(who),-1,'i4');rows=mapping.copy();live=who>=0
    mapping[live]=tasks[who[live]];rows[live]=ix[who[live]]
    codes=torch.full_like(mask,-1,dtype=torch.int8);codes[mask]=(zone%8).to(torch.int8)
    selected=arr(codes[flag])
    data=dict(pixel=arr(idx).astype('i4'),z_ref=b,z_trial=c,measured=gt,zone=selected,task=mapping,action=rows,
              previous=arr(ref['id'][flag]).astype('i4'),now=arr(render['id'][flag]).astype('i4'),
              K=np.asarray(k),E=np.asarray(e),camera=np.array([v]),width=np.array([1600]))
    if not len(tasks):assert not len(idx) and torch.equal(render['rgb'],ref['rgb'])
    if (d/'events.npz').exists():assert L.digest(rk.arr(d/'events.npz'))==L.digest(data)
    else:rk.pack(d/'events.npz',**data)
    return int(len(idx))
def aggregate(n,arm,d,req,rows,timing):
    assert len(rows)==21 and len(set(r['view'] for r in rows))==21
    assert sorted(r["view"] for r in rows)==list(COMMON)
    measures=[u for r in rows for u in r['metrics']]
    bands=[u for r in rows for u in r['bands']]
    out=[]
    for part in ('fg','whole','common'):
        a=[q for q in measures if q['part']==part];assert len(a)==21
        nums=('psnr','ssim','mse','L5','L200','miss_rate','H5','H20','recover20','introduced','repaired','sat','dark')
        rr=dict(scan=n,arm=arm,part=part,**{k:float(np.mean([q[k] for q in a])) for k in nums})
        for side in ('early','late'):rr[side]=float(np.mean([q[side]/q['n'] for q in a]))
        vals=[q['over']/q['contour'] for q in a if q['contour']>0]
        rr.update(over=float(np.mean(vals)) if vals else None,contour_views=len(vals))
        out.append(rr)
    effects=[u for r in rows for u in r['effects']]
    assert len(effects)==126
    split=[]
    for label in ['all',*geo.ZONES,'common']:
        values=[]
        for item in rows:
            sel=[q for q in item['effects'] if label=='all' or q['zone']==label or
                 (label=='common' and q['zone'] in ('single','multi'))]
            z=E.reduce(sel)
            if z['n']:values.append(z)
        means={}
        for j in (values[0] if values else {}):
            entries=[p[j] for p in values if p[j] is not None]
            means[j]=float(np.mean(entries)) if entries else None
        split.append(dict(scan=n,arm=arm,zone=label,views=len(values),**means))
    assert abs(split[0]['L200']-out[0]['L200'])<1.e-6
    names=[]
    for title,data in [('effects',effects),('zones',split),('metrics',measures),('bins',bands),('summary',out),
            ('sha',[dict(view=q['view'],**q['sha'],display=q['display']) for q in rows])]:
        f=d/(title+'.csv');rec.table(f,data);names.append(f)
    rec.seal(d,req,names+[d/f"v{r['view']:02d}/events.npz" for r in rows]+[d/f"v{r['view']:02d}/verified.json" for r in rows],summary=out,effects=split,**timing)
    rec.verify(d,req)
    print('NATIVE44D',n,arm,*(round(q['psnr'],7) for q in out),round(out[0]['ssim'],7),
          round(out[0]['L200'],7),round(out[0]['H20'],7),round(split[0]['net5'],8),round(split[0]['L200'],6),split[3].get('net5'),flush=True)


@torch.no_grad()
def score(n,packs,args):
    torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    out=args.tag
    X,items,hashes=read_layers(n,packs,out)
    keys=list(items)
    anchor=sub.book_read('anchor')
    assert anchor['stamp']==ind.ORIGIN and anchor['request']['arm']=='K'
    scene=anchor['scenes'][str(n)]
    p,index=read_parent(n,'K',scene['base'])
    deps=W.protocol(__file__,V.__file__,A.__file__,E.__file__,score43.__file__,geo.__file__,taxonomy.__file__,v42.__file__)
    signals={};log={};sizes={}
    for key in keys:
        d=scorepath(out,n,key)
        ident=dict(scan=n,arm=key,base='K',tag=out,locks={k:packs[k]['sets'] for k in packs},
             candidate=hashes[key],parent=scene['base']['field'],examples=[1,29],cameras=list(COMMON),**deps)
        if (d/'verified.json').exists():
            rec.verify(d,ident);continue
        rec.put(d/'request.json',ident);signals[key]=ident;log[key]=[];sizes[key]=0
    if not signals:return
    original,reference,support=sub.reference(anchor,n)
    assert L.start(original).fingerprint==X.s.fingerprint
    root=target(rec.DEV)
    assert ready(rec.DEV)==rec.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,rec.DEV,root)
    assert hh==index['request']['proof'] and len(bank)==25
    bank=[row for row in bank if row[0] in COMMON]
    assert tuple(sorted(v[0] for v in bank))==COMMON
    g=geo.Zones(n);assert g.hashes==index['request']['source']
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        fn=f'v{v:02d}/verified.json';old=rec.read(p/fn,index['files'][fn])
        assert old['request']==index['request'] and old['view']==v
        ref=predict(reference,k,e)
        for label,s in old['sha'].items():assert msha(ref[label])==s
        mask=sets['fg'][0]&(y>0)
        zone=g.camera(k,e,y.double(),mask);areas=v42.add_domain(sets,zone,mask)
        flavors,band=regions(None,y,im,areas,ref,support,zone)
        for key,ident in signals.items():
            d=scorepath(out,n,key)/f'v{v:02d}'
            live,ids,tasks,ix=items[key]
            if not (d/'verified.json').exists():
                pred=V.live(live,k,e)
                count=events(d,key,v,k,e,ref,pred,mask,zone,y,tasks,ix,len(X.s.ids['uid']))
                # The exact render is shared with the independent metric and image writer.
                rep=A.new_view(n,key,v,k,e,live,ref,im,y,areas,flavors,band,old,d,ident,
                        not len(ix),ids,mask,zone,predict_fn=lambda *_:pred)
                del pred
            else:
                rep=rec.verify(d,ident);count=len(rk.arr(d/'events.npz')['pixel'])
            assert rep['view']==v and (d/'events.npz').exists()
            log[key].append(rep);sizes[key]+=count
        if (j+1)%3==0:print('READ44D',n,j+1,len(signals),round(time.monotonic()-t,2),torch.cuda.max_memory_allocated(),flush=True)
    for key,ident in signals.items():
        aggregate(n,key,scorepath(out,n,key),ident,log[key],dict(batched_seconds=time.monotonic()-t,
            changed=sizes[key],count=len(signals),peak=torch.cuda.max_memory_allocated()))
    for key in signals:
        for v in COMMON:
            a=A.restore(n,out,key,v)
            assert a.shape==(1200,1600,3)
    print('READBACK44D',n,len(signals)*21,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='nativeD1')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=rec.DEV)
    a=p.parse_args();cv2.setNumThreads(1);R.setup();renderer.check_id()
    packs=all_locks(PINS)
    for n in a.scan:score(n,packs,a);gc.collect();torch.cuda.empty_cache()
