"""Independent 25-camera R44 score. No reads from unsigned edit directories.
Each view validates the R42 parent, reports physical ID changes, preserves
the original black-background render and has an exact byte-level decoder.
"""
import argparse,time,hashlib
import torch,cv2,numpy as np
from . import r44_submit as book44,r44_effects as E,r44_real as R
from . import r43_score as score43
from .r43_score import (rec,sh,sub,taxonomy,geo,v42,renderer,target,ready,bank34,measure,msha,
    arr,EXAMPLES,predict,small_checks,risk,stratified,save_rgb,read_parent,regions,byte)

def scorepath(tag,n,key):
    assert key.replace('-','').isalnum()
    return R.location(n,tag,'44A-views')/key

def new_view(n,arm,v,k,e,a,ref,im,y,sets,domains,rim,proof,d,ident,static,ids,mask,zone,predict_fn=predict):
    stamp=d/'verified.json'
    if stamp.exists():
        r=rec.verify(d,ident);assert r['view']==v;return r
    torch.cuda.synchronize();st=time.monotonic()
    x=predict_fn(a,k,e)
    torch.cuda.synchronize();secs=time.monotonic()-st
    small_checks(x,ref,static)
    rows=measure(n,arm,v,secs,x['rgb'],x['z'],x['alpha'],im,y,sets)
    c,b=risk(sets,y,ref,x,im,rim,rows)
    if static:
        for q in rows:
            r,=[w for w in proof['metrics'] if w['part']==q['part']]
            for k0 in ('n','pixels','miss','windows','L5','L200'):assert abs(r[k0]-q[k0])<1.e-8,(k0,n,arm,v)
            assert q['H5']==q['H20']==0
    sel=lambda z:arr(z[mask])
    effects=E.transitions(arr(zone%8),sel(y),sel(ref['z']),sel(x['z']),sel(ref['id']),sel(x['id']),
                         ids['uid'],ids['layer'])
    audit=E.reduce(effects)
    effect=[dict(scan=n,arm=arm,camera=v,zone=label,omega=audit['n'],**q) for q,label in zip(effects,geo.ZONES)]
    m,=[q for q in rows if q['part']=='fg']
    assert audit['n']==m['n'] and abs(audit['miss']-m['miss_rate'])<1.e-10
    for name in ('L5','L200','H5','H20'):
        assert abs(audit[name]-m[name])<1.e-6,(n,v,arm,name,audit[name],m[name])
    m.update({f:val for f,val in audit.items() if f not in m})
    by=stratified(n,arm,v,c,b,im,sets,domains)
    keep,digest=save_rgb(d,v,b,c,im)
    h={k0:msha(x[k0]) for k0 in ('rgb','z','alpha','id')}
    rec.put(stamp,dict(request=ident,view=v,metrics=rows,effects=effect,bands=by,files=keep,sha=h,display=digest,
        parent=proof['files']['rgb.png'],mode='direct' if v in EXAMPLES else 'mod256'))
    return rec.read(stamp)

def aggregate(n,arm,d,req,rows,timing):
    assert len(rows)==25 and len(set(r['view'] for r in rows))==25
    assert set(EXAMPLES).issubset({r['view'] for r in rows})
    measures=[u for r in rows for u in r['metrics']]
    bands=[u for r in rows for u in r['bands']]
    out=[]
    for part in ('fg','whole','common'):
        a=[q for q in measures if q['part']==part];assert len(a)==25
        nums=('psnr','ssim','mse','L5','L200','miss_rate','H5','H20','recover20','introduced','repaired','sat','dark')
        rr=dict(scan=n,arm=arm,part=part,**{k:float(np.mean([q[k] for q in a])) for k in nums})
        for side in ('early','late'):rr[side]=float(np.mean([q[side]/q['n'] for q in a]))
        vals=[q['over']/q['contour'] for q in a if q['contour']>0]
        rr.update(over=float(np.mean(vals)) if vals else None,contour_views=len(vals))
        out.append(rr)
    effects=[u for r in rows for u in r['effects']]
    assert len(effects)==150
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
    rec.seal(d,req,names+[d/f"v{r['view']:02d}/verified.json" for r in rows],summary=out,effects=split,**timing)
    rec.verify(d,req)
    print('SCORE44',n,arm,*(round(q['psnr'],7) for q in out),round(out[0]['ssim'],7),
          round(out[0]['L200'],7),round(out[0]['H20'],7),round(split[0]['net5'],8),round(split[0]['L200'],6),split[3].get('net5'),flush=True)


@torch.no_grad()
def score(n,book,keys):
    torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    r=book['request'];tag=r['tag'];sc=book['scenes'][str(n)]
    methods=sc['candidates'];anchor=sub.book_read(r['book'])
    assert anchor['stamp']==r['seal'] and r['key']=='Parent'
    a=anchor['request']['arm'];scene=anchor['scenes'][str(n)]
    keys=keys or r['arms']
    assert keys and len(keys)==len(set(keys)) and set(keys).issubset(methods)
    signals={};images={};history={};dest={};ids={}
    pinned=R.meta(__file__,book44.__file__,E.__file__,score43.__file__,geo.__file__,
                  taxonomy.__file__,v42.__file__,book44.trial.__file__,book44.A.__file__)
    for key in keys:
        d=scorepath(tag,n,key)
        expected=dict(scan=n,arm=key,base=a,tag=tag,lock=book['stamp'],candidate=methods[key]['receipt'],
            parent=scene['base']['field'],examples=list(EXAMPLES),**pinned)
        if (d/'verified.json').exists():
            rec.verify(d,expected);print('REUSE44',n,key,'score',flush=True);continue
        rec.put(d/'request.json',expected);signals[key]=expected;dest[key]=d;history[key]=[]
    if not signals:return
    orig,reference,support=sub.reference(anchor,n)
    base=book44.base(book,n)
    assert R.L.start(orig).fingerprint==base.fingerprint
    for key in signals:
        z=book44.recover(book,n,key,base)
        ids[key]=z.ids;images[key]=R.gpu(z)
        del z
    p,index=read_parent(n,a,scene['base']);root=target(rec.DEV)
    assert ready(rec.DEV)==rec.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,rec.DEV,root)
    assert hh==index['request']['proof'] and len(bank)==25
    g=geo.Zones(n);assert g.hashes==index['request']['source']
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        path=f'v{v:02d}/verified.json';old=rec.read(p/path,index['files'][path])
        assert old['request']==index['request'] and old['view']==v
        ref=predict(reference,k,e)
        for label,h in old['sha'].items():assert msha(ref[label])==h,(n,v,label)
        parent_image=rec.match(p/path.rsplit('/',1)[0]/'rgb.png',old['files']['rgb.png'])
        assert np.array_equal(cv2.imread(str(parent_image))[:,:,::-1],byte(ref['rgb']))
        valid=sets['fg'][0]&(y>0);zone=g.camera(k,e,y.double(),valid)
        areas=v42.add_domain(sets,zone,valid)
        flavors,band=regions(None,y,im,areas,ref,support,zone)
        for key in signals:
            d=dest[key]/f'v{v:02d}'
            info=new_view(n,key,v,k,e,images[key],ref,im,y,areas,flavors,band,old,d,signals[key],
                methods[key].get('depth_static',methods[key]['net']==0),ids[key],valid,zone)
            history[key].append(info)
        if j%5==4:print('EVALUATE44',n,tag,len(signals),j+1,round(time.monotonic()-t,1),torch.cuda.max_memory_allocated(),flush=True)
    for key in signals:
        aggregate(n,key,dest[key],signals[key],history[key],dict(batched_seconds=time.monotonic()-t,
                   count=len(signals),peak=torch.cuda.max_memory_allocated()))

def restore(n,tag,arm,v):
    d=scorepath(tag,n,arm);meta=rec.verify(d)
    q=rec.verify(d/f'v{v:02d}')
    assert q['request']==meta['request'] and q['view']==v
    def get(f):return cv2.imread(str(f),cv2.IMREAD_COLOR)[:,:,::-1]
    if q['mode']=='direct':out=get(d/f'v{v:02d}/rgb.png')
    else:
        f=rec.base(42)/f"results/views42/scan{n}/{meta['request']['base']}/v{v:02d}/rgb.png"
        out=(get(rec.match(f,q['parent']))+get(d/f'v{v:02d}/delta.png')).astype('u1')
    assert hashlib.sha256(out.tobytes()).hexdigest()==q['display']
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('tag','pin'):p.add_argument('--'+k,required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--arms',nargs='+');p.add_argument('--readback',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1)
    b=book44.read(a.tag,a.pin)
    if a.readback:
        for n in a.scan:
            for key in a.arms or b['request']['arms']:
                assert key in b['request']['arms']
                d=scorepath(a.tag,n,key);v=rec.verify(d);assert v['request']['lock']==b['stamp']
                cams=[int(f.split('/')[0][1:]) for f in v['files'] if f.endswith('/verified.json')]
                assert len(set(cams))==len(cams)==25
                for cam in cams:restore(n,a.tag,key,cam)
                print('RESTORED44',n,key,len(cams),flush=True)
    else:
        R.setup();renderer.check_id()
        for n in a.scan:score(n,b,a.arms)
