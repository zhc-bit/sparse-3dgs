"""R43D isolated scoring. The four-scene book is consumed read-only.
All comparisons keep R42's foreground, SSIM windows and camera weights.
RGB residual PNGs use modulo 256 with respect to the verified R42 parent.
"""
from pathlib import Path
from collections import defaultdict
import time,sys,argparse,hashlib,math,os
import torch,cv2,numpy as np
from . import r43_record as rec,r43_points as sh,r43_submit as sub,r43_error as taxonomy
from . import r42_geo as geo,r42_views as v42,r42_serve as renderer
from .r34_fov import target,ready,bank34,measure,msha
from .r33_eval import depths
from .r32_motion import precise,T,arr
EXAMPLES=(1,29,47)
def png(p,x):
    ok,b=cv2.imencode('.png',np.ascontiguousarray(x),[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert ok and np.array_equal(cv2.imdecode(b,cv2.IMREAD_UNCHANGED),x)
    with rec.produce(p) as f:f.write(b.tobytes())
    return rec.sha(p)
def byte(x):return arr((x.clamp(0.,1.)*255.).round().byte())
def save_rgb(d,v,parent,actual,truth,delta=True):
    rgb=byte(actual);base=byte(parent)
    out={};BGR=lambda x:x[...,::-1]
    if v in EXAMPLES or not delta:
        out['rgb.png']=png(d/'rgb.png',BGR(rgb))
        out['absolute.png']=png(d/'absolute.png',BGR(byte(abs(actual-truth))))
        out['change.png']=png(d/'change.png',BGR(byte(abs(actual-parent))))
    else:
        payload=(rgb-base).astype('u1')
        assert np.array_equal((base+payload).astype('u1'),rgb)
        out['delta.png']=png(d/'delta.png',BGR(payload))
    return out,hashlib.sha256(rgb.tobytes()).hexdigest()

def by_class(code,names,counts):
    # CPU deterministic reduction of integer labels and float64 SSE.
    assert code.min()>=0 and code.max()<len(names)
    values={k:np.bincount(code,weights=v,minlength=len(names)) for k,v in counts.items()}
    n=np.bincount(code,minlength=len(names))
    return [dict(label=name,pixels=int(n[i]),**{k:float(v[i]) for k,v in values.items()}) for i,name in enumerate(names)]
def regions(info,y,im,sets,ref,obs,zone):
    fg=arr(sets['fg'][0]);sel=fg&arr(y>0)
    label=taxonomy.taxonomy(arr(ref['z']),arr(ref['alpha']),arr(y))
    identity=arr(ref['id'])[fg].astype('i8')
    code=np.full(fg.shape,len(geo.ZONES),dtype='u1')
    code[sel]=arr(zone%8).astype('u1')
    flavors=dict(depth=(label[fg],taxonomy.LABELS),
        visibility=(code[fg],(*geo.ZONES,'no_z')))
    for k in ('ridge1','numeric1','ridge2','ridge3','sources'):
        t=np.full(len(identity),-1,dtype='i4');z=identity>=0
        t[z]=obs[k][identity[z]]
        flavors[k]=(t+1,('miss','0','1','2','3') if k=='sources' else ('miss','0','1','2'))
    masks=taxonomy.strata(arr(im),fg)
    flavors['intensity']=(masks['mid'][fg].astype('u1')+2*masks['high'][fg].astype('u1'),('low','mid','high'))
    flavors['white']=(masks['white'][fg].astype('u1'),('no','yes'))
    flavors['edge']=(masks['contour'][fg].astype('u1'),('inside','edge'))
    return flavors,T(masks['contour'],torch.bool)

def stratified(n,arm,v,rgb,reference,truth,sets,domains):
    fg=sets['fg'][0]
    f=truth[fg];a=rgb[fg];b=reference[fg]
    e=(a-f).square().mean(-1);old=(b-f).square().mean(-1)
    stats=dict(sse=e,parent=old,delta=e-old,
        over=(a-f).mean(-1)>=30./255.,sat=a.amax(1)>=254./255.,
        hurt=(old<=(20./255.)**2)&(e>(60./255.)**2),repair=(e<=(20./255.)**2)&(old>(60./255.)**2))
    weights={k:arr(u).astype('f8') for k,u in stats.items()}
    out=[]
    for family,(code,names) in domains.items():
        rows=by_class(code,names,weights)
        assert sum(row['pixels'] for row in rows)==len(e)
        assert math.isclose(sum(r['sse'] for r in rows),float(e.double().sum()),abs_tol=1e-6,rel_tol=1e-9)
        for r in rows:out.append(dict(scan=n,arm=arm,camera=v,family=family,**r))
    return out

def predict(a,k,e):
    return renderer.capture(lambda:sh.rays(a,k,e,1200,1600),1200,1600,len(a['xyz']))
def small_checks(x,ref,expected):
    if expected:
        for k in ('alpha','z','id'):
            assert torch.equal(x[k],ref[k]),('geometry drift',k)
    assert torch.isfinite(x['rgb']).all()
    assert torch.equal((x['z']>.01)&(x['alpha']>=.5),x['id']>=0)
def risk(sets,y,ref,x,im,rim,rows):
    c=x['rgb'].clamp(0,1);b=ref['rgb'].clamp(0,1)
    delta=(c-im).square().mean(-1);old=(b-im).square().mean(-1)
    harm=(old<=(20./255.)**2)&(delta>(60./255.)**2)
    fix=(delta<=(20./255.)**2)&(old>(60./255.)**2)
    high=(c-im).mean(-1)>=30./255.
    clip=c.amax(-1)>=254./255.
    a=abs(depths(x['z'])-y.double());o=abs(depths(ref['z'])-y.double())
    for r in rows:
        m=sets[r['part']][0];valid=m&(y>0);nn=int(valid.sum())
        assert nn==r['n'] and nn>0
        p=r['pixels'];rim_here=m&rim
        r.update(miss_rate=r['miss']/nn,H20=int((valid&(o<=20)&(a>20)).sum())/nn,
            H5=int((valid&(o<=5)&(a>5)).sum())/nn,recover20=int((valid&(o>20)&(a<=20)).sum())/nn,
            sat=int((m&clip).sum())/p,introduced=int((m&harm).sum())/p,repaired=int((m&fix).sum())/p,
            contour=int(rim_here.sum()),over=int((high&rim_here).sum()),
            dark=int((m&(im.mean(-1)>=60./255.)&(c.amax(-1)<=8./255.)).sum())/p)
    return c,b

def read_parent(n,ap,selection):
    p=rec.base(42)/f'results/views42/scan{n}'/ap
    index=rec.read(p/'verified.json')
    assert index['request']['model']==selection['field'] and index['views']==25
    return p,index
def new_view(n,arm,v,k,e,a,ref,im,y,sets,domains,rim,proof,d,ident,static):
    stamp=d/'verified.json'
    if stamp.exists():
        r=rec.verify(d,ident);assert r['view']==v;return r
    torch.cuda.synchronize();st=time.monotonic()
    x=predict(a,k,e)
    torch.cuda.synchronize();secs=time.monotonic()-st
    small_checks(x,ref,static)
    rows=measure(n,arm,v,secs,x['rgb'],x['z'],x['alpha'],im,y,sets)
    c,b=risk(sets,y,ref,x,im,rim,rows)
    if static:
        for q in rows:
            r,=[w for w in proof['metrics'] if w['part']==q['part']]
            for k0 in ('n','pixels','miss','windows','L5','L200'):assert abs(r[k0]-q[k0])<1.e-8,(k0,n,arm,v)
            assert q['H5']==q['H20']==0
    by=stratified(n,arm,v,c,b,im,sets,domains)
    keep,digest=save_rgb(d,v,b,c,im)
    h={k0:msha(x[k0]) for k0 in ('rgb','z','alpha','id')}
    rec.put(stamp,dict(request=ident,view=v,metrics=rows,bands=by,files=keep,sha=h,display=digest,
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
    names=[]
    for title,data in [('metrics',measures),('bins',bands),('summary',out),
            ('sha',[dict(view=q['view'],**q['sha'],display=q['display']) for q in rows])]:
        f=d/(title+'.csv');rec.table(f,data);names.append(f)
    rec.seal(d,req,names+[d/f"v{r['view']:02d}/verified.json" for r in rows],summary=out,**timing)
    rec.verify(d,req)
    print('SCORE43',n,arm,*(round(q['psnr'],7) for q in out),round(out[0]['ssim'],7),
          round(out[0]['L200'],7),round(out[0]['H20'],7),flush=True)

def scorepath(tag,n,key):
    return rec.path('43D-'+tag,n,key)
@torch.no_grad()
def score(n,book,keys):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    a=book['request']['arm'];tag=book['request']['tag'];scene=book['scenes'][str(n)]
    methods=scene['candidates']
    if not keys:keys=list(methods)
    assert keys and len(keys)==len(set(keys)) and set(keys).issubset(methods)
    signals={};images={};history={};dest={}
    pinned=rec.metadata(__file__,sub.__file__,sh.__file__,geo.__file__,taxonomy.__file__,v42.__file__,renderer.__file__)
    for key in keys:
        d=scorepath(tag,n,key)
        expected=dict(scan=n,arm=key,base=a,tag=tag,lock=book['stamp'],candidate=methods[key]['receipt'],
            parent=scene['base']['field'],examples=list(EXAMPLES),**pinned)
        if (d/'verified.json').exists():
            rec.verify(d,expected);print('REUSE43',n,key,'score',flush=True);continue
        rec.put(d/'request.json',expected);signals[key]=expected;dest[key]=d;history[key]=[]
    if not signals:return
    orig,reference,support=sub.reference(book,n)
    for key in signals:images[key]=sub.candidate(methods[key],orig,support)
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
                methods[key]['mode']!='full')
            history[key].append(info)
        if j%5==4:print('EVALUATE43',n,tag,len(signals),j+1,round(time.monotonic()-t,1),torch.cuda.max_memory_allocated(),flush=True)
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
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--arms',nargs='+');p.add_argument('--readback',action='store_true')
    args=p.parse_args();book=sub.book_read(args.tag)
    if args.readback:
        cv2.setNumThreads(1)
        for n in args.scan:
            for key in args.arms or list(book['scenes'][str(n)]['candidates']):
                for cam in rec.read(scorepath(args.tag,n,key)/'verified.json')['files']:
                    if cam.endswith('/verified.json'):restore(n,args.tag,key,int(cam.split('/')[0][1:]))
                print('RESTORED43',n,key,flush=True)
    else:
        precise();renderer.check_id()
        for n in args.scan:score(n,book,args.arms)
