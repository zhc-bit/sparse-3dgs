"""Independent held-out measurement on sealed, optically released layers.
Every K source median must be byte-identical, so the common three-camera mesh
is linked by digest. No view from this process can affect layer construction.
"""
import numpy as np,torch,cv2,time,argparse
from . import r44_rearbook as reg, r44_backlayer as B, r44_assess as A
from .r44_assess import (scorepath,book44,E,score43,rec,sh,sub,taxonomy,geo,v42,renderer,target,ready,
  bank34,EXAMPLES,predict,read_parent,regions,byte,msha,arr,R)
def live(t,k,e):
    obj,a,name,policy=t
    v=R.P.View('score',k,e,1200,1600,'readout',-1)
    cam,G=R.forward(obj,v)
    u=B.weights(a,v,B.modes(name))[policy]
    return B.render(v,cam,B.combine(G,a,u))
def link(n,book,key,z,base,a,info):
    path,q,source,K,C,Z=R.eq.state(n,'K')
    s=book['scenes'][str(n)]
    assert s['parent']['source']['parent']==source
    assert s['mesh']==q['mesh']['sha'] and s['median']==source['median']
    for i,(k,e,ref) in enumerate(zip(K,C,Z)):
        v=R.P.View('work',k,e,504,672,'source',rec.INPUTS[i])
        cam,G=R.forward(base,v);u=B.weights(z,v,B.modes(info['name']))[info['release']]
        o=B.render(v,cam,B.combine(G,z,u))
        assert sh.numpy(o['z']).tobytes()==ref.tobytes()
    assert B.L.digest(B.payload(z))==info['identity']
    return s['mesh']
@torch.no_grad()
def score(n,book,keys):
    torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    r=book['request'];tag=r['tag'];sc=book['scenes'][str(n)]
    assert r['names'] and r['book']=='anchor' and r['seal']==reg.ind.ORIGIN
    methods=sc['candidates'];anchor=sub.book_read(r['book'])
    assert anchor['stamp']==r['seal'] and r['key']=='Parent'
    a=anchor['request']['arm'];scene=anchor['scenes'][str(n)]
    keys=keys or r['arms']
    assert keys and len(keys)==len(set(keys)) and set(keys).issubset(methods)
    signals={};images={};history={};dest={};ids={}
    pinned=B.meta(__file__,reg.__file__,A.__file__,book44.__file__,E.__file__,score43.__file__,geo.__file__,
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
    obj=R.gpu(base);cache={}
    for key in signals:
        info=methods[key]
        name=info['name']
        if name not in cache:cache[name]=reg.load(book,n,key)
        z=cache[name]
        if z.get('law')=='CapLive':
            _,state,part=R.load_saved(R.location(n,'run1'))
            assert state.fingerprint==base.fingerprint
            B.aperture.attach(z,obj,part['stable2'],B.aperture.engine(n,tag+'Read'))
        grid=link(n,book,key,z,obj,a,info)
        ids[key]=B.table(len(base.ids['uid']),sh.numpy(z['row'])).ids
        images[key]=(obj,z,name,info['release'])
        print('GRID_REUSE44',n,key,grid,len(z['row']),flush=True)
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
            info=A.new_view(n,key,v,k,e,images[key],ref,im,y,areas,flavors,band,old,d,signals[key],
                methods[key]['kept']==0,ids[key],valid,zone,predict_fn=live)
            history[key].append(info)
        if j%5==4:print('EVALUATE44',n,tag,len(signals),j+1,round(time.monotonic()-t,1),torch.cuda.max_memory_allocated(),flush=True)
    for key in signals:
        A.aggregate(n,key,dest[key],signals[key],history[key],dict(batched_seconds=time.monotonic()-t,
                   count=len(signals),peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('tag','pin'):p.add_argument('--'+k,required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--arms',nargs='+');p.add_argument('--readback',action='store_true')
    a=p.parse_args();cv2.setNumThreads(1)
    b=book44.read(a.tag,a.pin);assert b['request']['names']
    if a.readback:
        for n in a.scan:
            for key in a.arms or b['request']['arms']:
                assert key in b['request']['arms']
                d=scorepath(a.tag,n,key);v=rec.verify(d);assert v['request']['lock']==b['stamp']
                cams=[int(f.split('/')[0][1:]) for f in v['files'] if f.endswith('/verified.json')]
                assert len(set(cams))==len(cams)==25
                for cam in cams:A.restore(n,a.tag,key,cam)
                print('RESTORED44',n,key,len(cams),flush=True)
    else:
        R.setup();renderer.check_id()
        for n in a.scan:score(n,b,a.arms)
