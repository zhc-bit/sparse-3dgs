"""Frozen native and 72-view B readout for comparison on 21 genuinely unused views."""
from unittest.mock import patch
import argparse,gc,time
import numpy as np,torch
from . import r44_breplay as J,r44_associate as A,r44_pairgate as P
from .r44_breplay import F,B,ind,R,rec,sh,L,rk,aperture,base,reg
from .r44_scanbank import N
SETS={'Low':'capSmall','Mid':'angle1','Shared':'shared1'}
LOCKS={**{k:J.SEALS[k] for k in ('capSmall','angle1')},'shared1':'4878a647a14fa180d3cb5df6bfe2b36344ee4a130bb1929ac000035e0a8696b2'}
def path(n,tag):return R.location(n,tag,'44B-native-pairs')
def virtual(n,tag):
    def fields():
        for name,b in SETS.items():yield name,b,'CapLive'
    with patch.object(J,'SEALS',LOCKS),patch.object(J,'fields',fields):
        J.save(n,tag)
    d=J.folder(n,tag);q=rec.verify(d)
    assert q['request']['sets']==LOCKS and list(SETS)==q['request']['order']
    a,v=J.parent(n);pins=[rec.sha(i/'verified.json') for i in (a,d)]
    gt,old,w=A.inputs(n)
    def loadbooks(i):
        assert i==n
        return [(a,v),(d,q)]
    def load_view(books,j):
        f=rk.arr(a/f'f{j:02d}.npz')
        if j>=12:f.update(rk.arr(d/f'f{j:02d}.npz'))
        return f
    meta=R.meta
    def mark(*e):return meta(__file__,J.__file__,*e)
    with patch.object(F,'PINS',{str(n):pins}),patch.object(F,'banks',loadbooks),patch.object(F,'names',lambda b:['Null',*SETS]),patch.object(F,'load_view',load_view),patch.object(R,'meta',mark):
        F.measure(n,tag)
    root=F.area_dir(n,tag);doc=rec.verify(root)
    m=rk.arr(root/'membership.npz');assert L.digest(m)==doc['digest']
    for k in ('source_K','virtual_K','Null_5','Null_1','zone','stlIndex'):
        assert np.array_equal(m[k],old[k]),(k,n)
    print('VIRTUAL_B',n,rec.sha(root/'verified.json'),flush=True)
def native(n,tag):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    X,part,pin=ind.parent(n)
    origin,h,_=P.W.source(n,'tasks1',P.controls())
    assert origin['request']['parent']==pin and origin['request']['source']==X.req
    centres=h['x'][h['centres']].astype('f8')
    assert centres.shape==(24,3)
    main=N.sub.book_read('anchor');scene=main['scenes'][str(n)]
    p,index=N.read_parent(n,'K',scene['base']);assert main['stamp']==ind.ORIGIN
    req=dict(scan=n,tag=tag,books=LOCKS,parent=pin,source=X.req,tasks=origin['hash'],field=X.s.fingerprint,
        cameras=list(N.COMMON),**R.meta(__file__,F.__file__,J.__file__,P.__file__,reg.__file__,B.__file__,N.__file__,N.V.__file__))
    d=path(n,tag)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    original,reference,_=N.sub.reference(main,n)
    assert L.start(original).fingerprint==X.s.fingerprint
    dev=aperture.engine(n,tag+'Pair')
    arms={};files=[d/'request.json'];rows=[]
    for arm,sub in SETS.items():
        b=base.read(sub,LOCKS[sub]);sc=b['scenes'][str(n)]
        assert sc['base']==X.s.fingerprint and sc['parent']['parent']==pin
        s=reg.load(b,n,'CapLive')
        aperture.attach(s,X.obj,part['stable2'],dev)
        a=N.scorepath(sub,n,'CapLive');doc=rec.verify(a)
        assert doc['request']['lock']==LOCKS[sub] and doc['request']['parent']==scene['base']['field']
        xyz=sh.numpy(s['layer'][0]).astype('f8')
        assert xyz.shape==(len(s['row']),3)
        dist=((xyz[:,None]-centres)**2).sum(2)
        tasks=dist.argmin(1).astype('i4');tasks[dist.min(1)>.015**2]=-2
        arms[arm]=(a,doc,(X.obj,s,'CapLive','Local'),tasks,sh.numpy(s['row']))
    rt=N.target(rec.DEV);assert N.ready(rec.DEV)==rec.read(rt/'eligibility.json')
    bank,_,_,hh=N.bank34(n,rec.DEV,rt);assert hh==index['request']['proof'] and len(bank)==25
    g=N.geo.Zones(n);assert g.hashes==index['request']['source']
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        if v not in N.COMMON:continue
        fn=f'v{v:02d}/verified.json';old=rec.read(p/fn,index['files'][fn]);ref=N.predict(reference,k,e)
        for key,x in old['sha'].items():assert N.msha(ref[key])==x
        mask=sets['fg'][0]&(y>0);zone=g.camera(k,e,y.double(),mask)
        for arm,(a,doc,live,tasks,ids) in arms.items():
            view=rec.read(a/fn,doc['files'][fn])
            pred=N.V.live(live,k,e)
            assert all(N.msha(pred[key])==x for key,x in view['sha'].items()),(n,v,arm)
            f=d/arm/f'v{v:02d}';f.mkdir(exist_ok=True,parents=True)
            count=N.events(f,arm,v,k,e,ref,pred,mask,zone,y,tasks,ids,1016064)
            files.append(f/'events.npz')
            for partname in ('fg','whole','common'):
                m,=[u for u in view['metrics'] if u['part']==partname]
                rows.append(dict(scan=n,arm=arm,view=v,part=partname,count=count,pin=doc['files'][fn],
                    **{c:m[c] for c in ('n','L200','L5','miss_rate','psnr','ssim','H5','H20')}))
            del pred
        if len(rows)%63==0:print('PROVEN_B',n,len(rows)//9,round(time.monotonic()-start,3),flush=True)
    assert len(rows)==189 and len(files)==64
    rec.table(d/'metrics.csv',rows);files.append(d/'metrics.csv')
    rec.seal(d,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('NATIVE_B',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--mode',choices=['virtual','native'],required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True);a=p.parse_args()
    R.setup();N.cv2.setNumThreads(1)
    if a.mode=='native':N.renderer.check_id()
    with patch.object(ind,'SIZES',ind.SIZES+(15241,)),torch.no_grad():
        for n in a.scan:
            (virtual if a.mode=='virtual' else native)(n,a.tag)
            gc.collect();torch.cuda.empty_cache()
