"""R46A. Apply R44B to the pinned R42E rebuilt K and native K.
Keep the six seen scenes separate from all development artifacts.
"""
from . import r46_front as F,r46_field as GF,r44_rear as rear
from .r44_rear import R,B,ind,L,sh,P,rk,rec
from .r46_front import k,SIX,meta
from contextlib import ExitStack,contextmanager
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import torch,os,time,numpy as np,argparse,gc,cv2
ROOT='a72736d172b7c18fecedccc1d97c5ab4f9471ad6f62b9003f2787f12333117b6'
REF='eb0039941c1d867ac18e0ca2e9ad188c41a32931573739485154273688c31b15'
PARENTS=('Krebuild','Native')
ARMS=('Pivot','CapLive')
CAP=25401
def place(n,arm,tag,group='44A-support'):
    assert arm in PARENTS and group.startswith('44A-')
    return F.path(n,tag,'46A-'+arm+'-'+group[4:])
def pin(src):
    q=rec.match(rec.ROOT/src['path'],src['sha'])
    assert q.stat().st_size==src['bytes']
    return q
def files(n,arm):
    assert n in SIX and arm in PARENTS
    E=rec.base(42)/'results/42E'
    s=rec.read(E/'predictions.json',ROOT);assert s['refs']==REF and s['inputs']==F.PIN
    ref=rec.read(E/'references.json',REF)['scenes'][str(n)]
    row=s['scenes'][str(n)];assert row['scan']==ref['scan']==n
    h=row['models'][arm];src=pin(h);d=src.parent
    assert src.name=='field.npz'
    chk=ref['manifests']['repeat'] if arm=='Krebuild' else row['details']['Native']['sha']
    q=rec.read(d/'complete.json',chk)
    assert q['field']['sha']==h['sha']==q['files']['field.npz']
    assert q['mesh']['sha']==row['meshes'][arm]['sha'] and q['mode']=='K' and q['video']==0
    med=rec.match(d/'median.npz',q['files']['median.npz'])
    if arm=='Krebuild':
        assert med==pin(ref['cameras']) and q['identity']['manifest']==ref['triplet']
    else:
        assert q['identity']['arm']=='Native' and q['identity']['inputs']['parent']==ref['triplet']
    return src,med,q,chk
def parent(n,arm):
    src,med,q,chk=files(n,arm)
    with np.load(med,allow_pickle=False) as f:K,E,Z=[f[a] for a in ('K','E','z')]
    assert K.shape==(3,3,3) and E.shape==(3,4,4) and Z.shape==(3,504,672)
    # Matched RGB can be reused only after proving its exact R41 hash.
    name,trip,_=F.read(n);assert name==f'scan{n}'
    full,ext,im,_=trip
    np.testing.assert_array_equal(ext,E)
    assert all(x.shape==(1164,1552,3) for x in im)
    sensor,rawE=F.src.camera(n,P.VIEW)
    np.testing.assert_allclose(rawE,E,atol=2.e-6,rtol=0.)
    if arm=='Krebuild':
        b=F.path(n,'base1','46B-front')
        prev=rec.verify(b);assert prev['request']['scan']==n and prev['request']['pin']==F.PIN
        location=b/'front.npz';stem=rec.sha(b/'verified.json')
    else:
        location=rec.match(src.parent/'sensor.npz',q['files']['sensor.npz']);stem=rec.sha(location)
    with np.load(location,allow_pickle=False) as f:
        rgb=f['rgb']
        for key,value in [('K',K),('E',E)]:
            if key in f.files:np.testing.assert_array_equal(f[key],value)
    assert rgb.shape==(3,504,672,3) and rgb.dtype==np.uint8
    assert k.rawsha(rgb)==q['inputs']['rgb']
    field=sh.read(src);obj=sh.tensors(field)
    assert len(obj['xyz'])==1016064 and sh.degree(field)==1
    state=L.start(field)
    actual=list(P.actual(K,full,sensor,E));virtual=list(P.virtual(K,E,Z))
    assert len(actual)==12 and len(virtual)==72
    proof=dict(field=q['field']['sha'],mesh=q['mesh']['sha'],median=q['files']['median.npz'],rgb=k.rawsha(rgb))
    calib=L.digest(dict(work=K,matched=full,sensor=sensor,w2c=E,virtual=np.stack([v.e for v in virtual])))
    req=dict(scan=n,aperture=arm,previous=ROOT,ref=REF,manifest=chk,source=stem,parent=proof,
        field=state.fingerprint,geometry=sh.geo_digest(field),calibration=calib)
    return NS(n=n,req=req,s=state,obj=obj,rgb=rgb,K=K,E=E,Z=Z,actual=actual,virtual=virtual,
              work=[v for v in actual if v.key.startswith('work-')])
def protocol(*files):
    scripts=(rear,B,ind,R,L,P,sh,rk,rec,GF,B.aperture,R.renderer,R.blend,R.src)
    return meta(__file__,*[m.__file__ for m in scripts],*files)
@contextmanager
def scope(arm,tag):
    assert arm in PARENTS and tag.isalnum()
    def resolve(n,sub,group='44A-support'):return place(n,arm,sub,group)
    def from_inputs(n,book,key,seal):
        assert book==arm and key=='Parent' and seal==ROOT
        return parent(n,arm)
    def read(n):
        d=resolve(n,tag);q,y,part=R.load_saved(d);x=parent(n,arm)
        assert y.fingerprint==x.s.fingerprint and all(q['request'][k]==t for k,t in x.req.items())
        return x,part,rec.sha(d/'verified.json')
    with ExitStack() as s:
        for mod,key,value in [(rec,'DEV',SIX),(R,'location',resolve),(R,'meta',protocol),(R,'input_data',from_inputs),
                              (ind,'parent',read),(ind,'ORIGIN',ROOT)]:
            s.enter_context(patch.object(mod,key,value))
        yield
def run(n,arm,tag):
    print('START46A',n,arm,flush=True);st=R.now()
    with scope(arm,tag):
        R.run(n,NS(book=arm,key='Parent',seal=ROOT,tag=tag))
        gc.collect();torch.cuda.empty_cache()
        ind.create(n,tag)
        gc.collect();torch.cuda.empty_cache()
        rear.run(n,NS(tag=tag,pool=tag,budget=CAP,arms=ARMS))
        pins={}
        for key in ARMS:
            d=B.outdir(n,tag,CAP,key)
            v=rec.verify(d);assert v['summary'][0]['valid'] and v['request']['source']['aperture']==arm
            pins[key]=rec.sha(d/'verified.json')
        print('TRANSFER46A',n,arm,round(R.now()-st,2),pins,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True)
    ap.add_argument('--scan',type=int,nargs='+',choices=SIX,required=True)
    ap.add_argument('--aperture',choices=PARENTS,nargs='+',required=True)
    a=ap.parse_args();R.setup();cv2.setNumThreads(1)
    for arm in a.aperture:
        for n in a.scan:
            run(n,arm,a.tag);gc.collect();torch.cuda.empty_cache()
