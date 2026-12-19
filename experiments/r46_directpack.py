"""46G/43G3. Create independently loadable native geometry and angular files
from the six sealed 46A2 SH3 models. No target views are visited here.
"""
from . import r46_dualcodec as Z,r46_default as K,r46_colorread as H
from .r46_colorread import R,G,rec,sh,SIX,k,torch,np,cv2,Path,argparse,gc,csv
from .r46_color import C
import hashlib
CODEC='d7620ee655188bd03fcb339a3fdb38da1bbd264054507e16feb7ff1afea2e0ba'
def folder(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/'results/46G-direct'/t)
def read(p):
    with rec.checked(p).open() as f:return list(csv.DictReader(f))
def protocol(t):
    rec.match(Path(Z.__file__),CODEC)
    return dict(tag=t,native=K.profile(),train=K.COLOR_LOCK,rule=CODEC,eps=Z.EPS,
         **G.protocol(__file__,K.__file__,Z.__file__,H.__file__,H.C.__file__,C.__file__))
def geometry(d,g):
    with np.load(d/'geometry.npz',allow_pickle=False) as a:
        assert set(a.files)==set(sh.GEOMETRY)
        b={k:a[k] for k in sh.GEOMETRY}
    assert sh.geo_digest(b)==g
    for key,s in sh.GEOMETRY.items():
        x=b[key];assert x.shape==(1016064,)+s and x.dtype==np.float32 and np.isfinite(x).all()
    return sh.tensors(b)
def camera(n,obj):
    f,_,q,_=G.files(n,K.NATIVE)
    a=rec.match(f.parent/'triplet.json',q['files']['triplet.json'])
    scan,(u,e,im,_),proof=k.read_inputs(a)
    assert scan==f'scan{n}' and proof['aperture']=='rectified' and len(im)==3
    cams=[C.calibration(j,v,*x.shape[:2]) for j,v,x in zip(C.arr(C.T(u)),e,im)]
    c=torch.stack([v.raster_settings.campos for v in cams])
    a=Z.directions(obj['xyz'],c);d=H.C.place(n,K.NATIVE,K.COLOR,K.SH)
    req=rec.verify(d)['request']
    assert req['signals']==proof and req['inputs']['centers']==C.hash_tensor(a)
    assert req['inputs']['geometry']==sh.geo_digest(obj)
    return c,req['inputs']['centers'],(u,e,im)
@torch.no_grad()
def pack(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    original,pin=K.load(n);cent,angles,_=camera(n,original);obj=sh.fold(original)
    geo=sh.geo_digest(obj);d=folder(t)/f'scan{n}'
    req=dict(scan=n,source=pin,angles=angles,camera=C.hash_tensor(cent),geometry=geo,**protocol(t))
    if (d/'verified.json').exists():rec.verify(d,req);return
    files=[d/'request.json',d/'geometry.npz',d/'angles.bin']
    rec.put(files[0],req)
    data={k:sh.numpy(obj[k]) for k in sh.GEOMETRY}
    with files[1].open('xb') as f:np.savez(f,**data)
    byte=files[1].stat().st_size
    xyz=geometry(d,geo)['xyz'];npt=len(xyz)
    assert torch.equal(xyz,obj['xyz'])
    t0=R.now()
    with files[2].open('xb') as f:
        stats=Z.encode(f,xyz,cent,obj['color'],obj['coeff'],geo)
    t1=R.now()
    with files[2].open('rb') as f:
        decoded,stat,c=Z.decode(f,xyz,geo)
    t2=R.now()
    assert torch.equal(cent,c) and all(stats[k]==v for k,v in stat.items())
    v=Z.certify(obj,decoded);assert files[2].stat().st_size==stats['size']
    row=dict(scan=n,pts=npt,pack_s=t1-t0,reload_s=t2-t1,geo=byte,geo_raw=sum(x.nbytes for x in data.values()),
        sh3=192*npt,sh1=48*npt,total=byte+stats['size'],total3=byte+192*npt,total1=byte+48*npt,
        decoded_bound=v[0],decoded_mean=v[1],**stats)
    files.append(d/'stat.csv');rec.table(files[-1],[row])
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('PACK_DIRECT',n,stats['size'],stats['literal'],byte,v[0],flush=True)
def seal(t):
    pins={};tab=[]
    for n in SIX:
        d=folder(t)/f'scan{n}';a=rec.verify(d);q=a['request']
        assert all(q[k]==v for k,v in protocol(t).items()) and q['scan']==n
        assert q['source']['book']==K.COLOR_LOCK and q['source']['config']==K.profile()
        r,=read(d/'stat.csv');assert int(r['scan'])==n
        assert int(r['size'])==(d/'angles.bin').stat().st_size
        assert int(r['geo'])==(d/'geometry.npz').stat().st_size
        assert sum(int(r[k]) for k in ('flat','rank1','rank2','literal'))==1016064
        pins[str(n)]=rec.sha(d/'verified.json');tab.append(r)
    p=folder(t)/'sealed';req=dict(pins=pins,**protocol(t))
    rec.table(p/'fields.csv',tab);rec.seal(p,req,[p/'fields.csv']);rec.verify(p,req)
    print('DIRECT_LOCK',rec.sha(p/'verified.json'),flush=True)
def check(n,t,pin):
    a=folder(t)/'sealed';rec.match(a/'verified.json',pin)
    v=rec.verify(a)['request']
    assert v['train']==K.COLOR_LOCK and v['native']==K.profile() and v['rule']==CODEC and v['eps']==Z.EPS
    for key,h in v['code'].items():rec.match(Path(__file__).parent/key,h)
    b=folder(t)/f'scan{n}'
    rec.match(b/'verified.json',v['pins'][str(n)])
    req=rec.verify(b)['request']
    assert req['scan']==n and req['source']['book']==K.COLOR_LOCK
    return b,req
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pack','seal'])
    p.add_argument('--tag',default='angle1');p.add_argument('--scan',nargs='+',type=int,choices=SIX,default=list(SIX))
    a=p.parse_args();assert __debug__
    if a.action=='seal':seal(a.tag)
    else:
        R.setup();cv2.setNumThreads(1)
        with G.scope(K.NATIVE,'move1'):
            for n in a.scan:pack(n,a.tag);gc.collect();torch.cuda.empty_cache()
