"""Load only the 3 full-frame source images, default locked SH3 fit, and input geometry.
No held camera or score in this file. Original source camera names refer to real sensors.
"""
from . import r44_real as R
from .r44_real import L,P,sh,eq,rec,torch,np,SimpleNamespace
from pathlib import Path
TRAIN='169cd490ac9b93eb3fa85496029dd4a3a3b8a1827644c0e995a01239d0589646'
CONFIG={"profile":"K","input":"native_full_frame","dtu":{"resolution":[1600,1200],"views":[22,25,28]},"sh_degree":3,"colour_steps":24,"appearance":"SH3","geometry":"complete_K","extension":"off","source":"user","effective_utc":"2026-12-19T15:24:55Z","caplive_as_separate_ablation":True,"legacy_pins_unchanged":True}
DEV=(24,37,40,106)
def training(n):
    assert n in DEV and tuple(rec.DEV)==DEV
    p=rec.base(46)/'results/43G-order/order1';k=p/'sealed'
    rec.match(k/'verified.json',TRAIN);book=rec.verify(k)['request']
    assert book['tag']=='order1' and book['arms']==['SH0','SH1','SH2','SH3','Spectrum','Shuffle']
    assert set(book['pins'])==set(map(str,DEV))
    d=p/f'scan{n}'
    rec.match(d/'verified.json',book['pins'][str(n)])
    a=rec.verify(d);q=a['request'];u=rec.verify(d/'SH3')
    assert q['config']==CONFIG and q['n']==n and q['step']==24
    assert u['request']['arm']=='SH3' and u['request']['geometry']==q['geometry']
    assert u['summary']['order']==[0,0,0,1016064] and u['summary']['step']==24
    assert u['summary']['bytes']==1016064*16*3*4
    file=d/'SH3/angular.bin'
    return file,q,dict(training=TRAIN,scene=book['pins'][str(n)],asset=u['files']['angular.bin'],definition=CONFIG)
def field(n):
    p,req,spec=training(n)
    d,q,h,K,E,Z=eq.state(n,'Native');rgb=eq.lowres(n,'Native',q)
    assert req['geometry']==h['field'] and req['parent']==rec.sha(d/'complete.json')
    base=sh.read(rec.match(d/'field.npz',h['field']))
    assert sh.geo_digest(base)==req['signals']['geometry']
    with p.open('rb') as f:b=np.fromfile(f,dtype='<f4').reshape(1016064,16,3)
    src=dict(base,color=b[:,0].copy(),coeff=b[:,1:].copy(),origin=np.zeros((len(b),15),'f4'))
    assert sh.inspect(src)==(len(b),3)
    return src,K,E,Z,rgb,h,spec
def read(n):
    data,work,E,Z,rgb,meta,spec=field(n)
    s=L.start(data);obj=sh.tensors(data)
    full,ext,im,_=eq.gettrip(n,'Native')
    assert np.array_equal(ext,E) and all(x.shape==(1200,1600,3) for x in im)
    # The matched-camera bank is used only to replay the extra protection scale.
    matched,ext2,_,_=eq.gettrip(n,'K')
    np.testing.assert_allclose(ext2,E,rtol=0,atol=2.e-6)
    actual=list(P.actual(work,matched,full,E));virtual=list(P.virtual(work,E,Z))
    assert len(actual)==12 and len(virtual)==72
    req=dict(scan=n,profile=spec,geometry=sh.geo_digest(data),field=s.fingerprint,
         camera=L.digest(dict(work=work,matched=matched,full=full,E=E,virtual=np.stack([v.e for v in virtual]))),parent=meta)
    return SimpleNamespace(n=n,req=req,s=s,obj=obj,rgb=rgb,K=work,E=E,Z=Z,actual=actual,virtual=virtual,
         work=[v for v in actual if v.key.startswith('work-')])
def support(n,t):return R.location(n,t,'44G-native')
@torch.no_grad()
def freeze(n,t):
    X=read(n);d=support(n,t);q=dict(tag=t,input=X.req,**R.meta(__file__))
    if (d/'verified.json').exists():rec.verify(d,q);return
    st=R.now()
    part,rows=R.observe(X)
    assert np.all(~(part['stable2']&part['conflict']))
    keep=['stable2','stable3','conflict','weak','unknown','hidden','active','eligible','tangent','kind','seen','stable','flat','occluded','dz','residual','weight']
    s={k:part[k] for k in keep}
    h=L.digest(s)
    rec.put(d/'request.json',q);rec.table(d/'actual.csv',rows)
    with rec.produce(d/'support.npz') as f:np.savez_compressed(f,**s)
    with np.load(d/'support.npz',allow_pickle=False) as f:assert L.digest(dict(f))==h
    counts={k:int(s[k].sum()) for k in keep[:9]}
    rec.seal(d,q,[d/k for k in ('request.json','support.npz','actual.csv')],identity=h,counts=counts,seconds=R.now()-st)
    rec.verify(d,q);print('NATIVE_STAGE',n,counts['stable2'],counts['conflict'],rec.sha(d/'verified.json'),flush=True)
def sealed(t):
    return rec.checked(rec.base(44)/'results/44G-native-lock'/t)
def book(t):
    pins={}
    for n in DEV:
        p=support(n,t);a=rec.verify(p)
        assert a['request']['input']['profile']==training(n)[2] and a['request']['tag']==t
        pins[str(n)]=rec.sha(p/'verified.json')
    d=sealed(t);q=dict(tag=t,pins=pins,config=CONFIG,train=TRAIN,**R.meta(__file__))
    rec.put(d/'request.json',q);rec.seal(d,q,[d/'request.json']);rec.verify(d,q)
    print('NATIVE_SEAL',rec.sha(d/'verified.json'),flush=True)
def restore(n,t,pin):
    k=sealed(t);rec.match(k/'verified.json',pin);q=rec.verify(k)['request']
    assert q['tag']==t and q['config']==CONFIG and q['train']==TRAIN
    for name,h in q['code'].items():rec.match(Path(__file__).parent/name,h)
    d=support(n,t);rec.match(d/'verified.json',q['pins'][str(n)])
    a=rec.verify(d);X=read(n);assert X.req==a['request']['input']
    with np.load(d/'support.npz',allow_pickle=False) as f:part=dict(f)
    assert L.digest(part)==a['identity']
    return X,part
if __name__=='__main__':
    p=R.argparse.ArgumentParser();p.add_argument('action',choices=['check','build','seal'])
    p.add_argument('--tag',default='full3');p.add_argument('--scan',type=int,choices=DEV,nargs='+',default=list(DEV))
    a=p.parse_args();assert __debug__
    if a.action=='check':
        for n in DEV:print('NATIVE_SOURCE',n,field(n)[-1]['asset'])
    elif a.action=='seal':book(a.tag)
    else:
        import gc
        R.setup();R.renderer.check_id()
        for n in a.scan:freeze(n,a.tag);gc.collect();torch.cuda.empty_cache()
