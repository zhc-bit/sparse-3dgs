"""Prepare the FP32 dense control as DC followed by 15 RGB coefficients per surfel.
The other arm uses the already scored stand-alone directional file. Identical geometry.
"""
from . import r46_directread as A
from .r46_directread import D,Q,Z,K,H,R,G,rec,sh,SIX,k,torch,np,cv2,Path,argparse,gc,csv,C,V,io,arr
import time,hashlib
PIN='853b47596a0e6ffdad986b18d163448eb10685cd3b972dcc67e683ddc6803f41'
NAMES=('Dense','Direct')
def root():return rec.checked(rec.base(46)/'results/46G-runtime/inputs1')
def inputs(n,seal):
    p=root()/f'scan{n}'
    q=root()/'seal'
    rec.match(q/'verified.json',seal);s=rec.verify(q)['request']
    assert s['reference']==PIN and s['kernel']==rec.sha(Path(Q.__file__))
    rec.match(p/'verified.json',s['fields'][str(n)])
    cfg=rec.read(p/'verified.json')
    assert cfg['request']['fields']==A.LOCK and cfg['request']['scan']==n
    return p,cfg
def read(p,n,name,geo):
    q=D.folder(A.TAG)/f'scan{n}'
    g=D.geometry(q,geo)
    count=len(g['xyz'])
    if name=='Direct':
        a=Q.stream(q/'angles.bin',count,geo)
    else:
        assert name=='Dense'
        with (p/'dense.bin').open('rb') as f:
            dc=np.fromfile(f,dtype='<f4',count=3*count).reshape(count,3)
            b=np.fromfile(f,dtype='<f4').reshape(count,15,3)
        assert np.isfinite(dc).all() and np.isfinite(b).all()
        a=(torch.as_tensor(dc,device='cuda'),torch.as_tensor(b,device='cuda'),None,None)
    return g,a
def cams(p,conf):
    f=rec.match(p/'cameras.npz',conf['files']['cameras.npz'])
    with np.load(f,allow_pickle=False) as a:
        views=[(int(v),R.P.View('score',ki,ei,1200,1600,'readout',-1)) for v,ki,ei in zip(a['ids'],a['k'],a['e'])]
    assert len(views)==25 and min(v for v,_ in views)>0
    return views
def check(n,config,mode,hashes):
    d=D.folder(A.TAG)/f'scan{n}'
    rec.match(d/'geometry.npz',config['request']['geometry_file'])
    if mode=='Direct':rec.match(d/'angles.bin',config['request']['direct'])
    else:rec.match(root()/f'scan{n}/dense.bin',config['files']['dense.bin'])
    assert config['request']['reference']==PIN
    for key,value in hashes.items():assert config['target'][mode][str(key)]==value,(n,mode,key)
@torch.no_grad()
def build(n):
    p=root()/f'scan{n}';ref=A.root('live1')/'all'
    rec.match(ref/'verified.json',PIN)
    seal=rec.verify(ref)['request']['pins'][str(n)];active=A.place(n,'live1')
    rec.match(active/'verified.json',seal);rec.verify(active)
    d,proof=D.check(n,A.TAG,A.LOCK);v=rec.verify(d)
    q=dict(scan=n,reference=PIN,geometry=proof['geometry'],geometry_file=v['files']['geometry.npz'],
           direct=v['files']['angles.bin'],fields=A.LOCK,source=rec.sha(Path(__file__)))
    if (p/'verified.json').exists():rec.verify(p,q);return
    src=K.load(n);assert src[1]==proof['source']
    a=sh.fold(src[0]);assert sh.geo_digest(a)==q['geometry']
    rt=V.target(SIX);assert V.ready(SIX)==io.read(rt/'eligibility.json')
    views,_,_,h=V.bank34(n,SIX,rt)
    assert rec.verify(H.dst(n,K.NATIVE,K.COLOR))['request']['manifest']==h
    ids,k0,e0=zip(*[(i,k,e) for i,k,e,*_ in views]);assert len(set(ids))==25
    vals=D.read(active/'pixels.csv')
    target={key:{r['view']:r['rgb'] for r in vals if r['method']==key} for key in NAMES}
    assert all(set(g)==set(map(str,ids)) for g in target.values())
    rec.put(p/'request.json',q)
    paths=[p/'request.json',p/'dense.bin',p/'cameras.npz']
    with paths[1].open('xb') as f:
        for x in Q.dense(a)[:2]:f.write(sh.numpy(x).astype('<f4',copy=False).tobytes())
    assert paths[1].stat().st_size==192*len(a['xyz'])
    with paths[2].open('xb') as f:np.savez(f,ids=ids,k=np.stack(k0),e=np.stack(e0))
    g,dense=read(p,n,'Dense',q['geometry'])
    assert all(torch.equal(x,y) for x,y in zip(dense[:2],Q.dense(a)[:2]))
    conf=rec.seal(p,q,paths,target=target);rec.verify(p,q)
    for (v,view),(i,k,e,*_) in zip(cams(p,conf),views):
        assert v==i and np.array_equal(k,view.k) and np.array_equal(e,view.e)
    print('READY_TIME',n,flush=True)
def seal():
    proofs={}
    for n in SIX:
        p=root()/f'scan{n}';req=rec.verify(p)['request']
        assert req['fields']==A.LOCK and req['scan']==n and req['reference']==PIN
        proofs[str(n)]=rec.sha(p/'verified.json')
    r=root()/'seal';req=dict(reference=PIN,fields=proofs,kernel=rec.sha(Path(Q.__file__)),code=rec.sha(Path(__file__)))
    rec.put(r/'request.json',req);rec.seal(r,req,[r/'request.json']);rec.verify(r,req)
    print('READY_LOCK',rec.sha(r/'verified.json'),flush=True)
if __name__=='__main__':
    assert __debug__;R.setup();cv2.setNumThreads(1)
    with G.scope(K.NATIVE,'move1'):
        for n in SIX:build(n);gc.collect();torch.cuda.empty_cache()
    seal()
