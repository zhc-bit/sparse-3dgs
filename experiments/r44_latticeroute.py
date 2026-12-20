"""44G3b prediction side. Route between two full-precision SH3 lattice renders.
Read only the three sources and the target camera matrices. No target RGB, depth
or mask are needed. Freeze routes independently of any later score.
"""
from . import r44_lattices as A,r34_span as ids
from .r44_lattices import R,L,P,sh,eq,rec,torch,np,Path,DEV,time,gc,csv,argparse
cam=R.src
NAMES=('Holes','Single','Double','Weak','Choose','Shuffled','Reach','One','Two')
SEED=441975
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-choose'/t)
def views(n):
    assert n in DEV
    p=cam.io.verified(cam.scoped(cam.openroot(n)/f'scan{n}/cameras.npz'),cam.HASHES[n][0])
    out={}
    with np.load(p,allow_pickle=False) as a:
        for v in ids.ALL:
            k,e,_,_=cam._calibration(dict(camera_id=v,size=[1600,1200]),a);e[:3,3]*=.001
            out[int(v)]=P.View('score',k,e,1200,1600,'readout',-1)
    assert not set(out).intersection(rec.INPUTS) and len(out)==25
    return out
def tensor(a):
    return {k:torch.as_tensor(v,device='cuda') for k,v in a.items() if k in ('safe','legacy','dual','strong')}
def route(n,v,master,other,f,a):
    x=master['id'].long();y=other['id'].long()
    assert torch.equal(x>=0,master['z']>.01) and torch.equal(y>=0,other['z']>.01)
    gap=(other['z'].double()-master['z'].double())*1000.
    ix=x.clamp_min(0);iy=y.clamp_min(0)
    keep=(x>=0)&(f['legacy'][ix]|f['dual'][ix])
    hole=(x<0)&(y>=0)
    differ=(x>=0)&(y>=0)&~keep&(gap.abs()>5.)
    domain=hole|differ
    can=(y>=0)&a['safe'][iy]&(a['strong'][iy]>=1)
    dual=can&(a['strong'][iy]>=2)
    win=a['strong'][iy]>f['strong'][ix]
    weak=differ&dual&win
    choose=(hole&dual)|weak
    masks={'Holes':hole,'Single':hole&can,'Double':hole&dual,'Weak':weak,'Choose':choose}
    masks['Shuffled']=torch.zeros_like(choose)
    # Same numbers of selected per-camera holes, nearer and farther replacements.
    rng=torch.Generator(device=x.device);rng.manual_seed(SEED+100*n+v)
    for group in (hole,differ&(gap<0.),differ&(gap>0.)):
        idx=torch.where(group.flatten())[0];count=int((choose&group).sum())
        if count:
            p=idx[torch.randperm(len(idx),generator=rng,device=x.device)[:count]]
            masks['Shuffled'].view(-1)[p]=True
        assert int((masks['Shuffled']&group).sum())==count
    masks.update(Reach=domain,One=domain&can,Two=domain&dual)
    assert tuple(masks)==NAMES and not (masks['Choose']&~masks['Two']).any()
    assert torch.equal(choose,masks['Weak']|masks['Double'])
    assert int(masks['Choose'].sum())==int(masks['Shuffled'].sum())
    assert not (keep&domain).any() and not (masks['Shuffled']&~domain).any()
    return masks
def archive(m):
    return np.packbits(np.stack([sh.numpy(m[k]).reshape(-1) for k in NAMES]),axis=1,bitorder='little')
def restore(blob,shape,device='cuda'):
    n=int(np.prod(shape));assert blob.shape==(len(NAMES),(n+7)//8)
    a=np.unpackbits(blob,axis=1,bitorder='little')[:,:n].reshape(len(NAMES),*shape)
    return {k:torch.as_tensor(x.astype(bool),device=device) for k,x in zip(NAMES,a)}
def test():
    n=201;g=torch.Generator();g.manual_seed(117)
    x=torch.arange(n)%12-1;y=torch.arange(n)%8-1
    d=torch.where(x<0,0.,.6);r=torch.where(y<0,0.,.72)
    z={'id':x,'z':d};u={'id':y,'z':r}
    f=dict(legacy=torch.arange(12)%5==0,dual=torch.arange(12)%5==0,strong=torch.ones(12))
    a=dict(safe=torch.arange(8)%4!=0,strong=torch.ones(8)*2.)
    m=route(24,1,z,u,f,a)
    assert m['Choose'].any() and m['Weak'].any() and m['Double'].any()
    v=restore(archive(m),x.shape,'cpu')
    assert all(torch.equal(m[k],v[k]) for k in m)
    assert all(torch.equal(m[k],w) for k,w in route(24,1,z,u,f,a).items())
    for i in range(n):
        want=y[i]>=0 and a['safe'][max(0,int(y[i]))] and (x[i]<0 or x[i]%5!=0)
        assert bool(want)==bool(m['Choose'][i])
    print('ROUTE_CHECK',int(m['Choose'].sum()),flush=True)
def ref(n,v,a,b,selection):
    return dict(scan=n,view=v,**{'full_'+k:R.digest(z) for k,z in a.items()},
        **{'crop_'+k:R.digest(z) for k,z in b.items()},selection=R.digest(archive(selection)),
        **{k:int(y.sum()) for k,y in selection.items()})
@torch.no_grad()
def run(n,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    X,obj,info=A.load(n,'pair1',h);f,b=map(tensor,(info['Full'],info['Crop']))
    d=root(t)/f'scan{n}';bank=views(n)
    req=dict(tag=t,scan=n,training=h,cameras=cam.HASHES[n][0],masks=list(NAMES),seed=SEED,
             **R.meta(__file__,A.__file__,A.F.__file__,ids.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);log=[];data={}
    for v,view in bank.items():
        y=R.render(X.obj,view);z=R.render(obj,view)
        m=route(n,v,y,z,f,b)
        a=archive(m);check=restore(a,y['id'].shape)
        assert all(torch.equal(check[k],m[k]) for k in m)
        data['v'+str(v)]=a;log.append(ref(n,v,y,z,m))
        del check,y,z,m
    rec.table(d/'manifest.csv',log);p=d/'selection.npz'
    with rec.produce(p) as fd:np.savez_compressed(fd,**data)
    with np.load(p,allow_pickle=False) as z:assert L.digest(data)==L.digest(dict(z))
    rec.seal(d,req,[d/'request.json',d/'manifest.csv',p],elapsed=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('ROUTE_SCENE',n,*[sum(r[k] for r in log) for k in ('Holes','Double','Weak','Choose','Shuffled')],flush=True)
def seal(t,h):
    pins={};rows=[]
    for n in DEV:
        p=root(t)/f'scan{n}';q=rec.verify(p)['request']
        assert q['tag']==t and q['scan']==n and q['training']==h and q['masks']==list(NAMES)
        tab=A.table(p/'manifest.csv');assert len(tab)==25
        with np.load(p/'selection.npz',allow_pickle=False) as a:
            for u in tab:
                assert R.digest(a['v'+u['view']])==u['selection'] and u['Choose']==u['Shuffled']
        pins[str(n)]=rec.sha(p/'verified.json');rows+=tab
    d=root(t)/'sealed'
    req=dict(tag=t,pins=pins,training=h,**R.meta(__file__,A.__file__,A.F.__file__))
    rec.table(d/'all.csv',rows);rec.seal(d,req,[d/'all.csv']);rec.verify(d,req)
    print('ROUTE_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    x=argparse.ArgumentParser();x.add_argument('action',choices=('test','run','seal'))
    x.add_argument('--tag',default='route1');x.add_argument('--fit')
    a=x.parse_args();assert __debug__
    if a.action=='test':
        test()
        for n in DEV:assert len(views(n))==25
    elif a.action=='seal':seal(a.tag,a.fit)
    else:
        R.setup();R.renderer.check_id()
        for n in DEV:run(n,a.tag,a.fit);gc.collect();torch.cuda.empty_cache()
