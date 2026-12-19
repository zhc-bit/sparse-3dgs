"""R46B2. Fresh propagation of primary anchors, time reallocation and frozen targets.
No scoring data, no second search whatsoever in the three primary-only controls.
"""
from . import r46_field as B,r46_lock as L,r46_front as F
from .r46_field import k,rec,read,path,meta,SIX,T,arr,ExitStack,patch,rm,field,joint,blocked
import os,time,numpy as np,torch,cv2,argparse,gc
CONFIG={'CenterOld':('Fixed',0,1),'AtlasOld':('Atlas',0,1),'AtlasTime':('Atlas',0,0),
        'AtlasFrozen':('Atlas',1,1)}
PREVIOUS='c72db99bf44cb8c7aeb3263c62c030aa57445d70395aa04085b7a8f586ddeb86'
def target(n,tag,key):
    assert key in CONFIG
    return path(n,tag,'46B-field')/key
def longer(n,tag,w,b):
    d=path(n,tag,'46B-reallocate')
    req=dict(scan=n,steps=192,motion='Atlas',front=rec.sha(b/'verified.json'),seed=601,**meta(__file__,B.__file__))
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',req);files={}
        with patch.object(F.basis,'transformed',lambda M,key,z,c:M):
            with torch.enable_grad():
                state=F.basis.movement(n,w,w,d,files,req,['Atlas'],steps=192)['Atlas']
        rec.seal(d,req,[d/x for x in [*files,'request.json','motion.csv']],initial={q:k.rawsha(x) for q,x in state.items()})
    v=rec.verify(d,req)
    with np.load(d/'Atlas/state.npz',allow_pickle=False) as z:
        a=dict(z=arr(T(w['center'])+.001*T(z['delta'])),rgb=z['rgb'])
    assert {q:k.rawsha(x) for q,x in a.items()}==v['initial']
    return a,rec.sha(d/'verified.json')
@torch.no_grad()
def build(n,w,trip,b,u,key,d,tag):
    arm,measure,solve=CONFIG[key];extra=''
    if key=='AtlasTime':
        a,extra=longer(n,tag,w,b)
    else:
        with np.load(b/arm/'state.npz',allow_pickle=False) as state:
            a=dict(z=arr(T(w['center'])+.001*T(state['delta'])),rgb=state['rgb'])
        assert {p:k.rawsha(x) for p,x in a.items()}==u['initial'][arm]
    req=dict(parent=rec.sha(b/'verified.json'),scan=n,arm=key,motion=arm,rematch=measure,solve=solve,
        sh=1,colour=24,reg=.035,optical=48,seed=601,reallocate=extra,steps=192 if extra else 180,
        protocol='frozen-at-center' if measure else 'original',**meta(__file__,B.__file__,rm.__file__,field.__file__,joint.__file__))
    rec.put(d/'request.json',req)
    if (d/'verified.json').exists():rec.verify(d,req);return
    k.reset39();k.precise();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    K,E,img,_=trip;im=T(np.stack(img))/255.;z=T(a['z']);tr=[]
    m=T(w['keep'],torch.bool);Y=T(w['z'])*torch.exp(T(w['delta'])*.001)*1000.
    if measure:
        assert key=='AtlasFrozen'
        c=T(w['center']);p=k.measure39(0,w,T(K),im,c)
        goals,counts=joint.goals33(w,dict(z=w['center']),p,m,Y);y,mask=goals['combined']
        shift=(1000.*c+p['cycle'])-1000.*z;weight=p['cycle_valid'].float()
        del p
    else:
        y=Y;mask=m;counts=dict(original=int(m.sum()),extra=0)
        shift=Y-1000.*z;weight=m.float()
    if solve:
        shift=torch.where(weight>0,shift,torch.zeros_like(shift))
        assert torch.isfinite(shift).all()
        delta=rm.solve_chart(0,w,a,shift,weight,False,tr)
        new=z+.001*delta[0];k.table(d/'solver.csv',tr)
    else:new=z
    assert int(mask.sum())==counts['original']+counts['extra']
    if not solve:assert torch.equal(new,z)
    if arm=='Fixed' and not solve:assert torch.equal(new,T(w['center']))
    data=dict(z=arr(new),target=arr(y),mask=arr(mask))
    ids={i:k.rawsha(x) for i,x in data.items()}
    assert torch.isfinite(new).all() and torch.isfinite(y).all() and new.min()>.01
    torch.cuda.synchronize();t1=time.monotonic()
    views=dict(full=[(k.calibration(ka,e,*im.shape[1:3]),x) for ka,e,x in zip(arr(T(K)),E,im)],std=k.cameras(w))
    engine=k.Device(d,k.PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=k.verify34(engine);files={}
    q=k.solve39(0,'field',w,data,engine,views,d,files)
    k.emit34(d,[q['rate']],q['checks'],q['trace'],q['paint'],q['source'],q['export'])
    assert len(q['export'])==3 and q['state']['count']==3*672*504
    assert {i:k.rawsha(x) for i,x in data.items()}==ids
    torch.cuda.synchronize();t2=time.monotonic();mesh=k.export(d,w)
    torch.cuda.synchronize();t3=time.monotonic()
    k.io.put(d/'fit.json',dict(state=q['state'],measurement=counts,mesh=mesh,tests=tests))
    rec.seal(d,req,sorted(f for f in d.rglob('*') if f.is_file() and f.name!='verified.json'),
        target=ids,changed=int((new!=z).sum()),anchors=int(mask.sum()),construction=t1-t,field=t2-t1,
        export=t3-t2,seconds=t3-t,peak=int(torch.cuda.max_memory_allocated()),generated=0)
    rec.verify(d,req)
    print('FIELD46',n,key,int(mask.sum()),int((new!=z).sum()),mesh['faces'],round(t3-t,3),rec.sha(d/'verified.json'),flush=True)
def run(n,tag):
    w,trip,b,u=B.parent(n,'base1')
    with ExitStack() as stack:
        for obj,names in [(k,['measure39','refine39']),(rm,['measure39','refine39','sweep','goals33']),(joint,['goals33'])]:
            for name in names:stack.enter_context(patch.object(obj,name,blocked))
        for key in ('CenterOld','AtlasOld','AtlasTime'):build(n,w,trip,b,u,key,target(n,tag,key),tag)
    build(n,w,trip,b,u,'AtlasFrozen',target(n,tag,'AtlasFrozen'),tag)
def seal(tag):
    d=L.folder(tag);rows=[];scenes={};here=meta(__file__)['commit']
    for n in SIX:
        p=L.lookup('mechanism1',PREVIOUS,n)
        parent=rec.sha(path(n,'base1','46B-motion')/'verified.json')
        front=rec.sha(path(n,'base1','46B-front')/'verified.json')
        z={}
        for key,(arm,measure,solve) in CONFIG.items():
            f=target(n,tag,key);doc=rec.verify(f);r=doc['request']
            assert r['scan']==n and r['arm']==key and r['parent']==parent and r['commit']==here
            assert [r[x] for x in ('motion','rematch','solve','steps')]==[arm,measure,solve,192 if key=='AtlasTime' else 180]
            if key=='AtlasTime':
                g=path(n,tag,'46B-reallocate');rec.match(g/'verified.json',r['reallocate']);var=rec.verify(g)
                assert doc['target']['z']==var['initial']['z'] and doc['changed']==0
            compare='K01Solve' if measure else 'K00'
            t=B.target(n,'mechanism1',compare);old=rec.read(t/'verified.json',p[compare]['receipt'])
            for k0 in ('target','mask'):assert doc['target'][k0]==old['target'][k0],(n,key,k0,compare)
            files=doc['files'];fit=rec.read(f/'fit.json',files['fit.json'])
            assert fit['state']['count']==1016064 and files['field.npz']==fit['state']['sha'] and fit['mesh']['faces']>0
            z[key]=dict(receipt=rec.sha(f/'verified.json'),field=files['field.npz'],mesh=files['surface.ply'])
            rows.append(dict(scan=n,arm=key,steps=r['steps'],prior=compare,**{x:doc[x] for x in ('anchors','changed','construction','field','export','seconds','peak')},
                mesh_faces=fit['mesh']['faces'],**{'sha_'+x:y for x,y in z[key].items()}))
        scenes[str(n)]=dict(front=front,motion=parent,arms=z);print('COST46_LOCK',n,len(z),flush=True)
    assert len(rows)==24
    rec.table(d/'construction.csv',rows)
    rec.put(d/'predictions.json',dict(group=tag,**meta(__file__,B.__file__),scenes=scenes,pin=F.PIN,construction=rec.sha(d/'construction.csv'),previous=PREVIOUS))
    print('COST46_SEAL',tag,len(rows),rec.sha(d/'predictions.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SIX)
    p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true');a=p.parse_args()
    assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;torch.set_num_threads(2);cv2.setNumThreads(1);k.precise()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
