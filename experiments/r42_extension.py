"""Does the measured source-depth effect propagate through the complete, unchanged K reconstruction?"""
import os,time,torch,numpy as np,cv2,argparse,sys
from pathlib import Path
from unittest.mock import patch
import torch.nn.functional as F
from . import r42_camera as cal,r41_triplet as k,r39_input as front
from .r42_camera import root42,DEV,io,folder,scoped,arr,T,table,precise
from .r42_native import sync

from . import r42_sensitivity as sense
ARMS={'HighNone':'none','HighMirror':'mirror'}
def sensor(arm):return sense.sensor('high',ARMS[arm])
def padded_flow(net):
    def predict(x,y,**kw):
        a,b=[F.pad(v,(0,0,3,3),mode='replicate') for v in (x,y)]
        assert tuple(a.shape[-2:])==(528,696)
        return [net(a,b,**kw)[-1][:,:,3:-3,:].contiguous()]
    return predict

@torch.no_grad()
def estimate(arm,trip,model,api,net,d):
    rows=[]
    with k.kernel39('strict'),patch.object(front,'apply',sensor(arm)):
        w,basis=front.run_network39(model,api,trip,rows)
    assert len(rows)==8
    table(d/'sensors.csv',rows)
    pairs,flow=front.neutral39(w,padded_flow(net));assert len(flow)==6
    table(d/'matches.csv',flow)
    evidence,summary=front.prepare_evidence39(w,pairs)
    w.update(evidence,ids=np.arange(3,dtype=np.int64),basis=arr(basis))
    assert w['z'].shape==(3,522,696) and w['z'].min()>.01
    io.npz_atomic(d/'sensor.npz',**{x:w[x] for x in ('K','E','rgb','z','center','keep','delta','low','high')})
    return w,summary,max(q['peak'] for q in rows)

@torch.no_grad()
def surface(trip,w,a,d):
    precise()
    K,E,img,_=trip;im=T(np.stack(img))/255.;z=T(a['z'])
    p=k.measure39(0,w,T(K),im,z);tr=[]
    new,y,mask,counts=k.refine39(0,w,a,p,tr);table(d/'solver.csv',tr)
    data=dict(z=arr(new),target=arr(y),mask=arr(mask));del p
    views=dict(full=[(k.calibration(u,e,*im.shape[1:3]),x) for u,e,x in zip(arr(T(K)),E,im)],std=k.cameras(w))
    engine=k.Device(d,k.PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=k.verify34(engine);files={}
    q=k.solve39(0,'field',w,data,engine,views,d,files)
    k.emit34(d,[q['rate']],q['checks'],q['trace'],q['paint'],q['source'],q['export'])
    assert len(q['export'])==3 and q['state']['count']==3*696*522
    return q['state'],counts,tests

def run(n,arm,model,api,net):
    k.reset39();torch.cuda.reset_peak_memory_stats();t=sync()
    d=root42()/'density'/arm/f'scan{n}/K';d.mkdir(exist_ok=True,parents=True)
    name,trip,_,signals,A=cal.input42(n,'Native',d)
    ident=dict(signals=signals,arm=arm,steps=[180,49,48,24],code=io.sha(Path(__file__)),
        baseline=io.sha(Path(k.__file__)),model=k.base.FILES,raft=k.SHA,da3=k.base.UPSTREAM_SHA,work=[522,696])
    stamp=d/'complete.json'
    if (d/'request.json').exists():
        assert io.read(d/'request.json')==ident
        if stamp.exists():
            rec=io.read(stamp);assert rec['identity']==ident
            for key,h in rec['files'].items():io.verified(d/key,h)
            return
    else:io.put(d/'request.json',ident)
    t0=sync();w,summary,peak=estimate(arm,trip,model,api,net,d);t1=sync()
    print('DENSE42',n,arm,int(w['keep'].sum()),flush=True)
    f,rec=sense.seal(n,'high',ARMS[arm])
    with np.load(f/'output.npz') as saved:
        for key in ['z','center','keep','K','E']:assert np.array_equal(saved[key],w[key]),key
    io.put(d/'repeat.json',dict(sealed=io.sha(f/'sealed.json'),match=['z','center','keep','K','E']))
    a=k.movement(w,'K',d,ident);t2=sync()
    field,counts,tests=surface(trip,w,a,d);t3=sync()
    obj=k.points.cuda(k.points.read(d/'field.npz'));z=[]
    for i,(kk,e) in enumerate(zip(w['K'],w['E'])):
        io.npz_atomic(d/f'camera{i}.npz',K=kk,w2c=e,hw=np.array([522,696]))
        z.append(arr(k.points.rays(obj,kk,e,522,696)['z']))
    Z=np.stack(z);io.npz_atomic(d/'median.npz',z=Z,K=w['K'],E=w['E'])
    mesh=k.write_mesh(d/'surface.ply',k.grid(w,Z));t4=sync()
    files={str(p.relative_to(d)):io.sha(scoped(p)) for p in d.rglob('*') if p.is_file() and p!=stamp}
    io.put(stamp,dict(identity=ident,name=name,mode='K',field=field,mesh=mesh,summary=summary,files=files,
       measurement=counts,tests=tests,field_s=t3-t,total_s=sync()-t,peak=max(peak,torch.cuda.max_memory_allocated()),
       timing=dict(io=t0-t,front=t1-t0,move=t2-t1,surface=t3-t2,mesh=t4-t3),video=0))
    print('DENSITY42',n,arm,field['count'],mesh['vertices'],round(t4-t,3),flush=True)

def analyze(ns,action):
    from . import r42_serve as serve,r42_views as views,r42_geo as geo,r42_cache as pack
    oldsrc=serve.src;oldbranch=serve.extended
    def source(n,key):
        if key in ARMS:return root42()/'density'/key/f'scan{n}/K'
        return oldsrc(n,key)
    def branch(n,key):
        if key not in ARMS:return oldbranch(n,key)
        d=source(n,key);r=io.read(d/'complete.json');assert r['name']==f'scan{n}'
        assert r['identity']['arm']==key and r['field']['count']==3*696*522
        return io.verified(d/'surface.ply',r['mesh']['sha']),geo.root()/f'scan{n}'/key/'output'
    precise()
    with patch.object(serve,'src',source),patch.object(serve,'extended',branch),patch.object(geo,'branch',branch):
        for n in ns:
            if action=='views':views.run(n,list(ARMS))
            else:
                zones=geo.Zones(n)
                for key in ARMS:
                    geo.evaluate(n,key,zones)
                    pack.pack(n,key,undo=action=='unpack')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=DEV)
    p.add_argument('--action',required=True,choices=['predict','views','score','unpack'])
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    assert __debug__ and os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    if a.action=='predict':
        model,api,_=k.setup();net=k.getnet()
        for n in a.scan:
            for arm in ARMS:run(n,arm,model,api,net)
    else:analyze(a.scan,a.action)
