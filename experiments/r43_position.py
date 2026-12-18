"""R43C. A true 2 x 2 experiment in position / extinction budgets.

Use exactly the frozen 180-step parameters as one position level. Regenerate
and verify the original front tensors, including the context basis. Share the
post-motion source measurements for the 48 and 96 step extinction arms.
The longer optimizers keep normalized schedule endpoints. No evaluation inputs.
"""
import argparse,sys,math,os,time,json,gc,csv
from math import pi,cos
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from . import r43_record as rec,r43_submit as sub,r43_points as sh,r43_equiv as eq
from . import r41_triplet as k,r39_field as scene,r34_risk as risk,r23_fit
from .r34_risk import operator,LOSSES,direct34
from .r32_motion import T,arr,precise

def seconds():torch.cuda.synchronize();return time.monotonic()
def proof():return rec.metadata(__file__,k.__file__,scene.__file__,risk.__file__,r23_fit.__file__)
def store(d,v):
    with rec.produce(d) as f:np.savez(f,**v)
def read_np(d):
    with np.load(d,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def small(s):return json.loads(json.dumps(s,default=lambda o:o.item()))
def complete(d,q,**obj):
    files=[f for f in d.rglob('*') if f.is_file() and f.name!='verified.json' and 'ptx' not in f.parts]
    v=rec.seal(d,q,files,**small(obj));rec.verify(d,q)
    return v

def front(n,tag,network):
    path,parent=rec.parent(n,'K')
    d=rec.path('43C-front-'+tag,n,'K')
    manifest=rec.match(Path(os.environ['R41'])/'handoff/inputs'/f'scan{n}.json',parent['identity']['manifest'])
    req=dict(scan=n,source=rec.sha(manifest),replay=parent['inputs'],steps=8,**proof())
    name,trip,_=k.read_inputs(manifest);assert name==f'scan{n}'
    if (d/'verified.json').exists():
        rec.verify(d,req)
    else:
        rec.put(d/'request.json',req)
        if not network:
            model,api,_=k.setup()
            network.update(model=model,api=api,net=k.getnet())
        k.reset39();t=seconds()
        w,info,peak=k.estimate(trip,network['api'],network['model'],network['net'],'K',d)
        dt=seconds()-t
        compare={u:k.rawsha(w[u])==h for u,h in parent['inputs'].items()}
        assert len(compare)==8 and all(compare.values()),compare
        assert all(isinstance(x,np.ndarray) and x.dtype!=object for x in w.values())
        store(d/'frontend.npz',w)
        complete(d,req,seconds=dt,peak=peak,checks=compare)
        print('FRONT43',n,dt,compare,flush=True)
    w=read_np(d/'frontend.npz')
    for u,h in parent['inputs'].items():assert k.rawsha(w[u])==h
    return path,parent,trip,w,rec.sha(d/'verified.json')

def movement(n,tag,N,context):
    assert N in (180,360)
    src,parent,trip,w,receipt=context
    d=rec.path('43C-motion-'+tag,n,'Pos'+str(N))
    req=dict(scan=n,input=receipt,steps=N,seed=601,frozen180=parent['files']['Atlas/state.npz'],**proof())
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',req);precise();k.reset39();torch.cuda.reset_peak_memory_stats()
        t=seconds()
        if N==180:
            prev=read_np(rec.match(src/'Atlas/state.npz',req['frozen180']))
            a=dict(z=arr(T(w['center'])+.001*T(prev['delta'])),rgb=prev['rgb'])
        else:
            original=r23_fit.train;calls=[]
            def longer(m,folder,arm,steps,prior):
                assert steps==180 and arm=='Atlas'
                calls.append(1)
                return original(m,folder,arm,N,prior)
            with patch.object(r23_fit,'train',longer):a=k.movement(w,'K',d,req)
            assert len(calls)==1 and rec.read(d/'Atlas/done.json')['identity']['steps']==N
        t1=seconds()
        with torch.no_grad():
            K,E,img,_=trip;im=T(np.stack(img))/255.
            m=k.measure39(0,w,T(K),im,T(a['z']))
            tr=[];new,y,mask,counts=k.refine39(0,w,a,m,tr)
            rec.table(d/'remeasure.csv',tr)
            data=dict(z=arr(new),target=arr(y),mask=arr(mask))
            store(d/'fixed.npz',data)
        t2=seconds()
        complete(d,req,position_seconds=t1-t,remeasure_seconds=t2-t1,counts=counts,
                 z=k.rawsha(data['z']),target=k.rawsha(data['target']),mask=k.rawsha(data['mask']),
                 peak=torch.cuda.max_memory_allocated())
        print('MOVE43',n,N,round(t1-t,4),round(t2-t1,4),int(mask.sum()),flush=True)
    v=rec.verify(d,req)
    x=read_np(d/'fixed.npz')
    assert all(k.rawsha(x[f])==v[f] for f in x)
    return x,rec.sha(d/'verified.json')

# R34 Risk4 optimizer with the same start and end rates; 96 steps rather than 48.
def extended_fit(n,e,bank,x0,arm,history):
    bound=arm=='Bound'
    mode=None if bound else LOSSES.index(arm[:-1])
    weight=8. if bound else float(arm[-1])
    def energy(x,grad):
        g=x-x0
        value=.5*g.square().sum()
        for q in bank:
            t=q['mix'];a=torch.lerp(x[0],x[1],t).clamp(0.,.86)
            r=operator(e,q,'z',a,a,a,8. if bound else 0.,2.,2)
            value+=.5*r[:,3].sum()
            u=torch.zeros_like(a)
            if grad:operator(e,q,'z',a,u,a,8. if bound else 0.,2.,0)
            if not bound:
                v=direct34(e,q,mode,a,u,weight,grad)
                value+=v[:,0].sum()
            if grad:
                g[0]+=(1.-t)*u;g[1]+=t*u
        return float(value/x0.numel()),g
    x=x0.clone();m=torch.zeros_like(x);v=m.clone()
    high=float('inf');best=x.clone();at=-1
    for step in range(97):
        b,g=energy(x,step<96)
        assert math.isfinite(b)
        if step==0:init=b
        if b<high:best=x.clone();high=b;at=step
        if step in (0,1,4,8,16,24,32,40,48,56,64,72,80,88,96):
            history.append(dict(scan=n,arm=arm,iteration=step,loss=b,initial=init,best=high,chosen=at,
                delta=float((x-x0).abs().mean()),low=float(x[0].mean()),high=float(x[1].mean())))
        if step==96:break
        m.mul_(.9).add_(g,alpha=.1)
        v.mul_(.999).addcmul_(g,g,value=.001)
        lr=.035*(.55+.45*cos(pi*step/95.))
        step_size=lr/(1.-.9**(step+1))
        x.addcdiv_(m,(v/(1.-.999**(step+1))).sqrt_().add_(1.e-8),value=-step_size).clamp_(0.,.86)
    assert high<=init and at>=0
    return best,dict(initial=init,loss=high,chosen_op=at,delta=float((best-x0).abs().mean()))

def result_path(n,tag,name):
    return rec.path('43C-geometry-'+tag,n,name)
@torch.no_grad()
def solve(n,tag,N,M,context,data,latch):
    assert M in (48,96)
    src,parent,trip,w,receipt=context
    name=f'P{N}O{M}';d=result_path(n,tag,name)
    req=dict(scan=n,model=name,position=N,optical=M,color='legacy 24',position_proof=latch,
             front=receipt,parent=parent['field']['sha'],**proof())
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE43',n,name);return
    rec.put(d/'request.json',req);precise();k.reset39();torch.cuda.reset_peak_memory_stats()
    start=seconds();K,E,img,_=trip;im=T(np.stack(img))/255.
    views=dict(full=[(k.calibration(ki,e,*im.shape[1:3]),x) for ki,e,x in zip(arr(T(K)),E,im)],std=k.cameras(w))
    engine=k.Device(d,k.PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=k.verify34(engine);files={}
    selected=risk.fit_w if M==48 else extended_fit
    with patch.object(scene,'fit_w',selected):
        z=scene.solve39(0,'field',w,data,engine,views,d,files)
    assert z['trace'][-1]['iteration']==M and z['state']['count']==3*672*504 and len(z['export'])==3
    k.emit34(d,[z['rate']],z['checks'],z['trace'],z['paint'],z['source'],z['export'])
    dt=seconds()-start
    mesh=k.export(d,w)
    stop=seconds();assert mesh['vertices']>0
    field=sh.read(d/'field.npz');p=sh.read(src/'field.npz')
    shifts=np.linalg.norm(field['xyz'].astype('f8')-p['xyz'],axis=1)*1000.
    check=dict(xyz_mean=float(shifts.mean()),xyz_max=float(shifts.max()),p95=float(np.quantile(shifts,.95)),
               opacity_change=float(np.abs(field['axis']-p['axis']).mean()),mesh_equal=mesh['sha']==parent['mesh']['sha'])
    if M==96:
        first=result_path(n,tag,f'P{N}O48');q=rec.verify(first)
        assert q['request']['position_proof']==latch
        a=sh.read(first/'field.npz')
        assert all(np.array_equal(a[k0],field[k0]) for k0 in ('xyz','quat','scale','reference'))
    if N==180:assert check['xyz_mean']<=.1,check
    complete(d,req,field=z['state'],mesh=mesh,checks=check,peak=torch.cuda.max_memory_allocated(),
             optical_seconds=dt,mesh_seconds=stop-start-dt,geometry=sh.geo_digest(field),rate=z['rate'])
    print('GEOMETRY43',n,name,round(check['xyz_mean'],7),round(check['opacity_change'],7),
          z['rate']['chosen_op'],z['rate']['chosen'],mesh['vertices'],round(dt,4),flush=True)

def candidates(n,a,args,base):
    assert a=='K';rows={}
    for N in (180,360):
        for M in (48,96):
            name=f'P{N}O{M}';d=result_path(n,args.bank,name)
            proof,v=sub.submission(d);q=v['request']
            assert q['parent']==base['field'] and q['model']==name and q['scan']==n
            assert v['field']['sha']==v['files']['field.npz'] and v['mesh']['sha']==v['files']['surface.ply']
            rows[name]=dict(**proof,mode='full',scan=n,method=name,file=sub.rel(d/'field.npz'),
                sha=v['field']['sha'],mesh=sub.rel(d/'surface.ply'),mesh_sha=v['mesh']['sha'],
                elapsed=v['optical_seconds'],peak=v['peak'],degree=1,full=None,std=v['rate']['psnr'])
    return rows,{}
def selfcheck():
    import inspect,ast
    # Normalize only the declared iteration count, logger cadence and schedule.
    src=inspect.getsource(extended_fit).replace('def extended_fit','def fit_w').replace('range(97)','range(49)')
    src=src.replace('step<96','step<48').replace('step==96','step==48').replace('step/95.','step/47.')
    src=src.replace('48,56,64,72,80,88,96)','48)')
    assert ast.dump(ast.parse(src))==ast.dump(ast.parse(inspect.getsource(risk.fit_w)))
    for n in rec.DEV:
        d,q=rec.parent(n,'K')
        z=read_np(rec.match(d/'Atlas/state.npz',q['files']['Atlas/state.npz']))
        assert z['delta'].shape==(3,504,672) and np.isfinite(z['delta']).all()
        assert np.isfinite(z['rgb']).all()
        print('POSITION_INPUT43',n,int(z['delta'].size),flush=True)
    print('EXTINCTION43 identical update, only the declared budgets and logging cadence differ')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['fit','seal','check']);p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV)
    p.add_argument('--tag',default='position');p.add_argument('--bank',default='p1');p.add_argument('--rank',default='support')
    args=p.parse_args();args.aperture='K'
    if args.action=='check':selfcheck();return
    if args.action=='seal':sub.lock(args,candidates);return
    assert args.scan and len(set(args.scan))==len(args.scan)
    network={}
    for n in args.scan:
        context=front(n,args.bank,network)
        for N in (180,360):
            data,latch=movement(n,args.bank,N,context)
            for M in (48,96):
                solve(n,args.bank,N,M,context,data,latch);gc.collect();torch.cuda.empty_cache()
            del data
        del context
if __name__=='__main__':main()
