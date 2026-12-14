"""Predeclared amplitude-matched and one-pass controls on the frozen K / N frontend.
The real-bounded chart, two-way photo rematching, optical fit and appearance
readout are shared. No scan labels or evaluation cameras are used for optimization.
"""
from .r41_state import *
from .r39_motion import Motion32,r22_fit,r23_fit,patch,F
from .r39_measure import load39photos,measure39,refine39
from .r39_field import solve39,capture39,Device,PROGRAM_W,verify34,emit34

ARMS41=['Magnitude','ShiftSign','Single']

def transformed(modes,key,z,center):
    if key=='Magnitude':x=modes.abs()
    elif key=='ShiftSign':
        rolled=modes.roll((modes.shape[-2]//2,modes.shape[-1]//2),dims=(2,3))
        x=torch.where(rolled<0,-modes.abs(),modes.abs())
    else:
        assert key=='Single'
        x=((z-center)*1000.).clamp(-15.9,15.9)[:,None].expand(-1,3,-1,-1).contiguous()
    if key!='Single':
        assert torch.equal(modes.abs(),x.abs())
    assert x.shape==modes.shape and torch.isfinite(x).all()
    return x

def movement(n,w,lite,d,files,lock,arms,steps=180):
    precise();torch.manual_seed(601);np.random.seed(601)
    x=T(w['center']);rows=[];states={}
    cfg=dict(w,Z={'base':arr(x)})
    directions=np.ascontiguousarray(w['basis'].transpose(1,0,2,3))*.001+w['z'][None]
    with patch.object(r22_fit,'views',return_value=(cfg,directions,None,None,None)):
        m=Motion32(n,'base')
    orig=m.modes.clamp(-15.9,15.9)
    m.bound=(T(w['low']),T(w['high']));m.gate=T(w['keep'])
    m.goal=(T(w['z'])*(.001*T(w['delta'])).exp()-m.z)*1000
    assert (m.bound[0]<=0).all() and (m.bound[1]>=0).all()
    for key in arms:
        torch.manual_seed(601);np.random.seed(601)
        M=transformed(orig,key,T(lite['z']),T(lite['center']))
        m.baseline_modes=M
        ctx=dict(initial=lock,code=io.sha(Path(__file__)),steps=steps,arm=key,mode='atlas')
        with patch.dict(r23_fit.ARMS,{key:('atlas','none','all')}),patch.object(r23_fit,'coupling',lambda m,o,d,j:d.new_zeros(())):
            r23_fit.train(m,d,key,steps,ctx)
        done=io.read(d/key/'done.json');files[key+'/done.json']=io.sha(d/key/'done.json')
        for rel,h in done['files'].items():
            io.verified(d/key/rel,h);files[key+'/'+rel]=h
        with np.load(d/key/'state.npz',allow_pickle=False) as a:
            delta=T(a['delta']);geo=T(a['geo'])
            states[key]=dict(z=arr(x+.001*delta),rgb=a['rgb'])
        with torch.no_grad():
            assert geo.shape==(3,3,16,21)
            req=.5*(M*F.interpolate(geo,size=m.size,mode='bilinear',align_corners=False).tanh()).sum(1)
            torch.testing.assert_close(req.clamp(*m.bound),delta,rtol=.0001,atol=.0001)
            a=delta.abs();rad=.5*M.abs().sum(1);ref=.5*orig.abs().sum(1)
            rows.append(dict(scan=n,arm=key,steps=steps,seconds=done['seconds'],mean=float(a.mean()),
                p95=float(a.quantile(.95)),hit=int((abs(delta-req)>1.e-5).sum()),maximum=float(a.max()),
                radius=float(rad.mean()),radius_ref=float(ref.mean()),max_diff=float((rad-ref).abs().max()),
                sign_changes=int((M*orig<0).sum()),entries=M.numel(),controls=geo.numel()))
            table(d/'motion.csv',rows)
    return states

@torch.no_grad()
def after(n,src,w,states,d,files,lock,keys):
    trip=load39photos(n,src)
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    views=capture39(n,w,src)
    e=Device(d,PROGRAM_W,('collect','pick','lines','solve','direct34'))
    tests=verify34(e)
    identity=dict(lock=lock,keys=keys,code=io.sha(Path(__file__)),solver='Risk4')
    models={};rows=[];traces=[];rates=[];checks=[];paint=[];sources=[];trace=[];probes=[]
    for key in keys:
        path=d/(key+'-stage.json');a=states[key];z=T(a['z'])
        if path.exists():
            q=io.read(path);assert q['identity']==identity
            io.verified(d/(key+'.npz'),q['state']['sha']);files[key+'.npz']=q['state']['sha']
        else:
            torch.cuda.synchronize();t=time.monotonic()
            p=measure39(n,w,K,im,z);torch.cuda.synchronize();t1=time.monotonic()
            tr=[];new,y,mask,counts=refine39(n,w,a,p,tr)
            torch.cuda.synchronize();t2=time.monotonic()
            dv=(new-z).abs()*1000.
            row=dict(scan=n,arm=key,measure=t1-t,solve=t2-t1,**counts,cycles=int(p['cycle_valid'].sum()),
                    total=int(mask.sum()),mean=float(dv.mean()),p95=float(dv.quantile(.95)))
            inp=dict(z=arr(new),target=arr(y),mask=arr(mask))
            del p
            q=solve39(n,key,w,inp,e,views,d,files)
            q.update(identity=identity,measure=row,solver=[dict(arm=key,**v) for v in tr])
            io.put(path,q)
        files[path.name]=io.sha(path);models[key]=q['state'];rates.append(q['rate'])
        checks+=q['checks'];sources+=q['source'];paint+=q['paint'];trace+=q['trace'];probes+=q['export']
        rows.append(q['measure']);traces+=q['solver']
        table(d/'solver.csv',traces);table(d/'measured.csv',rows)
        emit34(d,rates,checks,trace,paint,sources,probes)
        print('FIELD41',n,key,q['measure']['total'],q['rate']['actual'],q['rate']['cert'],flush=True)
    return models,tests

def train41(n,tag,src,cheap,lock):
    if saved41(n,tag,lock,ARMS41):return
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    d=out41(n,tag);files={}
    w=get39(n,src,'evidence');lite=get39(n,cheap,'evidence')
    assert 'basis' not in lite and receipt39(n,cheap)[1]['network']==1 and receipt39(n,src)[1]['network']==8
    shared='K E z rgb keep delta center low high'.split()
    for k in shared:assert np.array_equal(w[k],lite[k]),(n,k)
    print('EQUAL41',n,shared,flush=True)
    states=movement(n,w,lite,d,files,lock,ARMS41)
    models,tests=after(n,src,w,states,d,files,lock,ARMS41)
    finish41(n,tag,d,files,__file__,tic,arms=ARMS41,lock=lock,states=models,type='packed',src=src,cheap=cheap,
             tests=tests,equal=shared,loss='Risk4',video=0)

if __name__=='__main__':
    a,ns=args41();torch.set_num_threads(2);cv2.setNumThreads(1)
    src=root39(ns[0],'K')+'Input';cheap=root39(ns[0],'N')+'Input'
    lock=freeze41([src,cheap],ns)
    for n in a.scan:train41(n,a.out,src,cheap,lock)
