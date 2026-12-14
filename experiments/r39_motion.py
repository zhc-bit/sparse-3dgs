"""R39B. Matched camera comparison of bounded ray deformation bases."""
from .r39_state import *
from .r32_motion import Motion32,r22_fit,r23_fit,patch
from torch.nn import functional as F
MODES39=dict(Cross='none',Atlas='atlas',Roll='fake',Free='free')
def motion39(n,src,tag,lock,arms,steps=180):
    if saved39(n,tag,lock,arms):return
    precise();torch.manual_seed(601);np.random.seed(601)
    torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    w=get39(n,src,'evidence');x=T(w['center']);d=out39(n,tag);files={};rows=[]
    cfg=dict(w,Z={'base':arr(x)})
    directions=np.ascontiguousarray(w['basis'].transpose(1,0,2,3))*.001+w['z'][None]
    with patch.object(r22_fit,'views',return_value=(cfg,directions,None,None,None)):
        m=Motion32(n,'base')
    m.baseline_modes=m.modes.clamp(-15.9,15.9)
    m.bound=(T(w['low']),T(w['high']));m.gate=T(w['keep'])
    m.goal=(T(w['z'])*(.001*T(w['delta'])).exp()-m.z)*1000
    assert (m.bound[0]<=0).all() and (m.bound[1]>=0).all()
    for key in arms:
        mode=MODES39[key]
        if mode=='none':
            rows.append(dict(scan=n,arm=key,steps=0,seconds=0.,mean=0.,p95=0.,hit=0,maximum=0.))
            continue
        ctx=dict(initial=lock[src][str(n)],code=io.sha(Path(__file__)),steps=steps,arm=key,mode=mode)
        with patch.dict(r23_fit.ARMS,{key:(mode,'none','all')}),patch.object(r23_fit,'coupling',lambda m,o,d,j:d.new_zeros(())):
            r23_fit.train(m,d,key,steps,ctx)
        done=io.read(d/key/'done.json');files[key+'/done.json']=io.sha(d/key/'done.json')
        for rel,h in done['files'].items():
            io.verified(d/key/rel,h);files[key+'/'+rel]=h
        with np.load(d/key/'state.npz',allow_pickle=False) as a:
            delta=T(a['delta']);geo=T(a['geo'])
        with torch.no_grad():
            M=m.baseline_modes
            if mode=='fake':M=M.roll((m.size[0]//2,m.size[1]//2),dims=(2,3))
            if mode=='free':M=torch.ones_like(M)*12.
            req=.5*(M*F.interpolate(geo,size=m.size,mode='bilinear',align_corners=False).tanh()).sum(1)
            torch.testing.assert_close(req.clamp(*m.bound),delta,rtol=.0001,atol=.0001)
            a=delta.abs()
            rows.append(dict(scan=n,arm=key,steps=steps,seconds=done['seconds'],mean=float(a.mean()),
                p95=float(a.quantile(.95)),hit=int((abs(delta-req)>1.e-5).sum()),maximum=float(a.max())))
        table(d/'motion.csv',rows)
    finish39(n,tag,d,files,__file__,t,arms=arms,lock=lock,src=src,steps=steps)
def state39(n,w,tag,key):
    if key=='Cross':return dict(z=w['center'],rgb=w['rgb'].astype('f4')/255.)
    a=get39(n,tag,key+'/state')
    return dict(z=arr(T(w['center'])+.001*T(a['delta'])),rgb=a['rgb'])
if __name__=='__main__':
    a,ns=args39(['src']);torch.set_num_threads(2);cv2.setNumThreads(1)
    lock=freeze39([a.src],ns)
    for n in a.scan:motion39(n,a.src,a.out,lock,list(MODES39))
