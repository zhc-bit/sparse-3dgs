"""Time-controlled replication. A timed warm 180-step feedback vs the
original serial trajectory, stopped at a complete camera triple. A separate
cold end-to-end comparison is reserved for R52. No held-out data read here."""
from r50_half import *
import r50_apply as P,r50_feedback as L,r50_half as A
VERSION_T=sha(Path(__file__).resolve())
CLOCKROOT=J/'results/50Time'
CTAGS=['Cross','Timed']
@torch.no_grad()
def feedback(w,trip,m,ctx):
    t=N.sync();s=object.__new__(L.Session)
    s.w=w;s.m=m;s.dev=m.z.device;s.g=ctx[2].detach()
    s.raw,s.delta=L.state(m,s.g);s.z=m.z+.001*s.delta
    assert torch.equal(s.delta,ctx[0]()[0])
    K0,e,img,_=trip;bank={};fun=rm.stack_33
    def reads(ww,pairs):bank.update(pairs);return fun(ww,pairs)
    with patch.object(rm,'stack_33',reads):
        measured=k.measure39(0,w,T(K0),T(np.stack(img))/255.,s.z,49,7)
    ti=N.sync()
    # Materialize only proposal data for each fold, then validate on the held pair.
    s.split=lambda edges:{(i,j):(v['d'],v['cycle']) for (i,j),v in bank.items() if edge(i,j) in edges}
    s.anchor=T(w['keep']).bool();s.old=T(w['z'])*torch.exp(.001*T(w['delta']))*1000.
    s.s=L.stencil(s.dev)
    s.first=(1.-L.expand(s.g).tanh().square())*.5*m.modes
    s.geom={(i,j):L.grid_33(w,T(w['K']),s.z,i,j) for i,j in permutations(range(3),2)}
    updates=[];accept=[];eligible=[]
    for held in EDGES:
        p=s.split([e for e in EDGES if e!=held])
        step,attempt,conf=s.forward(p,held)
        ok,can,x=s.validate(s.split([held]),step,attempt,held)
        updates.append(step);accept.append(ok);eligible.append(can)
    choice=torch.stack(accept).reshape(3,3,1,16,21)
    move=(torch.stack(updates)*choice).sum(0)/choice.sum(0).clamp_min(1.)
    guard=s.guard(move,s.split(EDGES))
    if guard['admit']:ctx[2].add_(move)
    t2=N.sync()
    return dict(read=ti-t,feedback=t2-ti,eligible=int(torch.stack(eligible).sum()),votes=int(choice.sum()),
         direct=int(measured['cycle_valid'].sum()),guard=guard)
def run_clock(w,trip,arm,nominal,stop=None):
    assert (stop is None)==(arm=='Cross')
    k.precise();k.reset39()
    start=N.sync();m=model(w);ctx=controller(m);setup=N.sync()-start
    state,pars,geo,paint,opt=ctx
    end=180 if arm=='Cross' else 540;h=180 if arm=='Cross' else nominal
    log=[];action=None
    for i in range(end):
        if i==0:begin=N.sync()
        if arm=='Cross' and i==90:action=feedback(w,trip,m,ctx)
        j=i%3;opt.zero_grad(set_to_none=True)
        rate=.045*(.1+.9*(1+math.cos(math.pi*min(i,h)/h))*.5)
        for par in opt.param_groups:par['lr']=rate
        d,c,pen=state()
        o=F23.render(m.camera[j],*m.bundle(d,c,j,False))
        ok=m.visible[False,j]
        loss=F23.loss_image(o['rgb'],m.rgb[j],ok)
        drop=((m.reference[False,j]-o['alpha']).relu()*ok).sum()/ok.sum()
        (loss+pen+.05*drop).backward()
        g=torch.nn.utils.clip_grad_norm_([p['params'][0] for p in pars],.05,error_if_nonfinite=True)
        opt.step()
        if j==2:
            elapsed=N.sync()-begin
            log.append(dict(iteration=i+1,seconds=elapsed,photo=float(loss),rate=rate,grad=float(g)))
            if stop is not None and elapsed*(1.+1.5/(i+1))>=stop:break
    else:assert stop is None
    with torch.no_grad():
        delta,col,_=state()
        assert torch.isfinite(delta).all() and delta.abs().max()<=24.0001
        data=dict(z=arr(m.z+.001*delta),delta=arr(delta),geo=arr(geo))
    return data,log,dict(setup=setup,goal=stop,seconds=elapsed,steps=i+1,update=action)
def one(n,group,root,jpin):
    a=A.loc(n);d=root/I.rel(n)
    proof=R.verify(a);w,_=original(n,None);assert B.sig(w)==proof['w']
    trip,cfg,t=G.rawtrip(n)
    nominal=P.getbudget(group,[n])[str(n)]['steps']
    req=dict(scan=n,program=VERSION_T,input=sha(a/'verified.json'),group=group,policy=jpin,nominal=nominal,seed=601,
        profile=cfg['profile'] if t else D.identity(),unit=float(cfg.get('unit',1.)),backend=B.PROGRAM)
    if (d/'sealed.json').exists():
        header=read(d/'sealed.json');assert header['request']==req
        for a0,pin in header['cells'].items():R.match(d/a0/'verified.json',pin);R.verify(d/a0)
        return
    R.put(d/'request.json',req)
    log={};cells={};times=[];stop=None;materials={}
    # Finish both motion runs back-to-back before running any expensive optical step.
    for tag in CTAGS:
        b=d/('move-'+tag);ident=dict(req,arm=tag)
        if (b/'verified.json').exists():v=R.verify(b,ident);data=load(b/'motion.npz')
        else:
            data,events,meta=run_clock(w,trip,tag,nominal,stop)
            R.table(b/'clock.csv',events);save(b/'motion.npz',**data)
            v=R.seal(b,ident,B.allfiles(b),**meta);R.verify(b,ident)
        if tag=='Cross':stop=v['seconds']
        else:assert v['goal']==stop
        log[tag]=v;materials[tag]=data
    ratio=log['Timed']['seconds']/stop
    print('WALL',n,nominal,log['Timed']['steps'],round(stop,5),round(ratio,5),abs(ratio-1)<=.05,flush=True)
    for tag in CTAGS:
        q=d/('snapshot-'+tag)
        data,support,obs=P.final_measure(trip,w,materials[tag],q,dict(req,tag=tag))
        sub=dict(req,cell=tag,motion=sha(d/('move-'+tag)/'verified.json'),snapshot=sha(q/'verified.json'))
        with G.profile(cfg,t):cell=B.field(trip,w,data,d/tag,sub)
        tm=log[tag];total=tm['seconds']+tm['setup']+obs['measure']+obs['solve']+cell['time']['mesh']
        times.append(dict(scan=n,tag=tag,steps=tm['steps'],seconds=tm['seconds'],total=total,common=total-tm['seconds'],ratio=ratio))
        cells[tag]=sha(d/tag/'verified.json')
        print('CLOCK_FIELD',n,tag,round(total,4),flush=True)
    R.table(d/'time.csv',times);R.put(d/'sealed.json',dict(request=req,cells=cells,ratio=ratio,time=sha(d/'time.csv')))
def main(group):
    init();k.precise();k.reset39();ns=seq(group)
    base=CLOCKROOT if group!='eth' else J/'results/50TimeETH'
    protocol=dict(program=VERSION_T,group=group,scans=ns,arms=CTAGS,app=P.VERSION_C,prefix=A.VERSION,proposal=L.PROG,
        expected='exclusive CUDA process, warm initialization; full 90+read+fold+90 as the duration, identical original photometric law in timed branch. Check every 3 steps, cosine horizon from source timings then hold minimum LR. No retry based on scores.',
        common='identical setup, terminal remeasure, optics and mesh are timed separately. IO, verification and host queue time excluded.',
        data=sha(A.ROOT/(group+'-sealed.json')),reference=sha(L.BROOT/(group+'-sealed.json')),root=PIN)
    f=base/(group+'.json');R.put(f,protocol)
    # Warm up branches to exclude one-time CUDA setup and driver costs. No validation lookup.
    w,_=original(ns[0],None);trip,cfg,t=G.rawtrip(ns[0])
    _,_,stamp=run_clock(w,trip,'Cross',180);print('WARM',group,stamp['seconds'],flush=True)
    for n in ns:
        one(n,group,base,sha(f));gc.collect()
    se={str(n):sha(base/I.rel(n)/'sealed.json') for n in ns};R.put(base/(group+'-sealed.json'),se)
    if group=='eth':R.put(base/'sealed.json',se)
    print('LOCK_CLOCK',group,len(ns)*2,sha(base/(group+'-sealed.json')),flush=True)
if __name__=='__main__':
    for group in sys.argv[1:]:main(group)
