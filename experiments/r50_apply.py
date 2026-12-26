"""50C predictions. Immutable prefix, independent suffixes and refits. No scoring camera access."""
import r50_half as A,r50_feedback as L
from r50_half import *
import statistics as stats
ROOT50=J/'results/50C'
ALT=J/'results/50CETH'
VERSION_C=sha(Path(__file__).resolve())
TAGS=['F0','F4','F1','F2','F3','uniform','shuffle','F6','noRGB']
SIMPLE=['F1','F2','F3']
def plan(group):
    if group=='dev':return TAGS
    assert group in ['six','eth']
    x=read(ROOT50/'decision.json')
    assert x['simple'] in SIMPLE and x['dev']==sha(ROOT50/'dev-sealed.json')
    return ['F0','F4',x['simple'],'F6']
def path(n):
    return (ROOT50 if isinstance(n,int) else ALT)/I.rel(n)
def getbudget(group,ns):
    result={}
    for n in ns:
        q=read(A.loc(n)/'verified.json');f=read(L.BROOT/I.rel(n)/'verified.json')
        s=q['timing']
        cost=s['measure']+f['feedback_s']
        overhead=3*round((90*cost/s['train'])/3)
        result[str(n)]=dict(steps=180+max(3,overhead),seconds=cost,per_step=s['train']/90)
        assert result[str(n)]['steps']<=540
    return result
def resume(w,a,tag,updates,readout,next_steps,sub,r):
    req=dict(r,stage='motion',tag=tag)
    if (sub/'verified.json').exists():
        pv=R.verify(sub,req);return load(sub/'motion.npz'),pv
    R.put(sub/'request.json',req)
    k.precise();k.reset39();torch.cuda.reset_peak_memory_stats()
    start=N.sync();m=model(w);modes=m.modes
    extra=0.;offset=None;origin=None;intervention={}
    if tag in ('F6','noRGB'):
        steps=next_steps if tag=='F6' else 180
        ctx=controller(m,colour=tag!='noRGB');first=0
        pre=0.
    else:
        steps=180;first=90
        ctx,mid=unseal(a,m);pre=read(a/'verified.json')['timing']['train']
        if tag in ('F4','F3','uniform','shuffle'):
            with torch.no_grad():
                trial=T(updates[tag])
                ctx[2].add_(trial)
                after=ctx[0]()[0]
                assert torch.equal(after,L.state(m,ctx[2])[1])
                extra=float((after-T(mid['delta'])).abs().double().sum())
                intervention=dict(geo=arr(ctx[2]),delta=arr(after),z=arr(m.z+.001*after))
        elif tag=='F2':
            # Carry one bounded, fixed local correction through the remaining
            # original controller. Recompute all chart footprints at the new anchor.
            with torch.no_grad():
                tr=[];t0=N.sync()
                r0=T(readout['d']);ok=T(readout['motion'])
                step=rm.solve_chart(0,w,mid,r0,ok,False,tr)[0]
                base=T(mid['delta']);origin=(base+step).clamp(*m.bound)
                offset=origin-base
                corrected=m.z+.001*origin
                m=model(w,arr(corrected));m.modes=modes
                ctx,again=unseal_f2(a,m,base)
                extra=N.sync()-t0
                intervention=dict(step=arr(step),z=arr(corrected),delta=arr(origin),fixed=arr(offset))
            R.table(sub/'local.csv',tr)
        else:assert tag=='F0'
    begin=N.sync()
    d,rows,trace=train(m,ctx,first,steps,steps,tag,offset=offset,origin=origin)
    end=N.sync()
    z=T(w['center'])+.001*d
    assert torch.isfinite(z).all() and (z>.01).all()
    out=dict(z=arr(z),delta=arr(d),geo=arr(ctx[2]))
    save(sub/'motion.npz',**out)
    if intervention:save(sub/'action.npz',**intervention)
    R.table(sub/'training.csv',rows);R.table(sub/'trace.csv',trace)
    pv=R.seal(sub,req,B.allfiles(sub),parent_time=pre,train_s=end-begin,wall_setup=begin-start,
        extra=extra,steps=steps,from_step=first,geometry=int(ctx[2].numel()),temporary=int(ctx[3].numel()) if ctx[3] is not None else 0,
        xyz=k.rawsha(out['z']),peak=torch.cuda.max_memory_allocated(),move=B.dist(out['delta']))
    R.verify(sub,req);return out,pv
def unseal_f2(a,m,base):
    ck=torch.load(a/'adam90.pt',map_location='cuda',weights_only=True)
    assert ck['identity']==read(a/'verified.json')['request']
    ctx=controller(m,ck=ck)
    assert torch.equal(ctx[0]()[0],base)
    return ctx,None
@torch.no_grad()
def final_measure(trip,w,mv,d,r):
    req=dict(r,movement=k.rawsha(mv['z']))
    if (d/'verified.json').exists():return load(d/'update.npz'),load(d/'support.npz'),R.verify(d,req)
    R.put(d/'request.json',req)
    k.precise();K0,E,img,_=trip
    images=T(np.stack(img))/255.;z=T(mv['z']);bank={};fun=rm.stack_33
    def keep(ww,pairs):
        bank.update(pairs);return fun(ww,pairs)
    t=N.sync()
    with patch.object(rm,'stack_33',keep):p=k.measure39(0,w,T(K0),images,z)
    m=N.sync();trace=[]
    new,y,mask,counts=k.refine39(0,w,mv,p,trace)
    s=N.sync()
    obs=1000.*z+p['cycle'];ok=p['cycle_valid']
    old=B.original(w);a=T(old['mask']).bool();target=T(old['target'])
    clash=ok&a&((obs-target).abs()>2.5)
    assert torch.equal(mask,a|ok) and torch.equal(y,torch.where(ok&~clash,obs,target))
    assert int(clash.sum())==counts['disagree']
    data=dict(z=arr(new),target=arr(y),mask=arr(mask))
    support=dict(d=arr(p['cycle']),valid=arr(ok),conflict=arr(clash))
    support.update({f'e{i}{j}':np.packbits(arr(v['cycle'])) for (i,j),v in bank.items()})
    save(d/'support.npz',**support);save(d/'update.npz',**data)
    R.table(d/'solver.csv',trace)
    pv=R.seal(d,req,B.allfiles(d),measure=m-t,solve=s-m,counts=counts,direct=int(ok.sum()))
    R.verify(d,req)
    return data,support,pv
@torch.no_grad()
def supervision(w,mid,readout,mv,data,terminal):
    # Midpoint replaces direct supervision only. Terminal readings retain
    # original old-anchor protection and must agree with any updated supervision.
    old=B.original(w);T0=T(old['target']);p0=T(old['mask']).bool()
    y=1000.*T(mid['z'])+T(readout['d']);mid_ok=T(readout['supervise']).bool()
    tgt=torch.where(mid_ok,y,T0);have=p0|mid_ok
    end=1000.*T(mv['z'])+T(terminal['d']);end_ok=T(terminal['valid']).bool()&~T(terminal['conflict']).bool()
    take=end_ok&(~have|((tgt-end).abs()<=2.5))
    tgt=torch.where(take,end,tgt);mask=have|take
    assert (mask>=T(data['mask']).bool()).all()
    return dict(z=data['z'],target=arr(tgt),mask=arr(mask))
def one(n,group,tags,setup,horizon):
    a=A.loc(n);d=path(n);f=L.BROOT/I.rel(n)
    key=I.rel(n)
    pref=read(A.ROOT/(group+'-sealed.json'))[key];flow=read(L.BROOT/(group+'-sealed.json'))[key]
    req=dict(program=VERSION_C,protocol=setup,scan=n,group=group,tags=tags,prefix=pref,feedback=flow,steps=horizon)
    if (d/'sealed.json').exists():
        m=read(d/'sealed.json');assert m['request']==req
        for tag,p in m['cells'].items():R.match(d/tag/'verified.json',p);R.verify(d/tag)
        return
    R.put(d/'request.json',req)
    R.match(a/'verified.json',pref);R.match(f/'verified.json',flow)
    pv=R.verify(a);fb=R.verify(f)
    assert fb['request']['prefix']==pref
    trip,cfg,t=G.rawtrip(n);w,_=original(n,None)
    assert B.sig(w)==pv['w']
    readout=load(a/'read.npz');mid=load(a/'motion.npz');updates=load(f/'updates.npz')
    cells={};timing=[];tracks={};r=dict(req,profile=cfg['profile'] if t else D.identity(),unit=float(cfg.get('unit',1.)),
        backend=B.PROGRAM,source=sha(I.input_path(n)/'verified.json'),seed=601)
    for tag in tags:
        start=N.sync()
        name='F0' if tag=='F1' else tag
        q=d/('move-'+name);s=d/('snapshot-'+name)
        mv,training=resume(w,a,name,updates,readout,horizon,q,r)
        data,terminal,measure=final_measure(trip,w,mv,s,dict(r,tag=name))
        assert training['xyz']==k.rawsha(mv['z'])
        if tag=='F1':
            data=supervision(w,mid,readout,mv,data,terminal)
            if not (d/'F1edited.npz').exists():save(d/'F1edited.npz',**data)
            assert B.sig(load(d/'F1edited.npz'))==B.sig(data)
        traces=dict(movement=sha(q/'verified.json'),measurement=sha(s/'verified.json'),path=name)
        with G.profile(cfg,t):v=B.field(trip,w,data,d/tag,dict(r,cell=tag,states=traces))
        if tag=='F1':assert v['positions']==read(d/'F0/verified.json')['positions']
        ins=pv['timing']
        obs=ins['measure'] if tag not in ['F0','F6','noRGB'] else 0.
        fbtime=fb['feedback_s'] if tag in ['F3','F4','uniform','shuffle'] else training['extra'] if tag=='F2' else 0.
        moving=ins['setup']+training['parent_time']+training['train_s']
        total=moving+obs+fbtime+measure['measure']+measure['solve']+v['time']['mesh']
        cost=dict(scan=n,tag=tag,steps=training['steps'],motion=moving,middle=obs,feedback=fbtime,
            measure=measure['measure'],solver=measure['solve'],backend=v['time']['mesh'],total=total,front_excluded=True,
            actual=N.sync()-start,direct=measure['direct'],old_conflicts=measure['counts']['disagree'],peak=max(training['peak'],v['peak']))
        # The time ledger includes the prefix in every branch even when cached.
        timing.append(cost);cells[tag]=sha(d/tag/'verified.json');tracks[tag]=traces
        print('FULL',n,tag,training['steps'],round(total,4),round(cost['actual'],4),cost['direct'],flush=True);gc.collect()
    p=d/'time.csv'
    if not p.exists():R.table(p,timing)
    R.put(d/'sealed.json',dict(request=req,cells=cells,traces=tracks,time=sha(p)))
    print('SCENE',n,sha(d/'sealed.json'),flush=True)
def main(group):
    init();k.precise();k.reset39()
    ns=seq(group);tags=plan(group)
    assert tags[0]=='F0'
    dest=ALT if group=='eth' else ROOT50
    cost=getbudget(group,ns)
    p=dest/(group+'.json')
    R.put(p,dict(program=VERSION_C,scans=ns,group=group,arms=tags,cost=cost,backend=B.PROGRAM,seed=601,
        prefix=sha(A.ROOT/(group+'-sealed.json')),feedback=sha(L.BROOT/(group+'-sealed.json')),base=PIN,metric=sha(Path(os.environ['SC'])),
        selector='lowest scene-balanced standard CD among F1,F2,F3, compare against F3 even if another selected',
        F1='only direct targets updated at midpoint; F0 position including final solve unchanged',
        F2='fixed correction from midpoint local solver, same bounds and controls, regenerate tangents and visibility at that checkpoint',
        F6='round 90 * (new measurement + feedback) / prefix training in triples, prior to scoring; regenerate cosine horizon',
        schedule='each branch rebuilt independently from its exact motion state; F1 reuses F0 trajectory exactly; external scoring only after seal',
        prior=None if group=='dev' else sha(ROOT50/'decision.json')))
    for n in ns:
        one(n,group,tags,sha(p),cost[str(n)]['steps']);gc.collect();torch.cuda.empty_cache()
    lock=dest/(group+'-sealed.json');doc={str(n):sha(path(n)/'sealed.json') for n in ns};R.put(lock,doc)
    if group=='eth':R.put(dest/'sealed.json',doc)
    print('LOCK50C',group,len(tags)*len(ns),sha(lock),flush=True)
if __name__=='__main__':main(sys.argv[1])
