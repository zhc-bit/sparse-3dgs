"""51C: one source-only correction AFTER the normal terminal solver.
No feedback loop. Alternative geometry is fully built before its optical
guards are read. A rejected trial is never used as a deployment candidate.
"""
import r51_optics as O,r50_feedback as G,r50_half as H
from r48_front import *
from itertools import permutations
import os,sys,gc
VERSION=sha(Path(__file__).resolve())
ROOT=J/'results/51C'
T=k.T
def contract():
    return dict(algorithm='One terminal 49x7 two-way stereo read centred on frozen post-solver source surface. Split the added readings by unordered edge, fresh per-fold proposals, single merge and complete rebuild.',
        eligibility='Only cycle-verified proposing source pixels, not already outside the chart bounds. No unsupported motion. Absolute delta <=2.5mm. No area or sample budget.',
        proposal='Within a 16x21 block use equal parts point residual and robust Huber1.5 block mean, clipped between zero and the point measurement. Old-anchor residual must not increase for each point. No spatial spread outside reliable measurements.',
        acceptance='Each directed block: >=12 proposals and >=12 held measurements; require lower held Huber0.5px cost, no new occlusion. Recheck all valid pairs after merging. No alteration to targets, alpha loss parameters or colour.',
        guards='After full rebuild, no loss of source measured hits at 5 mm or measured coverage, no increase of >5mm premature hit count or summed penetration clipped at 200 mm, no loss at original anchors. Whole-scene rollback on failure. Report per-camera figures.',
        allowance='positions only, same 3*504*672 IDs. Old anchors, bounds, shared geometry are not independent observations. No score-derived masks.',
        anchor='protect original triangulated depths in axial mm; bound means low/high from K relative to chart centre',
        planned='R51A in-frame geometry gate required, no second fit if guards fail. R51B selected optical option only if eligible.')
def gate():
    p=J/'results/51A/dev-decision.json';a=read(p)
    assert a['group']=='dev' and a['mean']>.5 and a['above']>=3 and a['open51C']
    return sha(p)
def read_terminal(w,trip,z):
    bank={};fn=rm.stack_33
    def keep(ww,pairs):bank.update(pairs);return fn(ww,pairs)
    with patch.object(rm,'stack_33',keep):
        k.measure39(0,w,T(trip[0]),T(np.stack(trip[2]))/255.,z,49,7)
    assert len(bank)==6
    return {(i,j):(u['d'].clone(),u['cycle'].bool().clone()) for (i,j),u in bank.items()}
def delta_one(s,i,j,proposal):
    r,ok=proposal;cell=s.cell
    inside=(s.off[i]>=s.low[i])&(s.off[i]<=s.high[i])
    valid=ok&inside&torch.isfinite(r)
    weights=(valid.float()*(1.5/r.abs().clamp_min(1.5))).flatten()
    mu=G.scatter(weights*r.flatten(),cell)/G.scatter(weights,cell).clamp_min(1.e-8)
    # Constrain the other hypothesis to the measured half-line; no overshoot.
    pred=.5*(mu[cell].view_as(r)+r)
    move=torch.sign(r)*torch.minimum((pred*torch.sign(r)).clamp(0.,2.5),r.abs())
    move=(s.off[i]+move).clamp(s.low[i],s.high[i])-s.off[i]
    move=torch.where(valid,move,0.)
    zi=s.z[i]
    target=s.old[i]
    cand=zi+.001*move
    obey=(~s.anchor[i])|((cand*1000.-target).abs()<=(zi*1000.-target).abs())
    move=torch.where(obey,move,0.)
    count=G.scatter((move.abs()>.0001).float().flatten(),cell)
    return move,count,valid
def vote(s,bank,held):
    # Materialize each proposal from just its one non-held incident edge.
    delta=torch.zeros_like(s.z);attempt=torch.zeros((3,G.SIZE),device='cuda')
    tot=torch.zeros_like(attempt)
    for i in held:
        j,=[a for a in range(3) if a not in held]
        step,c,ok=delta_one(s,i,j,bank[i,j])
        delta[i]=step;attempt[i]=c;tot[i]=G.scatter(ok.float().flatten(),s.cell)
    proposal=delta*(attempt[:,s.cell].reshape_as(delta)>=12)
    q=s.z+.001*proposal
    matrix=torch.zeros((3,6,G.SIZE),device='cuda')
    for i,j in [held,held[::-1]]:
        check=G.Session.error(s,i,j,*bank[i,j],q)
        matrix[i]=G.scatter(check.flatten(1),s.cell)
    can=attempt>=12
    keep=can&(matrix[:,0]>=12)&(matrix[:,1]>matrix[:,2])&(matrix[:,3]==0)
    move=proposal*keep[:,s.cell].view_as(proposal)
    assert (keep<=can).all()
    return dict(step=proposal,active=can,eligible=tot,attempt=attempt,checked=matrix,accepted=keep,delta=move)
def summarize_source(s,bank,new):
    errors=torch.stack([G.Session.error(s,i,j,*bank[i,j],new).view(6,-1).double().sum(1) for i,j in bank])
    seen,l0,l1,loss,better,worse=errors.sum(0).tolist()
    change=abs(new-s.z)*1000.;idx=change>0.
    on=s.anchor
    old=(s.z*1000.-s.old).abs()[on];now=(new*1000.-s.old).abs()[on]
    assert torch.all(now<=old)
    d=1000.*(new-s.center)
    assert torch.all(d[idx]>=s.low[idx]-.0003) and torch.all(d[idx]<=s.high[idx]+.0003)
    assert change.max()<=2.5003 and (new>0).all() and torch.isfinite(new).all()
    return dict(checked=int(seen),before=l0,after=l1,lost=int(loss),better=int(better),worse=int(worse),
         old0=float(old.double().mean()),old1=float(now.double().mean()),changed=int(idx.sum()),average_mm=float(change.double().mean()),
         peak_mm=float(change.max()),pass_projection=bool(seen>=12 and l1<l0 and loss==0 and idx.any()))
@torch.no_grad()
def propose(n,group,plan):
    d=ROOT/f'scan{n}/proposal'
    trip,w,h=O.B.inputs(n)
    ref,data,note=O.inherited(n,group)
    req=dict(program=VERSION,scan=n,group=group,front=h,plan=plan,parent=note['cells']['111'],unchanged=O.B.sig(data))
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    tic=N.sync();s=object.__new__(G.Session)
    s.w=w;s.z=T(data['z']);s.center=T(w['center']);s.off=1000.*(s.z-s.center)
    s.cell=G.stencil(s.z.device)[2];s.low=T(w['low']);s.high=T(w['high'])
    s.anchor=T(w['keep']).bool();s.old=T(w['z'])*(.001*T(w['delta'])).exp()*1000.
    s.geom={(i,j):G.grid_33(w,T(w['K']),s.z,i,j) for i,j in permutations(range(3),2)}
    bank=read_terminal(w,trip,s.z);mid=N.sync()
    votes=[vote(s,bank,held) for held in G.EDGES]
    arrays={a:torch.stack([x[a] for x in votes]) for a in votes[0]}
    counts=(arrays['delta']!=0).sum(0)
    candidate=s.z+.001*arrays['delta'].sum(0)/counts.clamp_min(1)
    z=torch.where(s.anchor&((candidate*1000.-s.old).abs()>(s.z*1000.-s.old).abs()),s.z,candidate)
    allowed=torch.stack([torch.stack([u[1] for (a,_),u in bank.items() if a==i]).any(0) for i in range(3)])
    assert (z[~allowed]==s.z[~allowed]).all()
    summary=summarize_source(s,bank,z);end=N.sync()
    rows=[]
    for j,edge in enumerate(G.EDGES):
        v=votes[j];x=v['checked'].double().sum((0,2)).tolist()
        rows.append(dict(scan=n,held='%d%d'%edge,possible=int(v['active'].sum()),accepted=int(v['accepted'].sum()),
           total=int(x[0]),before=x[1],after=x[2],lost=int(x[3]),proposal_sha=k.rawsha(k.arr(v['step']))))
    save(d/'change.npz',z=k.arr(z),**{a:k.arr(x) for a,x in arrays.items() if a!='delta'})
    save(d/'read.npz',**{f'd{i}{j}':k.arr(r) for (i,j),(r,m) in bank.items()},**{f'v{i}{j}':np.packbits(k.arr(m)) for (i,j),(r,m) in bank.items()})
    R.table(d/'votes.csv',rows)
    R.seal(d,req,O.B.allfiles(d),counts=summary,measure=mid-tic,merge=end-mid,proposed=sum(x['possible'] for x in rows),
        accepted=sum(x['accepted'] for x in rows),valid=int(allowed.sum()))
    R.verify(d,req)
    print('TRIAL',n,*[summary[t] for t in ('changed','old0','old1','before','after','lost','pass_projection')],flush=True)
def proposals(group):
    init();k.precise();k.reset39()
    if group=='six':
        assert read(ROOT/'dev-outcome.json')['candidate']
    p=ROOT/(group+'-proposal.json')
    R.put(p,dict(program=VERSION,group=group,contract=contract(),scans=list(sets[group]),gate=gate(),parent=sha(O.B.BASE/(group+'-sealed.json')),
            metrics=sha(Path(os.environ['SC'])),environment=D.identity(),seed=601,feedback=G.PROG,inputs=PIN))
    for n in sets[group]:propose(n,group,sha(p));gc.collect();torch.cuda.empty_cache()
    R.put(ROOT/(group+'-proposed.json'),{str(n):sha(ROOT/f'scan{n}/proposal/verified.json') for n in sets[group]})
    print('PROPOSED',group,flush=True)
def clone(src,d):
    # Immutable, content-verified trial selected or whole scene reverted.
    # Same bytes, no second SH fit or stochastic post-selection.
    v=R.verify(src)
    for name in [*v['files'],'verified.json']:
        a=R.checked(src/name);b=R.checked(d/name)
        b.parent.mkdir(parents=True,exist_ok=True)
        if not b.exists():os.link(a,b)
        assert a.samefile(b)
    assert R.verify(d)==v
    return sha(d/'verified.json')
def protected(d,src,trial,old,mask,target,active,projection):
    base=load(src/'median.npz');new=load(trial/'median.npz')
    assert all(np.array_equal(base[t],new[t]) for t in ('K','E'))
    rows=[]
    for v in range(3):
        for name,a in [('old',base),('trial',new)]:
            z=a['z'][v].astype('f8')*1000.;obs=z>10.
            y=target[v];ok=active[v];anch=mask[v]
            gap=z-y
            def total(x):return int(x.sum())
            early=obs&ok&(gap<-5)
            penetration=np.clip(-gap[early]-5.,0.,200.).sum()
            rows.append(dict(view=v,case=name,measured=total(ok),coverage=total(obs&ok),hit=total(obs&ok&(abs(gap)<=5)),
                early=total(early),penetration=float(penetration),old_hit=total(anch&obs&(abs(z-old[v])<=5)),all_valid=total(obs)))
    keys=('coverage','hit','early','penetration','old_hit','all_valid')
    total={a:{k:sum(r[k] for r in rows if r['case']==a) for k in keys} for a in ('old','trial')}
    i,j=total['old'],total['trial']
    guards={k:j[k]>=i[k] for k in ['coverage','hit','old_hit']}
    guards.update({k:j[k]<=i[k] for k in ('early','penetration')})
    guards['projections']=projection
    R.table(d/'source-protection.csv',rows)
    return dict(admit=bool(all(guards.values())),guards=guards,source=total)
def try_one(n,group,optics,refname,name,trialtag,plan):
    trip,w,h=O.B.inputs(n);ref,data,note=O.inherited(n,group)
    folder=ROOT/f'scan{n}';p=folder/'proposal'
    R.match(p/'verified.json',read(ROOT/(group+'-proposed.json'))[str(n)])
    prop=R.verify(p)
    assert prop['request']['unchanged']==O.B.sig(data)
    c=load(p/'change.npz')['z'];data=dict(data,z=c)
    src=O.ROOT/f'scan{n}'/optics
    reg=read(O.ROOT/(group+'-sealed.json'));lock=read(src.parent/'sealed.json',reg[str(n)])
    R.match(src/'verified.json',lock['cells'][optics])
    base=R.verify(src);assert base['positions']==ref['positions']
    anchor=folder/refname;hold=clone(src,anchor)
    rev=dict(scan=n,group=group,program=VERSION,optics=optics,ref=hold,seed=601,plan=plan,update=sha(p/'verified.json'))
    candidate=folder/trialtag
    if not prop['counts']['changed']:
        clone(src,candidate);trial=R.verify(candidate)
    else:
        trial=O.B.field(trip,w,data,candidate,rev,O.custom(optics,n,candidate))
        assert trial['positions']['xyz']!=base['positions']['xyz']
    assert all(trial['request']['data'][x]==base['request']['data'][x] for x in ('mask','target'))
    assert trial['field']['count']==base['field']['count']==1016064
    audit=folder/('safety-'+name)
    if (audit/'verified.json').exists():policy=R.verify(audit,rev)['policy']
    else:
        old=O.B.original(w)
        policy=protected(audit,anchor,candidate,old['target'],old['mask'].astype(bool),data['target'],data['mask'].astype(bool),prop['counts']['pass_projection'])
        R.seal(audit,rev,O.B.allfiles(audit),policy=policy,trial=sha(candidate/'verified.json'))
    result=clone(candidate if policy['admit'] else anchor,folder/name)
    print('POSITION',n,name,int(policy['admit']),*[policy['source']['trial'][k]-policy['source']['old'][k] for k in ['coverage','hit','early','penetration','old_hit']],flush=True)
    return {refname:hold,name:result,trialtag:sha(candidate/'verified.json')},sha(audit/'verified.json')
def build(group):
    init();k.precise();k.reset39()
    dec=O.ROOT/'decision.json';o=read(dec)['candidate']
    assert read(dec)['dev']==sha(O.ROOT/'dev-sealed.json')
    if o:
        # Only a validated optical candidate can enter a crossed branch.
        ev=read(O.ROOT/'six-outcome.json')
        if ev['candidate']!=o:o=None
    names=['Original','Corrected','Trial']+(['Modified','Combined','TrialCombined'] if o else [])
    p=ROOT/(group+'.json')
    if group=='six':assert read(ROOT/'dev-outcome.json')['candidate']
    req=dict(program=VERSION,group=group,arms=names,selected=o,parent=sha(O.ROOT/(group+'-sealed.json')),optics=sha(dec),
       views=sha(ROOT/(group+'-proposed.json')),guard=contract(),steps=[180,49,48,24],seed=601,
       purpose='Trial is a predeclared rejected-state diagnostic. Only after-guard Corrected or Combined is selectable. Original and Modified reused by verified exact links.')
    R.put(p,req)
    for n in sets[group]:
        d=ROOT/f'scan{n}'
        items,policy=try_one(n,group,'O5','Original','Corrected','Trial',sha(p))
        checks={'Corrected':policy}
        if o:
            b,checks['Combined']=try_one(n,group,o,'Modified','Combined','TrialCombined',sha(p));items.update(b)
        R.put(d/'sealed.json',dict(cells=items,protection=checks,group=group,protocol=sha(p)))
        gc.collect();torch.cuda.empty_cache()
    q=ROOT/(group+'-sealed.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/sealed.json') for n in sets[group]})
    print('LOCK51C',group,sha(q),flush=True)
if __name__=='__main__':
    func,group=sys.argv[1:];assert group in ('dev','six')
    {'propose':proposals,'build':build}[func](group)
