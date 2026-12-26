"""50P. Project the shared control update into a feasible set defined before
optimisation. No masked per-pixel edits of the candidate, no held-out inputs.
"""
import os,sys,math,time,gc
from pathlib import Path
from unittest.mock import patch
import torch,numpy as np
import r50_half as H,r50_feedback as G,r48_factor as B
from r48_front import *
T=k.T
OUT=J/'results/50P'
VERSION=sha(Path(__file__).resolve())
TAGS=['Project','Uniform','Shuffle','ShuffleAmp']
EPS=2.e-5
def policy():
    return dict(version=VERSION,base=PIN,angles='frozen 48B/111, source chart ordering unchanged',
        reliable='K5 both accepted neutral zero-crossings. Pair gap <=1.5 mm and both within 1.5 mm of c. At least 1 px per 10 mm on each.',
        preserve='for each j enforce |c+delta(theta)-yj| <= max(0.5mm,|c-yj|). Check every exact accepted nonlinear feasible displacement, tolerance 2e-5 mm on offsets.',
        controls='4 simultaneous active linearized projections, 2 local step damping passes, then rollback touching controls or whole proposed control update if required. Adam moments unchanged.',
        shade='unchanged 180, same 3024 parameters, photometric objective, temporary colour, terminal stereo, solver, Risk4 and direct SH3.',
        compare='uniform and shuffled post-hoc amplitude matched on final |delta| sum respecting source bounds, recompute downstream without looking at a score.',
        shuffle='shuffle interval assignments including inactive flags by source, original support count and min sensitivity 1 px bins. seed 500125 + scan.',
        stage='development only, 4 scenes. No supplement to the held selection. No new 51C trial. No new images.',
        declared='https://chatgpt.com/space/page_8ad8f0402e488191bce77caa19353637')
@torch.no_grad()
def evidence(n,w):
    data=load(folder(n)/'pairs.npz')
    z,K,E,center,keep=[T(w[t]) for t in ('z','K','E','center','keep')]
    pivots=[];supports=[];senses=[];paired=[]
    for i in range(3):
        row=[]
        for j in range(3):
            if i==j:continue
            def item(t):return T(data[f'e{i}{j}_'+t])
            x=item('zero')
            ok=(item('neutral')>0)&(abs(1000.*torch.log(x/z[i]))<105)&(item('cycle_score')>.03)
            u,b=front.geometry32(K,E,i,j,z)
            px=(u[...,:2]*b[2]-u[...,2:]*b[:2]).norm(dim=-1)/item('t0').square().clamp_min(.0001)*.01
            row.append((ok,(x-center[i])*1000.,px))
        a,b=row;ct=a[0].int()+b[0].int();gap=abs(a[1]-b[1])
        pivots.append(torch.stack([a[1],b[1]]))
        supports.append(ct);senses.append(torch.stack([a[2],b[2]]))
        paired.append((ct==2)&(gap<=1.5)&keep[i].bool())
    refs=torch.stack(pivots);obs=torch.stack(senses)
    sup=torch.stack(supports);minobs=obs.amin(1)
    select=torch.stack(paired)&(minobs>=1.)&(refs.abs().amax(1)<=1.5)
    assert select.any() and torch.isfinite(refs[select[:,None].expand_as(refs)]).all()
    radius=refs.abs().clamp_min(.5)
    lo=(refs-radius).amax(1);hi=(refs+radius).amin(1)
    lo=torch.where(select,lo,-24.);hi=torch.where(select,hi,24.)
    assert (lo<=0).all() and (hi>=0).all()
    ids=torch.arange(select.numel(),device='cuda').reshape_as(select)
    grp=(ids//(504*672))*100+sup.long()*10+(minobs.nan_to_num().clamp(0,5).floor().long())
    shuffled=ids.clone();g=torch.Generator(device='cuda').manual_seed(500125+n)
    for t in torch.unique(grp[select]):
        take=(grp==t);ii=ids[take];shuffled[take]=ii[torch.randperm(len(ii),device='cuda',generator=g)]
        assert (sup[take]==sup.flatten()[shuffled[take]]).all()
    return dict(active=select,low=lo,high=hi,shuffle=shuffled,support=sup,parallax=obs.amax(1),minimum=minobs,
           conflict=(sup==2)&~keep.bool(),ref=refs)
def permute(info,shuffle):
    items=[info[k] for k in ['active','low','high']]
    if shuffle:
        idx=info['shuffle']
        items=[x.flatten()[idx] for x in items]
        assert int(items[0].sum())==int(info['active'].sum())
    return items
class Projection:
    def __init__(self,m,geo,info,shuffle):
        self.m=m;self.geo=geo
        sel,lo,hi=permute(info,shuffle)
        self.ok=sel;self.lo=lo[sel];self.hi=hi[sel]
        self.modes=(.5*m.modes.permute(0,2,3,1)[sel]).contiguous()
        self.L,self.U=[x[sel] for x in m.bound]
        idx,w,_=G.stencil(geo.device);self.size=3*G.SIZE
        view,pix=torch.where(sel.view(3,-1))
        self.ids=(idx[:,pix]+view[None,:]*G.SIZE).contiguous()
        self.w=w[:,pix].contiguous()
        assert torch.allclose(self.w.sum(0),torch.ones_like(self.lo),atol=1e-6)
        self.logs=[];self.steps=[];self.proposed=[]
    def exact(self,g):
        # Uses the same actual F.interpolate call as the state closure.
        chart=G.expand(g).tanh()
        features=chart.permute(0,2,3,1)[self.ok]
        raw=(self.m.modes*chart).sum(1)[self.ok]*.5
        z=raw.clamp(self.L,self.U)
        error=z-z.clamp(self.lo,self.hi)
        return features,raw,z,error
    def dst(self,a):
        return a.reshape(3,16,21,3).permute(0,3,1,2).contiguous()
    @torch.no_grad()
    def project(self,old):
        g=self.geo
        self.proposed.append(g.detach().clone())
        f,x,z,r=self.exact(g)
        violation=int((r.abs()>EPS).sum())
        maxraw=float(r.abs().max())
        edits=0
        for _ in range(4):
            active=r.abs()>EPS
            if not active.any():break
            j=self.modes[active]*(1.-f[active].square())
            aim=.90*z[active].clamp(self.lo[active],self.hi[active])
            h=(aim-x[active])/(j.square().sum(1)+1.e-5)
            corr=(j*h[:,None]).clamp(-.09,.09)
            ii=self.ids[:,active].reshape(-1)
            ww=self.w[:,active].reshape(-1)
            delta=g.new_zeros((self.size,3));den=g.new_zeros(self.size)
            delta.index_add_(0,ii,corr.repeat(4,1)*ww[:,None])
            den.index_add_(0,ii,ww)
            g.add_(self.dst(delta/den.clamp_min(.0001)[:,None]),alpha=.95)
            f,x,z,r=self.exact(g);edits+=1
        before=self.exact(old)[2]
        for _ in range(2):
            mask=abs(r)>EPS
            if not mask.any():break
            bound=z[mask]-r[mask];base=before[mask];direction=z[mask]-base
            weight=torch.nan_to_num(.8*(bound-base)/direction,nan=0.,posinf=0.,neginf=0.).clamp(0.,.8)
            cap=g.new_ones(self.size)
            ii=self.ids[:,mask].flatten()
            cap.scatter_reduce_(0,ii,weight.repeat(4),reduce='amin',include_self=True)
            g.copy_(old+(g-old)*cap.reshape(3,1,16,21))
            f,x,z,r=self.exact(g)
        back=g.new_zeros(self.size,dtype=torch.bool)
        for _ in range(8):
            mask=r.abs()>EPS
            if not mask.any():break
            back[self.ids[:,mask].reshape(-1)]=True
            g.copy_(torch.where(back.reshape(3,1,16,21),old,g))
            f,x,z,r=self.exact(g)
        revert=int((r.abs()>EPS).any())
        if revert:g.copy_(old);f,x,z,r=self.exact(g)
        true=G.state(self.m,g)[1][self.ok]
        actual=(true-true.clamp(self.lo,self.hi)).abs()
        assert torch.equal(z,true) and float(actual.max())<=EPS and torch.isfinite(g).all()
        self.logs.append(dict(step=len(self.logs)+1,n=len(z),violated=violation,before=maxraw,after=float(actual.max()),linear_edits=edits,
          controls_reset=int(back.sum()),full_reset=revert,move=float(true.abs().mean()),change=float((g-old).abs().mean())))
        self.steps.append(g.clone())
    def hook(self,opt):
        fn=opt.step
        def step(*a,**kw):
            prev=self.geo.detach().clone();ret=fn(*a,**kw);self.project(prev);return ret
        return patch.object(opt,'step',step)
def motion(n,w,d,tag,info,req):
    req=dict(req,arm=tag)
    if (d/'verified.json').exists():return load(d/'motion.npz'),R.verify(d,req)
    R.put(d/'request.json',req)
    begin=N.sync();torch.cuda.reset_peak_memory_stats()
    m=H.model(w);ctx=H.controller(m);op=Projection(m,ctx[2],info,tag=='Shuffle')
    ready=N.sync()
    with op.hook(ctx[-1]):delta,rows,trace=H.train(m,ctx,0,180,180,tag)
    end=N.sync()
    assert len(op.logs)==len(op.steps)==180 and torch.equal(G.state(m,ctx[2].detach())[1],delta)
    active=info['active'];lo=info['low'];hi=info['high']
    viol=(delta-delta.clamp(lo,hi)).abs()
    if tag=='Project':assert float(viol.max())<=EPS
    state=dict(z=k.arr(m.z+.001*delta),delta=k.arr(delta))
    R.table(d/'training.csv',rows);R.table(d/'loss.csv',trace);R.table(d/'projection.csv',op.logs)
    save(d/'motion.npz',**state)
    save(d/'controls.npz',trial=k.arr(torch.stack(op.proposed)),accepted=k.arr(torch.stack(op.steps)))
    v=R.seal(d,req,B.allfiles(d),setup=ready-begin,train=end-ready,parameters=ctx[2].numel(),peak=torch.cuda.max_memory_allocated(),
              selected=int(active.sum()),wrong_location=int((op.ok^active).sum()),max_mm=float(viol.max()),final_violations=int((viol>EPS).sum()),
              proposed_violations=sum(x['violated'] for x in op.logs),full_rollback=sum(x['full_reset'] for x in op.logs),
              node_rollback=sum(x['controls_reset'] for x in op.logs),checked=sum(x['n'] for x in op.logs),worst=max(x['after'] for x in op.logs))
    R.verify(d,req)
    print('GUARD',n,tag,*[v[t] for t in ('selected','proposed_violations','full_rollback','node_rollback','final_violations','worst','train')],flush=True)
    return state,v
@torch.no_grad()
def scale(w,x,amp):
    low,high=T(w['low']),T(w['high'])
    d=T(x['delta']);mag=lambda x:float(x.abs().double().sum())
    raw=mag(d);target=mag(T(amp['delta']))
    assert raw>0 and target>=0
    def a(r):return (r*d).clamp(low,high)
    l=0.;r=1.
    for _ in range(9):
        if mag(a(r))>=target:break
        r*=2.
    for _ in range(28):
        m=.5*(l+r)
        if mag(a(m))<target:l=m
        else:r=m
    s=.5*(l+r)
    v=a(s)
    return dict(z=k.arr(T(w['center'])+.001*v),delta=k.arr(v)),s,mag(v)/max(target,1.e-10)
def prep(n,spec):
    d=OUT/f'scan{n}';trip,w,sig=B.inputs(n)
    lock=read(B.BASE/'dev-sealed.json')
    src=B.BASE/f'scan{n}'
    q=read(src/'sealed.json',lock[str(n)])
    req=dict(program=VERSION,protocol=spec,scan=n,front=sig,base=lock[str(n)],seed=601)
    if (d/'sealed.json').exists():
        frozen=read(d/'sealed.json');assert frozen['request']==req
        for a,z in frozen['cells'].items():R.match(d/a/'verified.json',z);R.verify(d/a)
        return
    R.put(d/'request.json',req)
    R.match(src/'proposal/verified.json',q['proposal']);R.verify(src/'proposal')
    x=load(src/'proposal/Atlas/state.npz');base=dict(z=load(src/'proposal/state.npz')['z'],delta=x['delta'])
    assert np.array_equal(base['z'],k.arr(T(w['center'])+.001*T(x['delta'])))
    info=evidence(n,w)
    if not (d/'membership.npz').exists():save(d/'membership.npz',**{a:k.arr(v) for a,v in info.items()})
    assert B.sig(load(d/'membership.npz'))==B.sig({a:k.arr(v) for a,v in info.items()})
    use=info['active'];shuffled=permute(info,True)[0]
    print('REGION',n,int(use.sum()),int((use&shuffled).sum()),int(info['conflict'].sum()),flush=True)
    mats={'Base':base};dur={'Base':read(src/'proposal/verified.json')['seconds']}
    scales={};deps={}
    for name in ['Project','Shuffle']:
        m=d/('move-'+name)
        mats[name],v=motion(n,w,m,name,info,req)
        dur[name]=v['train']+v['setup'];deps[name]=sha(m/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    for name,source in [('Uniform','Base'),('ShuffleAmp','Shuffle')]:
        m=d/('move-'+name)
        mats[name],s,ratio=scale(w,mats[source],mats['Project']);scales[name]=s;dur[name]=dur[source]
        sig=dict(req,arm=name,base_motion=source)
        if not (m/'verified.json').exists():
            save(m/'motion.npz',**mats[name]);R.seal(m,sig,B.allfiles(m),scale=s,ratio=ratio,matched=abs(ratio-1.)<=.005)
        R.verify(m,sig);assert B.sig(mats[name])==B.sig(load(m/'motion.npz'))
        deps[name]=sha(m/'verified.json')
        print('AMPLITUDE',n,name,s,ratio,flush=True)
    stats=[];cells={};snaps={}
    states=['Base',*TAGS]
    for tag in states:
        m=mats[tag];x=T(m['delta']);constraint=x.clamp(info['low'],info['high'])
        weak=(info['support']<2)&(info['parallax']>=1.)
        t=dict(scan=n,tag=tag,scale=scales.get(tag,1.),movement=float(x.abs().double().mean()),reliable=float(x[use].abs().double().mean()),
               observable_weak=float(x[weak].abs().double().mean()) if weak.any() else None,violated=int((abs(x-constraint)>EPS).sum()),
               changed=int((x.abs()>.001).sum()),motion_s=dur[tag])
        if tag!='Base':
            a=d/('stereo-'+tag)
            data,u=B.snapshot(trip,w,m,a,dict(req,step=tag))
            snaps[tag]=sha(a/'verified.json')
            v=B.field(trip,w,data,d/tag,dict(req,tag=tag,motion=deps[tag],stereo=snaps[tag]))
            t.update(read_s=u['measure_s'],solve_s=u['solve_s'],rebuild_s=v['time']['mesh'])
            cells[tag]=sha(d/tag/'verified.json')
        print('PROTECT50',n,tag,t['violated'],*[round(t[q],6) for q in ('movement','reliable','observable_weak','motion_s')],flush=True)
        stats.append(t);gc.collect();torch.cuda.empty_cache()
    R.table(d/'motion.csv',stats)
    R.put(d/'sealed.json',dict(request=req,cells=cells,moves=deps,stereo=snaps,regions=sha(d/'membership.npz'),motion=sha(d/'motion.csv')))
def main():
    init();k.precise();k.reset39()
    p=OUT/'dev.json';R.put(p,dict(arms=TAGS,scans=list(sets['dev']),program=VERSION,contract=policy(),profile=D.identity(),
       parent=sha(B.BASE/'dev-sealed.json'),threshold=sha(J/'reports/48A-repeat.json'),measure=B.PROGRAM,controller=H.VERSION,grid=G.PROG,evaluator=sha(Path(os.environ['SC']))))
    for n in sets['dev']:prep(n,sha(p));gc.collect();torch.cuda.empty_cache()
    lock=OUT/'dev-sealed.json';R.put(lock,{str(n):sha(OUT/f'scan{n}/sealed.json') for n in sets['dev']})
    print('GUARD_SEALED',sha(lock),flush=True)
if __name__=='__main__':main()
