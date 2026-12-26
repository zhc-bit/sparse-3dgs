"""Read-only 50P post hoc audit of actual within-step interference.
Do not train a new location or inspect a new dataset. Individual trial
updates are Adam proposals conditional on previously accepted steps.
"""
from r50_cause import *
import r50_feedback as G
ID=sha(Path(__file__).resolve())
OUT=DEST/'impact'
def analyze(n,d,req):
    if (d/'verified.json').exists():R.verify(d,req);return
    _,w,_=B.inputs(n);m=P.H.model(w);src=P.OUT/f'scan{n}'
    meta=read(src/'sealed.json',req['source'])
    x=P.evidence(n,w);T=k.T;ref=T(X.profiles(n,w)[0],torch.float64)
    use=x['active'];weak=(x['support']<2)&(x['parallax']>=1.)
    idx,ww,_=G.stencil('cuda')
    def footprint(mask):
        rows=G.pool(mask.flatten(1).float(),(idx,ww))
        return sum(rows[:,i]*a for i,a in zip(idx,ww)).view_as(mask)>0
    covered=footprint(use)
    assert (covered|~use).all()
    loc=src/'move-Project';R.match(loc/'verified.json',meta['moves']['Project']);R.verify(loc)
    u=load(loc/'controls.npz')
    T0=T(u['trial']);T1=T(u['accepted'])
    assert len(T0)==len(T1)==180
    z0=T(w['center'])
    def correct(dx):return ((z0+.001*dx).double()*1000.-ref).abs()<=5.
    start=correct(0.)
    sections=dict(all=torch.ones_like(use),reliable=use,weak=weak,weak_touch=weak&covered,weak_free=weak&~covered,
                  rest=~use&~weak,competing=x['conflict'])
    count=torch.zeros_like(z0);viols=count.clone();change=count.clone();gains=count.clone();losses=count.clone()
    old=z0*0.;abs_prop=count.clone();abs_step=count.clone()
    rows=[];history=[]
    for j,(t,q) in enumerate(zip(T0,T1)):
        a=G.state(m,t)[1];b=G.state(m,q)[1]
        delta=(b-a).abs()
        count+=(delta>P.EPS);change+=delta;abs_prop+=(a-old).abs();abs_step+=(b-old).abs();old=b
        needed=use & ((a-a.clamp(x['low'],x['high'])).abs()>P.EPS)
        viols+=needed
        right0=correct(a);right1=correct(b)
        assert not (use&((b-b.clamp(x['low'],x['high'])).abs()>P.EPS)).any()
        gains+=(~right0&right1).float();losses+=(right0&~right1).float()
        if j in (0,29,59,89,119,149,179):print('TRACE50',n,j+1,int(needed.sum()),int(((delta>P.EPS)&weak).sum()),flush=True)
        history.append(dict(scan=n,step=j+1,violated=int(needed.sum()),moved=int((delta>P.EPS).sum()),weak_moved=int(((delta>P.EPS)&weak).sum()),weak_change=float(delta[weak].double().sum())))
    assert torch.equal(b,T(load(loc/'motion.npz')['delta']))
    assert sum(q['violated'] for q in history)==read(loc/'verified.json')['proposed_violations']
    motions={'Project':b,'Uniform':T(load(src/'move-Uniform/motion.npz')['delta']),
        'K5':T(load(B.BASE/f'scan{n}/proposal/Atlas/state.npz')['delta'])}
    for name,z in sections.items():
        g=z&(ref>0)
        if not z.any():continue
        avg=lambda t:float(t[z].double().mean())
        row=dict(scan=n,part=name,n=int(z.sum()),valid=int(g.sum()),share_touch=avg(covered),ever=avg(count>0),times=avg(count),sumchange=avg(change),
             violated=avg(viols>0),event=int(count[z].sum()),prop=avg(abs_prop),step=avg(abs_step),win=int(gains[g].sum()),loss=int(losses[g].sum()))
        for a,v in motions.items():
            hit=correct(v)
            row[a+'_fix']=int((~start&hit&g).sum());row[a+'_damage']=int((start&~hit&g).sum())
            row[a+'_move']=avg(v.abs())
            row[a+'_flip']=avg((v*b<0)&(abs(v)>.01)&(abs(b)>.01))
        rows.append(row)
        if name in ('reliable','weak','weak_touch','weak_free'):
            print('SHARE50',n,name,*[round(row[t],6) for t in ('n','share_touch','ever','times','sumchange','K5_move','Project_move','Uniform_move','K5_fix','Project_fix','Uniform_fix')],flush=True)
    R.table(d/'detail.csv',rows);R.table(d/'steps.csv',history);R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main():
    eng.setup();torch.set_num_threads(2);k.precise()
    lock=read(P.OUT/'dev-sealed.json');rows=[];proof={}
    for n in sets['dev']:
        d=OUT/f'scan{n}';req=dict(n=n,source=lock[str(n)],code=ID,model=P.VERSION)
        analyze(n,d,req);rows+=D.table(d/'detail.csv');proof[str(n)]=sha(d/'verified.json')
    R.table(OUT/'summary.csv',rows)
    for label in ('reliable','weak','weak_touch','weak_free','all'):
        l=[x for x in rows if x['part']==label]
        if not l:continue
        num=lambda t:sum(int(x[t]) for x in l)
        def avg(t):return mean(float(x[t]) for x in l)
        print('IMPACT',label,*[num(t) for t in ['n','valid','event','win','loss']],*[round(avg(t),6) for t in ['share_touch','ever','times','sumchange','K5_move','Uniform_move','Project_move','K5_flip']],flush=True)
        print('CHANGES',label,*[num(a+'_'+t) for a in ('K5','Uniform','Project') for t in ('fix','damage')],flush=True)
    R.seal(OUT,dict(code=ID,proof=proof),[OUT/'summary.csv']);R.verify(OUT)
    print('PROOF50I',sha(OUT/'verified.json'),flush=True)
if __name__=='__main__':main()
