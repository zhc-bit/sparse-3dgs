"""23C4a. Null-replay adjusted cost profiles. Source-only trial, no decoded target in this module."""
from .r23_route import *
def vol(a,b,z0,P):
    return [volume(a[i],b,z0[i],pr,steps=STEPS[24:41],scale=1.)[0].float() for i,pr in enumerate(P)]
def solve(c,ref,z,m,correct):
    # Intersection support is identical in the raw and debiased comparisons.
    support=(c<255.)&(ref<255.)
    v=(c-c[8])/254.
    if correct:v=v-(ref-ref[8])/254.
    x=F.pad(v,(0,0,0,0,24,24),value=0.)
    good=F.pad(support,(0,0,0,0,24,24),value=False)
    dz,t=minimum(x+.02*(T(STEPS)[:,None,None]/6.)**2,good,12.)
    idx=(t['idx']-24).clamp(0,16)
    own=torch.gather(c,0,idx[None])[0]/254.+.02*(T(STEPS[24:41])[idx]/6.)**2
    ok=m&support[8]&t['valid']&t['alt']&(own<.30)&(t['improve']>.02)&(t['margin']>.025)
    u=.5*smooth(dz,ok,z)
    assert (u[~ok]==0).all() and u.abs().max()<6.001
    return u
def change(c,ref,z0,m,correct=True):
    return torch.stack([solve(x,y,z,h,correct) for x,y,z,h in zip(c,ref,z0,m)])
def readfile(d,q,v,world):
    f=f'actions{v}.npz'
    with np.load(io.verified(d/f,q['files'][f])) as p:return T(p[world])
def replay(qimage,ref,a,z0,P,m):
    c=vol(a,qimage,z0,P);return change(c,ref,z0,m)
@torch.no_grad()
def run(n,out,src):
    precision();torch.set_num_threads(2);t=time.monotonic()
    d=output(n,out)
    w,Z,K,E,a,z0,G,s,q,h=initial(n,src)
    states,numbers=surfaces(n,Z,z0,T(w['Z']['c3']),s,q)
    table(d/'population.csv',numbers)
    Gs={k:(G if k=='unchanged' else build(w,z)) for k,z in states.items()}
    hashes={k:digest(g) for k,g in Gs.items()}
    R=proxies(w)
    Y={k:[view(g,r) for r in R] for k,g in Gs.items()}
    initial_risk={k:measure(Y['unchanged'],y) for k,y in Y.items()}
    assert initial_risk['unchanged'].abs().max()==0.
    old,sel,prior=bundle23(n,'23C1')
    assert sel['base']==h and hashes==sel['states']
    rows=[];stats=[];reads=[];files=['population.csv']
    rng=np.random.default_rng(601+n)
    for j,v in enumerate(TARGETS):
        cam=calib(n,v);r=calibration(*cam,H,W)
        curr=render(r,*G)
        P,m,p=observer(w,K,E,z0,cam,curr)
        g0=gray(curr);ok=(curr['alpha']>=.5)&(curr['depth']>.01)
        gx,gy=torch.gradient(g0)
        variation=((gx.square()+gy.square()).sqrt()*ok).mean()
        rating=dict.fromkeys(METHODS,0.)
        rating.update(coverage=float(ok.float().mean()),texture=float(variation),parallax=float(p),random=float(rng.uniform()))
        moves={};ref=vol(a,g0,z0,P)
        for k,beta in zip(WORLDS,PROB):
            query=curr if k=='unchanged' else render(r,*Gs[k])
            b=gray(query)
            u=replay(b,ref,a,z0,P,m)
            if k=='unchanged':assert int(u.count_nonzero())==0
            prior_u=readfile(old,sel,v,k)
            info=[]
            for i in range(3):
                row=dict(scan=n,cam=v,world=k,view=int(IDS[i]),move=float(u[i].abs().mean()),
                      accepted=int((u[i].abs()>.001).sum()),prior=float(prior_u[i].abs().mean()))
                reads.append(row);info.append(row)
            z=z0+.001*u
            moves[k]=u.cpu().numpy()
            candidate=build(w,z)
            update=measure([view(candidate,o) for o in R],Y[k])
            delta=initial_risk[k]-update
            if k=="unchanged":assert update.abs().max()==0.
            effects=dict(zip(('risk20','risk200','net5'),delta.tolist()))
            effects['source']=float((((z0-states[k]).abs()-(z-states[k]).abs())*1000).mean())
            effects['optimistic']=effects['risk20'] if k!='unchanged' else 0.
            effects['color']=float((g0-b).abs().mean())
            same=ok&(query['alpha']>=.5)&(query['depth']>.01)
            effects['depth']=float(torch.where(same,((curr['depth']-query['depth']).abs()*1000).clamp_max(20),0.).mean())
            for key in effects:rating[key]+=beta*effects[key]
            stats.append(dict(scan=n,cam=v,world=k,weight=beta,before=float(initial_risk[k][0]),after=float(update[0]),
                 move=float(u.abs().mean()),accepted=sum(r1['accepted'] for r1 in info),image=checksum(b),action=checksum(u),**effects))
            del candidate
        f=f'actions{v}.npz';io.npz_atomic(d/f,**moves);files.append(f)
        rows.append(dict(scan=n,pair=j//2,cam=v,**rating))
        for tag,records in [('scores',rows),('trials',stats),('reads',reads)]:table(d/(tag+'.csv'),records)
        io.put(d/'progress.json',dict(scan=n,cam=v,world=hashes,src=h))
        print('LOCK',n,v,round(rating['risk20'],6),round(rating['source'],6),round(time.monotonic()-t,2),flush=True)
    choices=pick(n,rows);table(d/'choices.csv',choices)
    files+=['scores.csv','trials.csv','reads.csv','choices.csv']
    io.put(d/'sealed.json',dict(scan=n,source=src,base=h,states=hashes,prior=prior,code=io.sha(Path(__file__)),files={f:io.sha(d/f) for f in files},
        targets=list(TARGETS),seed=601+n,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(choices),[q['optional'] for q in choices if q['method']=='risk20'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='23A2');p.add_argument('--out',default='23C4a')
    a=p.parse_args()
    for n in a.scan:run(n,a.out,a.src)
