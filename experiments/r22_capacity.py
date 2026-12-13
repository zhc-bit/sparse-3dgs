"""22D3. Label-only capacity diagnostics. No per-location labels or choices are stored."""
from .r22_acquire import *
from .r10_strata import reference
def gt(n,c):
    z,h=reference(n,c)
    x=np.arange(W)/.42;y=np.arange(H)/.42
    yz=np.rint(y).astype(int);xz=np.rint(x).astype(int)
    center=z[np.ix_(yz,xz)].copy()
    q=np.stack([z[np.ix_(np.floor(y).astype(int)+j,np.floor(x).astype(int)+i)] for i in [0,1] for j in [0,1]])
    allok=(q>0).all(0)&np.isfinite(q).all(0)
    return center,allok&((q.max(0)-q.min(0))<=5.),h
def select(x,y,f):
    return torch.where(f[:,None],y,x)
def diagnosis(n,v,src):
    root=folder('R22')
    a=root/src/f'scan{n}';rec=io.read(a/'sealed.json')
    b=root/rec['src']/f'scan{n}';reg=io.read(io.verified(b/'sealed.json',rec['prior'][str(n)]))
    K,E,rgb,Z,s=pair(n,v);assert s==reg['inputs'][str(v)]
    f=f'p{v}.npz'
    with np.load(io.verified(a/f,rec['files'][f])) as u,np.load(io.verified(b/f,reg['files'][f])) as o:
        assert list(o['order'])==list(POL)
        names=u['names'].tolist();A={j:T(u['actions'][i],torch.bool) for i,j in enumerate(names)}
        M=T(u['eligible'],torch.bool);R=T(o['ranks'],torch.long);nc=T(o['nc']);nq=T(o['nq'])
        old=T(u['previous']);new=T(u['read'])
    diff=old[0]-old[1];total=diff+new[0]-new[1]
    assert torch.equal(diff>EPS,A['std'])
    available=M
    def measured(q,flag):
        return flag^(q&torch.where(flag,total < -EPS,total > EPS))
    flags={'std':torch.zeros_like(M),'full':M,'negative':M}
    for j,name in enumerate(POL):
        for bud in [5,20]:
            flags[name+'_'+str(bud)]=R[j]<(N*bud+99)//100
    pool=[j for j in IDS if j!=v];y,h,checks=zip(*(gt(n,c) for c in pool))
    Y=blocks(T(np.stack(y)));core=blocks(T(np.stack(h),torch.bool))
    valid=(Y>0)&Y.isfinite()
    X0=blocks(Z[0]*1000.);X1=blocks(Z[1]*1000.)
    e0=(X0-Y).abs().clamp_max(200.);e1=(X1-Y).abs().clamp_max(200.)
    rows=[];acts=[];parts=[]
    for region,m in [('valid',valid),('core',valid&core)]:
        m0=m.sum(1);D=int(m.sum());assert D>0
        a0=torch.where(m,e0,0.).double();a1=torch.where(m,e1,0.).double()
        minE=torch.minimum(a0,a1)
        for prefer in [0,1]:
            init=A['std'] if prefer==0 else diff>=-EPS
            e=select(a0,a1,init);other=select(a1,a0,init)
            benefit=(e-other).sum(1)
            win=((e>5.)&(other<=5.)&m).sum(1);lose=((other>5.)&(e<=5.)&m).sum(1)
            net=win-lose
            def best(x,k=N):return x.clamp_min(0.).topk(k).values.sum()
            prev=float(e.sum())
            rows.append(dict(scan=n,fold=v,part=region,prefer=prefer,n=D,L=prev/D,
                L0=float(a0.sum())/D,L1=float(a1.sum())/D,
                both_wrong=int(((minE>5)&m).sum()),miss5=int(((e>5)&m).sum()),
                bracket=int((((X0-Y)*(X1-Y)<=0)&m).sum()),bracket_wrong=int((((X0-Y)*(X1-Y)<=0)&m&(minE>5)).sum()),
                pix=float((e-minE).sum())/D,block=float(best(benefit))/D,available=float(best(benefit*M))/D,
                best5=float(best(benefit*M,173))/D,best20=float(best(benefit*M,692))/D,
                pix5=int(win.sum()),block5=int(best(net)),available5=int(best(net*M)),
                budget5_net=int(best(net*M,173)),budget20_net=int(best(net*M,692))))
            for k,q in flags.items():
                f=measured(q,init) if k!='negative' else init^(q&torch.where(init,diff-new[0]+new[1] < -EPS,diff-new[0]+new[1]>EPS))
                if prefer==0:assert torch.equal(f,A[k]),(k,n,v)
                changed=f^init
                def item(what,c):
                    bs=benefit[c]
                    return dict(scan=n,fold=v,part=region,prefer=prefer,arm=k,mode=what,offered=int(q.sum()),
                        switched=int(c.sum()),to_second=int((c&~init).sum()),to_first=int((c&init).sum()),
                        paid=int(nq[q].sum()),observed=int(m0[q].sum()),moved=int(m0[c].sum()),good=int((bs>0).sum()),
                        bad=int((bs<0).sum()),gain=float(bs.sum())/D,possible=float(best(benefit*q))/D,
                        if_safe=float(best(benefit*c))/D,net=int(net[c].sum()),possible5=int(best(net*q)),
                        fix=int(win[c].sum()),hurt=int(lose[c].sum()))
                acts.append(item('measured',changed))
                if k in ['full','residual_5','conditional_5','appearance_5','rnd601_5','rnd607_5','conditional_20']:
                    for seed in (601,607):
                        sham=torch.zeros_like(M)
                        rng=np.random.default_rng(seed+1000*v+10*n)
                        for state in [False,True]:
                            group=torch.where(q&(init==state))[0]
                            shuffle=T(rng.permutation(len(group)),torch.long)
                            sham[group]=changed[group[shuffle]]
                        assert int(sham.sum())==int(changed.sum()) and int((sham&init).sum())==int((changed&init).sum())
                        acts.append(item('perm'+str(seed),sham))
                    for title,sub in [('absent',nc<32),('tie',(nc>=32)&(diff.abs()<=EPS)),('clear',(nc>=32)&(diff.abs()>EPS))]:
                        r=item(title,changed&sub);r.update(pool=int((q&sub).sum()))
                        parts.append(r)
    return rows,acts,parts,dict(zip(map(str,pool),checks))
@torch.no_grad()
def run(n,out,src,sigs):
    st=time.monotonic();assert out.isalnum();d=folder('R22')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    rt=folder('R22')/'22D2Eval'/f'scan{n}'/'sealed.json'
    assert io.read(rt)['source']==sigs
    summaries=[];actions=[];parts=[];checks={};files={}
    for v in IDS:
        a,b,c,h=diagnosis(n,v,src)
        summaries.extend(a);actions.extend(b);parts.extend(c);checks.update(h)
        for f,rows in [('capacity.csv',summaries),('readout.csv',actions),('support.csv',parts)]:
            table(d/f,rows);files[f]=io.sha(d/f)
        print('CHECK',n,v,len(actions),len(parts),round(time.monotonic()-st,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,files=files,source=sigs,external=io.sha(rt),truth=checks,
          code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='22D3');a.add_argument('--src',default='22D2');b=a.parse_args()
    sigs=preflight(b.src,'r22_acquire.py')
    for n in b.scan:run(n,b.out,b.src,sigs)
