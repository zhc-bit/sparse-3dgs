"""32E0. Audit interventions on a sealed 2D Gaussian field, never an input to the optimizer.
Disentangle in-training center arithmetic, tangent refresh, and source versus outside moves.
"""
from .r32_maudit import *
from .r32_loo import center
def _slice(G,j):
    return tuple(v.chunk(3)[j] for v in G)
@torch.no_grad()
def experiment(n,src,tag,keys,lock):
    precise();t=time.monotonic()
    assert lock[str(n)]==receipt(n,src)[2]
    d=out(n,tag);p=receipt(n,src)[1]
    w,b0,G0=payload(n,src,'raw')
    key=p['correspondence'];assert p['parent']==receipt(n,key)[2]
    meta=get(n,key,'anchors');gate=T(meta['keep'],torch.bool)
    truth,_,sig=reference32(n,w);ok=truth>0;h,a=gate.shape[-2:]
    cams=[calibration(K,E,h,a) for K,E in zip(w['K'],w['E'])]
    velocity=torch.cat([(X-T(center(E)))/T(z).reshape(-1,1)*.001
        for X,E,z in zip(G0[0].chunk(3),w['E'],b0['z'])])
    assert len(G0[0])==3*h*a
    def picture(G):
        result=[]
        for j,cam in enumerate(cams):
            o=draw(cam,*(G(j) if callable(G) else G))
            result.append(torch.where((o['depth']>.01)&(o['alpha']>=.5),o['depth']*1000,torch.inf))
        return torch.stack(result)
    old=picture(G0);self0=picture(lambda j:_slice(G0,j))
    rows=[];desc=[]
    def record(k,how,z,final,base=old):
        e=(z-truth).abs();ref=(base-truth).abs();f=(final-truth).abs()
        diff=torch.where(z==final,0.,abs(z-final))
        for g,v in [('on',gate),('off',~gate)]:
            mask=ok&v;good=mask&(ref<=5.);wrong=good&(e>5.);referr=good&(f>5.)
            repair=mask&(ref>5.)&(e<=5.)
            rows.append(dict(scan=n,arm=k,intervention=how,part=g,n=int(mask.sum()),
               good=int(good.sum()),lost=int((good&~z.isfinite()).sum()),
               cost=int(wrong.sum()),save=int(repair.sum()),front=int((wrong&(z<truth)).sum()),
               behind=int((wrong&(z>truth)).sum()),early20=int((good&(z<truth-20)).sum()),
               extra=int((wrong&~referr).sum()),unhurt=int((referr&~wrong).sum()),
               both=int((wrong&referr).sum()),finalcost=int(referr.sum()),
               shifted=int((good&(diff>.2)).sum()),l20=float(e[mask].clamp(max=20).mean())))
    for k in keys:
        assert k in p['arms']
        _,b,G=payload(n,src,k)
        done=sealed(n,src,k+'/done.json');u=io.read(done)
        assert u['identity']['prior']['config'][-1]=='all'
        with np.load(io.verified(done.parent/'state.npz',u['files']['state.npz']),allow_pickle=False) as model:
            delta=T(model['delta'])
        X,Q,S,C,A=G
        Xtr=G0[0]+velocity*delta.reshape(-1,1)
        Q0,S0=G0[1],G0[2]
        diff=(X-Xtr).norm(dim=-1)*1.e6
        assert diff.max()<2.
        final=picture(G)
        record(k,'final',final,final)
        record(k,'training',picture((Xtr,Q0,S0,C,A)),final)
        for how,q,s in [('position',Q0,S0),('turn',Q,S0),('size',Q0,S)]:
            record(k,how,picture((X,q,s,C,A)),final)
        for name,inside in [('own',True),('others',False)]:
            def mix(j):
                return fuse([_slice(G if (j==i)==inside else G0,i) for i in range(3)])
            record(k,name,picture(mix),final)
        record(k,'isolated',picture(lambda j:_slice(G,j)),final,self0)
        angle=2*torch.acos((Q*Q0).sum(dim=-1).abs().clamp(max=1))*180./np.pi
        scale=torch.log(S/S0).abs().amax(dim=-1)
        desc.append(dict(scan=n,arm=k,angle=float(angle.mean()),scale=float(scale.mean()),
                max_um=float(diff.max()),moved=int((delta.abs()>.01).sum()),deg10=int((angle>10).sum())))
        table(d/'cause.csv',rows);table(d/'change.csv',desc)
        print('CAUSE',n,k,[x['cost'] for x in rows if x['part']=='on' and x['arm']==k],flush=True)
    finish(n,tag,d,{},__file__,lock=lock,src=src,truth=sig,arms=keys,seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',default='free fixed measured space joint mid middle'.split())
    a=p.parse_args();lock=freeze(a.src,DEV)
    for n in a.scan:experiment(n,a.src,a.out,a.arms,lock)
