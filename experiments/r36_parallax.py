"""36D. Camera-conditioned optical thickness on static hidden primitives.
Uses only input geometry. No target RGB or depth required by the appearance rule.
"""
from .r36_state import *
from torch.nn.functional import normalize
DYNAMIC={'Near':'N','Tangent':'T','Raw':'N','Local':'N','Plane':'T','Narrow':'N',
    'Wide':'N','Center':'N','Shuffle':'N','Mean':'N','FullT':'T'}
def origin36(e):
    E=T(e,torch.float64);return -E[:3,3]@E[:3,:3]
def proxy36(w,X):
    out=[];Z=X.double()
    for k,e,z in zip(w['K'],w['E'],w['z']):
        c=origin36(e)
        uv,depth=uvw35(X,k,e);x,y=uv.floor().long().T
        assert (x>=0).all() and (y>=0).all() and (x<W-1).all() and (y<H-1).all()
        a=T(z)
        front=torch.stack([a[y+i,x+j] for i in range(2) for j in range(2)]).amax(0)
        assert ((depth-front)>.0049).all()
        out.append(c+(Z-c)*(front.double()/depth.double())[:,None])
    return torch.stack(out).contiguous()
def basis36(w,b):
    c=torch.stack([origin36(e) for e in w['E']]);base=(c[:,None]-c[None]).norm(dim=-1).amax()
    f=float(np.mean(w['K'][:,(0,1),(0,1)]))
    ctx=dict(c=c,base=base,f=f)
    for role in ('N','T'):
        x=b['layers'][role][0]
        ctx[role]=(x.double(),proxy36(w,x))
    return ctx
def curve36(x,a):
    u=((x-a)/(3.*a)).clamp(0.,1.)
    return u.square()*(3.-2.*u)
def alpha36(ctx,bank,e,n):
    C=origin36(e)
    def angle(key):
        X,Y=ctx[key]
        # Unit direction chord converted to the angle. Independent of the optical axis.
        ux=normalize(X-C,dim=-1);uy=normalize(Y-C,dim=-1)
        d=(uy-ux).norm(dim=-1).amin(0)
        return (2.*ctx['f']*torch.asin((.5*d).clamp_max(1.)))
    dist=angle('N');alt=angle('T')
    a=bank['weight']['Near'].double();t=bank['weight']['Tangent'].double()
    room=1.-a
    main=curve36(dist,1.);target=(room*main).sum()
    uniform=target/room.sum().clamp_min(1.e-10)
    gen=torch.Generator(device=main.device);gen.manual_seed(360400+n)
    sh=main[torch.randperm(len(main),device=main.device,generator=gen)]
    pred=(room*sh).sum()
    if pred>target:sh=sh*(target/pred.clamp_min(1.e-10))
    else:sh=sh+(1.-sh)*((target-pred)/(room.sum()-pred).clamp_min(1.e-10))
    ratio=(ctx['c']-C).norm(dim=-1).amin()/ctx['base']
    val=dict(Near=a,Tangent=t,Raw=torch.ones_like(a),Local=a+room*main,
        Plane=t+(1.-t)*curve36(alt,1.),Narrow=a+room*curve36(dist,.5),
        Wide=a+room*curve36(dist,2.),Center=a+room*curve36(ratio,.1),
        Shuffle=a+room*sh,Mean=a+room*uniform,FullT=torch.ones_like(a))
    assert max(abs(float((val[k]-val['Local']).sum())) for k in ('Shuffle','Mean'))<1.e-6
    out={k:u.float().clamp(0.,1.) for k,u in val.items()}
    assert max(abs(float((out[k].double()-out['Local'].double()).sum())) for k in ('Shuffle','Mean'))<.005
    return dict(mode=DYNAMIC,layers=bank['layers'],weight=out),dist

@torch.no_grad()
def seal36(n,ns,tag,src,lock):
    precise();tic=time.monotonic();torch.cuda.reset_peak_memory_stats()
    labels=['Parent']+list(DYNAMIC)
    if saved36(n,tag,lock,labels):return
    d=out36(n,tag);files={};p,q,h=receipt36(n,src)
    assert q['accepted']['Near'] and q['accepted']['Tangent']
    bank=readbank36(p,q['files']['bank.npz'],q['mode'])
    assert identity36(bank)==q['id_hash']
    w,M,_=base36(n,ns)
    ctx=basis36(w,bank)
    archive(d,files,'occluders',N=cpu35(ctx['N'][1]),T=cpu35(ctx['T'][1]))
    rows=[]
    for scale,v,k,e,hh,ww in cameras36(n,w):
        cam=calibration(k,e,hh,ww);G=query(cam,M);old=read36(cam,G)
        switch,gap=alpha36(ctx,bank,e,n)
        assert float(gap.max())<.001
        for label in DYNAMIC:
            expected='Near' if DYNAMIC[label]=='N' else 'Tangent'
            strong=label not in ('Raw','FullT')
            if strong:assert torch.equal(switch['weight'][label],bank['weight'][expected])
            t=effect36(old,read36(cam,compose36(G,layer36(switch,label))))
            bad=t['hit']>0 or t['depth']>0 or max(t['rgb'],t['alpha'])>.01+2.e-4/.14+.00001
            rows.append(dict(scan=n,arm=label,lattice=scale,view=v,strict=int(strong),bad=int(bad),
                gap=float(gap.max()),**t))
        table(d/'safety.csv',rows)
    strict=[k for k in DYNAMIC if k not in ('Raw','FullT')]
    acc={k:all(not a['bad'] for a in rows if a['arm']==k and a['strict']) for k in labels}
    assert all(acc.values())
    finish36(n,tag,d,files,__file__,tic,lock=lock,arms=labels,type='angular',src=src,strict=strict,
        accepted=acc,mode=DYNAMIC,version=1,violations=0,seed=360400+n)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze36([a.src],ns)
    for n in a.scan:seal36(n,ns,a.out,a.src,lock)
