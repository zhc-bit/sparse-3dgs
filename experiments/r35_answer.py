"""35C2. Offline controlled aperture assay.
Privileged and photo responses are different experiments. All applicants and
queries are sealed before arrival. A response never fits or moves any surfel.
"""
from .r35_query import *
from .r35_state import get35, sealed35
from .r32_restore import truth_grid,referee
from .r32_sources import raw,_read

TYPES=('Oracle','RGB','Prior')
def held35(n,v,w,target):
    k,e=target[0]
    Y,h=truth_grid(n,v,k,e,H,W)
    K,E,paths,hashes=raw(n,[v])
    reference=T(_read(paths[0],3))/255.
    assert reference.shape==(1200,1600,3) and reference.max()<=1.
    # Match the discrete calibration used by the two-source renderer.
    y,x=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
    sample=torch.stack([x,y,torch.ones_like(x)],2).float()
    uv=(sample@torch.linalg.inv(T(k)).T)@T(K[0]).T
    ix,iy=uv[...,:2].round().long().unbind(-1)
    assert ix.min()>=0 and ix.max()<1600 and iy.min()>=0 and iy.max()<1200
    color=reference[iy,ix]
    prior=read_pair(n,CONFIG[1],f'p{v}_0_resize')
    P=T(prior['z'][-1])*1000.
    assert Y.shape==P.shape==(H,W) and torch.isfinite(P).all() and P.min()>0
    assert Y.max()>100.
    h0=io.sha(sealed35(n,CONFIG[1],f'p{v}_0_resize.npz'))
    return (Y,color,P),dict(depth=h,query=h0,photo=hashes,K=k.tolist(),E=e.tolist())

def limits_ref35(n,v,k,e,y,ids):
    # Literal four adjacent raw observation samples must all be in front.
    K,E=camera(n,ids);assert v not in ids
    Y=y.double()
    u,t=torch.meshgrid(torch.arange(H,device=y.device),torch.arange(W,device=y.device),indexing='ij')
    pix=torch.stack([t,u,torch.ones_like(t)],2).double()
    mat=lambda a:T(a,torch.float64)
    X=(Y[...,None]*(pix@torch.linalg.inv(mat(k)).T)-1000*mat(e[:3,3]))@mat(e[:3,:3])
    valid=y>0;hidden=valid.clone();seen=torch.zeros_like(hidden);inside=valid.clone();hashes={}
    for j,kk,ep in zip(ids,K,E):
        rawz,sha=referee(n,j);hashes[str(j)]=sha;Z=mat(rawz)
        a=X@mat(ep[:3,:3]).T+1000.*mat(ep[:3,3])
        uv=(a@mat(kk).T)[...,:2]/a[...,2:].clamp_min(1.e-6)
        x,z=uv.floor().long().unbind(-1)
        ok=(a[...,2]>0)&(x>=0)&(z>=0)&(x<1599)&(z<1199)
        x=x.clamp(0,1598);z=z.clamp(0,1198)
        vals=torch.stack([Z[z+b,x+c] for b in (0,1) for c in (0,1)])
        live=ok&(vals.amin(0)>0)
        hidden&=live&(a[...,2]-vals.amax(0)>5.)
        seen|=live&((vals-a[...,2]).abs().amax(0)<=5.);inside&=ok
    assert not (hidden&seen).any()
    return dict(all=valid,hidden=hidden,observed=valid&seen,outside=valid&(~inside)&(~seen),
                ambiguous=valid&inside&(~seen)&(~hidden)),hashes

def risks35(y,z):
    return torch.where(z>0,(z-y).abs(),200.)

def actions35(kind,obs,inputs,ask):
    Y,C,P=obs
    z,c,a,u,b,t=inputs
    if kind=='RGB':costs=[(s-C).abs().mean(-1) for s in (c,u,t)]
    else:
        target=Y if kind=='Oracle' else P
        costs=[(target>0)*risks35(target,s).clamp_max(5.) for s in (z,a,b)]
    totals=torch.stack([tile35(x*ask) for x in costs],1)
    return totals.argmin(1),totals

def decode35(G,L,F,slot,assignment):
    assert len(slot)==len(L[0])==len(F[0]) and slot.min()>=-1 if len(slot) else len(L[0])==0
    act=torch.cat([assignment,assignment.new_zeros(1)])[slot]
    # Identity order is shared by both alternatives, including exact center ties.
    layer=tuple(torch.where((act==1)[:,None],x,y)[act!=0].contiguous() for x,y in zip(L,F))
    return fuse([G,layer]),int((act==1).sum()),int((act==2).sum())

def metrics35(z,q,Y,mask):
    d0=risks35(Y,z);d1=risks35(Y,q);a=d0<=5.;b=d1<=5.
    missed=(q>0)&(z==0)
    count=lambda t:int((t&mask).sum())
    clips=lambda d,v:float(d.clamp_max(v)[mask].double().sum())
    return dict(n=int(mask.sum()),touched=count((z-q).abs()>.0001),before=count(a),after=count(b),
       net=count(b)-count(a),gain=count(b&(~a)),loss=count(a&(~b)),fill=count(missed),
       fill5=count(missed&b),old5=clips(d0,5.),sum5=clips(d1,5.),old200=clips(d0,200.),sum200=clips(d1,200.))

def decode_flags35(order,chosen,active):
    out=chosen.new_zeros(NT)
    out[order]=chosen[order]
    out[~active]=0
    return out

@torch.no_grad()
def assay35(n,tag,src,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    arms=['AllNear','AllFar','AllOracle']+[i+'_'+j for i in TYPES for j in ORDER]
    if saved35(n,tag,lock,arms):return
    q=receipt35(n,src)[1];assert q['type']=='queries' and q['arms']==ORDER
    assert q['lock']==freeze35(CONFIG,DEV)
    d=out35(n,tag);files={};rows=[];status=[];guards=[];proof={};diagnoses=[]
    for v in SOURCES:
        anchor=dict(scan=n,omitted=v)
        w,r,G,target,conf=fold35(n,v);k,e=target[0]
        control=q['fold'][str(v)];bundle=get35(n,src,f'query{v}')
        near,far=[tuple(T(bundle[s+str(j)]) for j in range(5)) for s in ('near','far')]
        assert digest(G)==control['base'] and digest(near)==control['near'] and digest(far)==control['far']
        slot=T(bundle['index'],torch.long)
        assert torch.equal(slot,slot35(near[0],k,e))
        active=torch.bincount(slot[slot>=0],minlength=NT)>0
        patterns,preview,m,f=previews35(G,near,far,k,e)
        scores=get35(n,src,f'score{v}')
        for name,mat in patterns.items():
            torch.testing.assert_close(tile35(mat),T(scores[name]),rtol=1.e-5,atol=1.e-6)
        for j in ORDER:
            rank=T(bundle[j],torch.long)
            assert len(rank)==min(16,int(active.sum()))==len(rank.unique()) and active[rank].all()
        obs,identity=held35(n,v,w,target);Y,C,P=obs
        ask=torch.zeros_like(Y,dtype=torch.bool);ask[::2,::2]=True
        check=~ask
        assert not (check&ask).any() and int(ask.sum())*4==H*W
        masks,hs=limits_ref35(n,v,k,e,Y,[int(i) for i in w['ids']])
        assert sum(int(z.sum()) for k0,z in masks.items() if k0!='all')==int(masks['all'].sum())
        proof[str(v)]=dict(readings=identity,support=hs)
        actions={};details={}
        for kind in TYPES:
            selection,totals=actions35(kind,obs,preview,ask)
            details[kind+'cost']=cpu35(totals)
            if kind=='Oracle':
                actions['AllOracle']=decode_flags35(torch.where(active)[0],selection,active)
            for method in ORDER:
                actions[kind+'_'+method]=decode_flags35(T(bundle[method],torch.long),selection,active)
        archive(d,files,f'answers{v}',**details,**{s:cpu35(z) for s,z in actions.items()})
        sources=[observe35(G,ki,ei) for ki,ei in zip(w['K'],w['E'])]
        z=preview[0]
        # A permissive per-pixel hindsight bound is diagnostic only and not executed.
        for region,mask in masks.items():
            live=check&mask
            old=(risks35(Y,z)<=5.);qn=(risks35(Y,preview[2])<=5.);qf=(risks35(Y,preview[4])<=5.)
            diagnoses.append(dict(**anchor,region=region,n=int(live.sum()),before=int((old&live).sum()),
                 misses=int((live&(z==0)).sum()),possible=int(((~old)&(qn|qf)&live).sum()),
                 near=int(((~old)&qn&live).sum()),far=int(((~old)&qf&live).sum()),
                 novel=int(((z==0)&(qn|qf)&live).sum()),either=int(((preview[2]-preview[4]).abs().ge(5.)&live).sum())))
        for key in arms:
            if key in ['AllNear','AllFar']:
                band=key=='AllNear';A=fuse([G,near if band else far])
                l,h=(len(slot),0) if band else (0,len(slot))
                blocks=int(active.sum());selected=blocks
            else:
                decision=actions[key];A,l,h=decode35(G,near,far,slot,decision)
                blocks=int(active.sum()) if key=='AllOracle' else len(bundle[key.split('_')[-1]])
                selected=int((decision!=0).sum())
            new,_,_=observe35(A,k,e)
            source_check=gate35(w,G,A,sources)
            lost=sum(x['lost'] for x in source_check);moved=sum(x['shifted'] for x in source_check)
            accept=not (lost or moved)
            for x in source_check:guards.append(dict(**anchor,arm=key,**x))
            status.append(dict(**anchor,arm=key,blocks=blocks,chosen=selected,near=l,far=h,lost=lost,
                               shifted=moved,passguard=int(accept),peak=max(x['peak_rgb'] for x in source_check)))
            for region,mask in masks.items():
                m=metrics35(z,new,Y,check&mask)
                assert m['net']==m['gain']-m['loss']
                for post in (0,1):
                    rec=m if (not post or accept) else metrics35(z,z,Y,check&mask)
                    rows.append(dict(**anchor,arm=key,region=region,post=post,passguard=int(accept),**rec))
            del A
        for p,items in [('guard',guards),('decisions',status),('outcomes',rows),('capacity',diagnoses)]:table(d/(p+'.csv'),items)
        hits=[u for u in rows if u['omitted']==v and u['post'] and u['region']=='hidden' and u['arm'] in
              ('AllNear','AllFar','AllOracle','Oracle_Joint','Oracle_Cover','RGB_Joint','Prior_Joint')]
        print('RESPONSE',n,v,hits[0]['n'],{x['arm']:x['net'] for x in hits},round(time.monotonic()-tic,1),flush=True)
    assert len(status)==len(arms)*3 and len(rows)==len(status)*10
    finish35(n,tag,d,files,__file__,tic,lock=lock,arms=arms,type='controlled',proof=proof,src=src)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    a=p.parse_args();lock=freeze35([a.source],DEV)
    for n in a.scan:assay35(n,a.out,a.source,lock)
