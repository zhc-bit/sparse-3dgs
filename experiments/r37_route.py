"""R37E: six pose queries chosen before looking at any ray-game outcomes."""
from .r37_game import *
from .r37_commit import commit37
from . import r37_game

PLANS=['Rnd1','Rnd2','Rnd3','Pose','Distance','Total','Signed']
EXTRAS=['SignedShare','PoseShare','DistanceShare','Rnd1Share','Rnd2Share','Rnd3Share','TotalShare']
POLICY=['Random','Pivot','Share']+PLANS+EXTRAS
def pick37(P,greedy=True):
    used=[];best=torch.zeros_like(P[0])
    for _ in range(6):
        score=(P-best).clamp_min(0.).double().sum(1)
        if used:score[used]=-1.
        index=int(score.argmax())
        used.append(index)
        if greedy:best=torch.maximum(best,P[index])
    return used
def center37(C,source):
    dist=(C[:,None]-source[None]).norm(dim=-1).amin(1)
    used=[]
    for _ in range(6):
        if used:dist[used]=-1.
        j=int(dist.argmax());used.append(j)
        dist=torch.minimum(dist,(C-C[j]).norm(dim=-1))
    return used
def propose37(n,w,X,ann,paths):
    # Intersect the hypothetical novel ray with the depth half-space of the foreground.
    # The signed screen displacement must clear the measured contour in the source view.
    X=X.double();m=len(X);V=len(paths)
    Z=T(w['z'],torch.float64);K=T(w['K'],torch.float64);E=T(w['E'],torch.float64)
    c=torch.stack([origin36(e) for e in w['E']])
    C=torch.stack([origin36(e) for _,_,e in paths])
    off=ann['dst'].long();on=ann['src'].long()
    assert torch.equal(off//(H*W),on//(H*W))
    i=off//(H*W)
    def px(v):return torch.stack((v%W,(v//W)%H),-1).double()
    p=px(off);d=px(on)-p;L=d.norm(dim=-1)
    assert torch.equal(L,ann['length'].double())
    unit=d/L[:,None]
    fore=Z.flatten()[off]
    signed=torch.zeros(V,m,device=X.device);absolute=torch.zeros_like(signed)
    for j in range(3):
        ix=torch.where(i==j)[0];R=E[j,:3,:3];t=E[j,:3,3]
        A=X[ix]@R.T+t
        a=A@K[j].T;u=a[:,:2]/a[:,2:]
        assert (u-p[ix]).abs().max()<.03
        B=C@R.T+t
        den=A[None,:,2]-B[:,None,2]
        q=(fore[None,ix]-B[:,None,2])/den.clamp_min(.00001)
        valid=(q>0.)&(q<1.)&(den>0.)
        T3=B[:,None,:]+q[:,:,None]*(A[None]-B[:,None,:])
        P=T3@K[j].T;D=P[:,:,:2]/P[:,:,2:].clamp_min(.00001)-p[None,ix]
        u=(D*unit[None,ix]).sum(-1)
        signed[:,ix]=(u-L[None,ix]+1.).clamp(0.,1.).float()*valid
        absolute[:,ix]=(D.norm(dim=-1)-L[None,ix]+1.).clamp(0.,1.).float()*valid
    for j,(_,k,e) in enumerate(paths):
        uv,z=uvw35(X.float(),k,e);a,b=uv.T
        valid=(a>=0.)&(b>=0.)&(a<W)&(b<H)&(z>=.20)
        signed[j]*=valid;absolute[j]*=valid
    assert (signed<=absolute+.000001).all()
    choices={'Rnd'+str(j):np.random.default_rng(370500+1000*j+n).permutation(V)[:6].tolist() for j in (1,2,3)}
    choices.update(Pose=center37(C,c),Distance=pick37(absolute),Total=pick37(signed,False),Signed=pick37(signed))
    rows=[]
    for rule,ch in choices.items():
        assert len(set(ch))==6 and min(ch)>=0 and max(ch)<V
        for j,h in enumerate(ch):
            m=ch[:j+1]
            rows.append(dict(scan=n,arm=rule,step=j+1,idx=h,**paths[h][0],
                directed=float(signed[m].amax(0).double().sum()),abs=float(absolute[m].amax(0).double().sum())))
    return choices,rows
def selection37(n,x,ratio):
    L=len(x['id']);tie=np.random.default_rng(370100+n).permutation(L);num=3*H*W//ratio
    return {k:np.sort(np.lexsort((tie,-x[k]))[:num]) for k in POLICY}
@torch.no_grad()
def plan37(n,ns,tag,src,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved37(n,tag,lock,POLICY):return
    d=out37(n,tag);files={};w,M,L,ann=candidates37(n,ns)
    paths=list(paths37(w));count=len(L[0]);order=permutations37(n,count)
    choices,log=propose37(n,w,L[0],ann,paths)
    table(d/'choices.csv',log)
    ids=sorted(set(i for r in choices.values() for i in r))
    note=dict(choices=choices,ids=ids,scan=n,lock=lock,code=io.sha(Path(__file__)))
    if (d/'planned.json').exists():assert io.read(d/'planned.json')==note
    else:io.put(d/'planned.json',note)
    files['planned.json']=io.sha(d/'planned.json')
    split=time.monotonic()
    q=receipt37(n,src)[1];assert q['code']==io.sha(Path(r37_game.__file__))
    assert q['type']=='estimate' and q['ranks']==digest((order,))
    allpos=get37(n,src,'poses')
    assert np.array_equal(allpos['E'],np.stack([e for _,_,e in paths]))
    full=get37(n,src,'score')
    assert np.array_equal(full['id'],cpu35(ann['id']))
    dev=Device(d,GAME,('collect','game'));err=test37(dev)
    vals={};rows=[]
    for j in ids:
        meta,k,e=paths[j]
        cam=calibration(k,e,H,W);G=query(cam,M);Q=compose36(G,L)
        torch.cuda.synchronize();start=time.monotonic()
        r,m=incidence(dev,k,e,H,W,Q,1)
        assert m['changed']<.001*H*W and m['mean_c']<.0001
        a,t=reduce37(dev,r,Q[4].reshape(-1).contiguous(),len(G[0]),count,order)
        vals[j]=a[[3,4]].contiguous()
        torch.cuda.synchronize()
        rows.append(dict(scan=n,idx=j,**meta,**m,seconds=time.monotonic()-start,
            won=int(t[:,2].sum()),joint=int(t[:,3].sum())))
        del r,m,a,t
    table(d/'used.csv',rows)
    payload=dict(id=full['id'],Random=np.zeros(count),Pivot=full['Pivot'],Share=full['Share'])
    cost={v['idx']:v['seconds'] for v in rows};values=[]
    for k,ch in choices.items():
        share,pivot=cpu35(torch.stack([vals[j] for j in ch]).sum(0))
        assert np.all(pivot<=payload['Pivot']) and np.all(share<=payload['Share']+.00001)
        payload[k]=pivot;payload[k+'Share']=share
        values.append(dict(scan=n,arm=k,positive=int((pivot>0.).sum()),share=int((share>0.).sum()),
            pivot=float(pivot.sum()),seconds=sum(cost[j] for j in ch)))
    table(d/'cost.csv',values)
    archive(d,files,'route',**payload)
    summary=[]
    for ratio in (40,100):
        sel=selection37(n,payload,ratio)
        if ratio==40:
            prior='37HB'+('T' if ns==TRANSFER else '')
            old=get37(n,prior,'decision')
            for name in ('Random','Pivot','Share'):assert np.array_equal(sel[name],old[name])
        for k,I in sel.items():
            summary.append(dict(scan=n,arm=k,ratio=ratio,taken=len(I),same=len(np.intersect1d(I,sel['Pivot'])),
                positive=int((payload[k][I]>0.).sum()),potential=float(payload['Pivot'][I].sum()),
                total=float(payload['Pivot'].sum())))
    table(d/'potential.csv',summary)
    finish37(n,tag,d,files,__file__,tic,arms=POLICY,type='proposal',src=src,lock=lock,plans=choices,
        rays=len(ids),time_plan=split-tic,dev=dev.sha,check=err)
@torch.no_grad()
def fit37(n,ns,tag,src,lock,ratio):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved37(n,tag,lock,['Parent']+POLICY):return
    q=receipt37(n,src)[1]
    assert q['lock']==freeze37(list(q['lock']),ns) and q['code']==io.sha(Path(__file__))
    w,M,L,ann=candidates37(n,ns);a=get37(n,src,'route')
    assert np.array_equal(cpu35(ann['id']),a['id'])
    selected=selection37(n,a,ratio)
    commit37(n,ns,tag,src,lock,ratio,w,M,L,ann,selected,tic,dict(scoring=q['code']),__file__)
if __name__=='__main__':
    a,ns=args37(['src','action'])
    if a.action=='plan':
        lock=freeze37([a.src,pool37(ns),'37HB'+('T' if ns==TRANSFER else '')],ns)
        for n in a.scan:plan37(n,ns,a.out,a.src,lock)
    else:
        assert int(a.action) in [40,100]
        lock=freeze37([a.src,pool37(ns)],ns)
        for n in a.scan:fit37(n,ns,a.out,a.src,lock,int(a.action))
