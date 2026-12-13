"""32C4. Predict the extra value of a geometry call, trained inside a scene.
There are no reference images other than the original input triplet. Never read PFM here.
"""
from .r32_values import *
DESIGNS=('copy','inference','pre','post','blocks','reverse','shuffle','photo','conf','long','gross')
def ridge32(A,Y):
    assert len(A)==len(Y) and A.isfinite().all() and Y.isfinite().all()
    # Raw features already have fixed scales. Penalize slopes but leave the intercept free.
    if len(A)==0:return A.new_zeros((A.shape[1]+1,Y.shape[1]))
    X=A.double();y=Y.double()
    mu=X.mean(0);ave=y.mean(0);X=X-mu
    D=torch.eye(X.shape[1],device=X.device,dtype=X.dtype)*(.01*len(X))
    slope=torch.linalg.solve(X.T@X+D,X.T@(y-ave))
    beta=torch.cat([(ave-mu@slope)[None],slope])
    assert torch.isfinite(beta).all()
    return beta.float()
def apply32(x,beta):
    return x@beta[1:]+beta[0]
def samples32(n,src):
    pairs=[]
    for v in SOURCES:
        for i in (1,2):
            key=f'p{v}_{i}'
            ex=get(n,src,key)
            pairs.append((key,v,i,{k:T(t,torch.long if k=='idx' else torch.bool if k=='valid' else torch.float32) for k,t in ex.items()}))
    return pairs
def fit32(exclude,bank):
    picked=[v for k,h,i,v in bank if h!=exclude];assert len(picked)==(4 if exclude else 6)
    collect=lambda key:torch.cat([r[key] for r in picked])
    # Train the pre-query and post-query regressions on the same actions and the same outcomes.
    A=collect('copy').clamp(-4.,4.);B=collect('inference').clamp(-4.,4.)
    Y=torch.cat([A,B,B-A],1)
    return {k:ridge32(collect(k),Y) for k in ['pre','post']}
def blocks32(x,idx,h,b,step=12):
    # Reward is additive over a cell; retain one coherent choice per cell.
    assert x.ndim==1 and x.shape==idx.shape
    j=idx//b//step*((b+step-1)//step)+(idx%b)//step
    v=torch.zeros(((b+step-1)//step)*((h+step-1)//step),dtype=torch.float64,device=x.device)
    v.scatter_add_(0,j,x.double())
    return v[j].float()
def signal32(z):
    return z[...,0]+.15*z[...,1]+.25*z[...,2]
def compare32(F,X,Y,ok,idx,h,b):
    A=apply32(X,F['pre']);B=apply32(Y,F['post'])
    pre=signal32(A[:,6:]);post=signal32(B[:,6:])
    base=signal32(B[:,:3]);gain=signal32(B[:,3:6])
    assert torch.allclose(base+post,gain,atol=.0001)
    block=blocks32(post*ok,idx,h,b)
    return dict(pre=pre,post=post,blocks=block,photo=B[:,8],long=B[:,7],gross=gain,copy=base,
        pre_copy=signal32(A[:,:3]),pre_read=signal32(A[:,3:6]))
def choose32(values,ok,conf):
    val=values['post'];K=int(((val>0)&ok).sum())
    def top(x):
        idx=ok.nonzero().flatten()
        hit=torch.zeros_like(ok)
        if K:hit[idx[torch.topk(x[idx],K,sorted=False).indices]]=True
        return hit
    ids={k:(v>0)&ok for k,v in values.items() if k in ['pre','post','photo','long','blocks']}
    ids.update(copy=torch.zeros_like(ok),inference=ok,reverse=top(-val),shuffle=top(val.roll(len(val)//2)),
               conf=top(conf),gross=top(values['gross']))
    assert all(int(ids[k].sum())==K for k in ('post','reverse','shuffle','conf','gross'))
    return ids

@torch.no_grad()
def predict32(n,src,tag):
    precise();t=time.monotonic();d=out(n,tag);files={};rows=[]
    _,q,parent=receipt(n,src);bank=samples32(n,src)
    panel=q['inputs'];assert q['source']==receipt(n,panel)[2]
    models={v:fit32(v,bank) for v in (*SOURCES,0)}
    archive(d,files,'models',**{f'v{v}_{k}':arr(t) for v,Fx in models.items() for k,t in Fx.items()})
    for name,v,i,ex in bank:
        # No outcome from v is in this regression fit. All positions in a panel share one fitted model.
        idx=ex['idx'];ok=ex['valid']
        p=get(n,panel,name);h,b=p['copy'].shape
        conf=T(get(n,panel,name+'_resize')['conf'][-1]).flatten()[idx]
        scores=compare32(models[v],ex['pre'],ex['post'],ok,idx,h,b)
        picks=choose32(scores,ok,conf)
        assert set(picks)==set(DESIGNS)
        archive(d,files,name,idx=arr(idx),**{k:arr(picks[k]) for k in DESIGNS},
            **{'score_'+k:arr(val) for k,val in scores.items()})
        for k in DESIGNS:
            m=picks[k];r=ex['inference']-ex['copy']
            row=dict(scan=n,key=name,target=v,panel=i,arm=k,used=len(idx),valid=int(ok.sum()),chosen=int(m.sum()),
                    holes=int((p['before']<.01).sum()),score=float(scores['pre'].sum()),positive=float(scores['pre'].relu().sum()),
                    raw=float(scores['pre_read'].sum()),old=float(scores['pre_copy'].sum()),
                    observed=float(signal32(r).sum()),assigned=float(signal32(r[m]).sum()),predicted=float(scores['post'][m].sum()))
            rows.append(row)
        print('FIT',n,name,len(idx),int(ok.sum()),int(picks['post'].sum()),round(row['score'],2),round(row['observed'],2),flush=True)
        table(d/'score.csv',rows)
    finish(n,tag,d,files,__file__,inputs=src,parent=parent,base=q['base'],panels=panel,arms=list(DESIGNS),
           seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',choices=SPLIT,required=True,type=int)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    for n in a.scan:predict32(n,a.src,a.out)
