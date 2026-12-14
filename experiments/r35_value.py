"""35C3 outcome audit. Same held-out rays, action addresses and number controls.
Reuse all 35C2 tile assignments. The only added information is a two-source optical budget.
"""
from .r35_answer import *
from .r35_cap import safety35,scale35,TOL35, RULES

def campaigns35(data,bundle,d,active,index,L,F,seed):
    # name, near field, far field, 0/1/2 choice per identity, number of asked tiles, strict bound
    seed0=np.random.default_rng(seed)
    perm=torch.where(index>=0)[0]
    order=perm[T(seed0.permutation(len(perm)),torch.long)]
    N=len(index);ones=index.new_ones(N)
    for name,amount in data.items():
        variants=[1] if name.endswith('Near') else [2] if name.endswith('Far') else [1,2]
        for side in variants:
            label=name+('_N' if side==1 else '_F')
            yield label,amount,ones*side,0,not name.startswith('Local')
    scale=data['Exclusive']
    def each(tiles):
        return torch.cat([tiles,tiles.new_zeros(1)])[index]
    def random_sized(a):
        u=torch.zeros_like(a);count=int((a!=0).sum());u[order[:count]]=1
        assert int(u.sum())==count
        return u
    a=each(T(d['AllOracle'],torch.long))
    yield 'AllOracle',scale,a,int(active.sum()),True
    yield 'AllOracleSame',scale,(a>0).long(),0,True
    yield 'AllOracleRandom',scale,random_sized(a),0,True
    for arm in ORDER:
        idx=T(bundle[arm],torch.long);mask=torch.zeros_like(active,dtype=torch.long)
        mask[idx]=1
        yield 'No_'+arm,scale,each(mask),0,True
        for kind in TYPES:
            name=kind+'_'+arm
            t=T(d[name],torch.long);assert (t*(1-mask)==0).all()
            a=each(t)
            yield name,scale,a,len(idx),True
            yield kind+'Same_'+arm,scale,(a!=0).long(),0,True
            yield kind+'Random_'+arm,scale,random_sized(a),0,True
            yield kind+'Sum_'+arm,data['Sum'],a,len(idx),True
            yield kind+'Old_'+arm,torch.where(a==2,data['OldFar'],data['OldNear']),a,len(idx),False

def candidate35(L,F,scale,decision):
    assert torch.isfinite(scale).all() and len(scale)==len(decision)
    raw=tuple(torch.where((decision==1)[:,None],x,y) for x,y in zip(L,F))
    return take35(scale35(raw,scale),decision!=0)

@torch.no_grad()
def evaluate35(n,tag,src,query,outcome,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    info=receipt35(n,src)[1];assert info['src']==query and not info['violations']
    assert receipt35(n,outcome)[1]['src']==query
    from .r35_state import room35
    if (room35(n,tag)/'sealed.json').exists():
        assert saved35(n,tag,lock,receipt35(n,tag)[1]['arms'])
        return
    d=out35(n,tag);files={};rows=[];guards=[];samples=[];arms=None
    for v in SOURCES:
        start=time.monotonic()
        blind=dict(scan=n,omitted=v)
        w,_,G,target,conf=fold35(n,v);k,e=target[0]
        bundle=get35(n,query,f'query{v}');index=T(bundle['index'],torch.long)
        L,F=[tuple(T(bundle[s+str(j)]) for j in range(5)) for s in ('near','far')]
        record=receipt35(n,query)[1]['fold'][str(v)]
        assert record['near']==digest(L) and record['far']==digest(F) and record['base']==digest(G)
        data={k0:T(q) for k0,q in get35(n,src,'cap'+str(v)).items()}
        decisions=get35(n,outcome,f'answers{v}')
        active=torch.bincount(index[index>=0],minlength=NT)>0
        seed=350000+n*100+v
        variants=list(campaigns35(data,bundle,decisions,active,index,L,F,seed))
        seq=[a[0] for a in variants];assert len(set(seq))==len(seq)
        if arms is None:arms=seq
        else:assert arms==seq
        prior=receipt35(n,outcome)[1]['proof'][str(v)]
        (Y,C,P),identity=held35(n,v,w,target)
        assert prior['readings']==identity
        sets,hs=limits_ref35(n,v,k,e,Y,[int(i) for i in w['ids']])
        assert prior['support']==hs
        tests=torch.ones_like(Y,dtype=torch.bool);tests[::2,::2]=False
        sources=[observe35(G,x,y) for x,y in zip(w['K'],w['E'])]
        z,_,_=observe35(G,k,e)
        other={}
        for label,scale,act,asked,strict in variants:
            layer=candidate35(L,F,scale,act)
            assert len(layer[0])==int((act!=0).sum())
            combined=fuse([G,layer]);bad=0;breaking=0
            for j,(a,b) in enumerate(zip(w['K'],w['E'])):
                h,err=safety35(combined,sources[j],a,b)
                breaking+=h['depth']
                bad+=int(h['depth']>0 or max(h['peak_rgb'],h['alpha'])>TOL35+2.e-4/.14+1.e-5)
                guards.append(dict(**blind,arm=label,src=int(w['ids'][j]),**h))
            accepted=breaking==0
            depth,_,_=observe35(combined,k,e)
            mask=act!=0
            samples.append(dict(**blind,arm=label,random_seed=seed,asked=asked,strict=int(strict),
               near=int((act==1).sum()),far=int((act==2).sum()),total=int(mask.sum()),mass=float(scale[mask].sum()),
               broken=breaking,violation=bad,commit=int(accepted),state=digest([act,scale])))
            for region in ('all','hidden','observed'):
                zone=tests&sets[region];r=metrics35(z,depth,Y,zone)
                rows.append(dict(**blind,arm=label,region=region,commit=int(accepted),**r))
                if region=='hidden':other[label]=r['net'] if accepted else 0
            del combined,depth,layer
        for f0,t in [('outcomes',rows),('safety',guards),('arms',samples)]:table(d/(f0+'.csv'),t)
        print('INCREMENT',n,v,len(variants),{k0:other[k0] for k0 in
            ('Exclusive_N','OldNear_N','LocalNear_N','AllOracle','No_Depth','Oracle_Depth','RGB_Depth','Prior_Depth')},
            round(time.monotonic()-start,1),flush=True)
    strict=sum(t['violation'] for t in samples if t['strict'])
    finish35(n,tag,d,files,__file__,tic,lock=lock,arms=arms,type='increment',src=src,violations=strict)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--query',required=True);p.add_argument('--answers',required=True)
    a=p.parse_args();lock=freeze35([a.source,a.query,a.answers],DEV)
    for n in a.scan:evaluate35(n,a.out,a.source,a.query,a.answers,lock)
