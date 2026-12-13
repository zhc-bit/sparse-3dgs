"""24B5. Scene-balanced outcome tables and counterfactual pair regret.
Offline decisions use full information only where explicitly marked as oracles.
"""
from .r24_worlds import *
from .r23_pair import rows
FIELDS='L delta rel net5 within miss lost filled hurt5 save5 psnr ssim'.split()
def select(n,dataset,act,choices):
    index={(int(q['cam']),q['arm']):q for q in dataset}
    base=index[-1,'std'];keys=set(method for i,method in index if i>=0)
    assert len(dataset)==len(index)
    choices={(int(x['pair']),x['method']):x for x in choices}
    records=[];scenes=[];exposure=[]
    for arm in sorted(keys):
        def values(x):return {k:float(x[k]) for k in FIELDS}
        for j,(u,v) in enumerate(PAIRS):
            a,b=[index[t,arm] for t in (u,v)]
            true={u:a,v:b,-1:base};winner=u if float(a['L'])<=float(b['L']) else v
            best=float(true[winner]['delta']);option=max(best,0.)
            ranks={k:int(x['choice']) for (i,k),x in choices.items() if i==j}
            ranks.update({k+'_opt':int(x['optional']) for (i,k),x in choices.items() if i==j and k in ('risk20','risk200','net5','source')})
            ranks.update(left=u,right=v,uniform=-2,oracle=winner,oracle_opt=winner if best>0 else -1,no_obs=-1)
            for policy,x in ranks.items():
                if x==-2:
                    y={k:.5*(float(a[k])+float(b[k])) for k in FIELDS}
                    win=.5;benefit=.5*sum(float(t['delta'])>0 for t in (a,b));loss=1.-benefit
                    worst=max(float(t['H']) for t in (a,b))
                else:
                    y=values(true[x]);worst=float(true[x]['H'])
                    win=float(x==winner);benefit=float(y['delta']>0.);loss=float(y['delta']<0.)
                y['rel']*=100.
                records.append(dict(scan=n,arm=arm,kind=base['kind'],part=base['part'],policy=policy,pair=j,chosen=x,winner=winner,
                    win=win,calls=int(x!=-1),improved=benefit,worse=loss,missed=int(x==-1 and best>0.),
                    gain_vs_uniform=y['delta']-.5*(float(a['delta'])+float(b['delta'])),regret=option-y['delta'],worst=100.*worst,**y))
        for name in ranks:
            subset=[q for q in records[-len(ranks)*4:] if q['policy']==name]
            assert len(subset)==4
            scenes.append(dict(scan=n,arm=arm,kind=base['kind'],part=base['part'],policy=name,
                **{k:float(np.mean([x[k] for x in subset])) for k in FIELDS+['gain_vs_uniform','regret']},
                worst=max(t['worst'] for t in subset),**{k:sum(t[k] for t in subset) for k in ['win','calls','improved','worse','missed']}))
        for v in TARGETS:
            x=index[v,arm];y=values(x);y['rel']*=100.
            exposure.append(dict(scan=n,arm=arm,kind=base['kind'],part=base['part'],cam=v,worst=float(x['H'])*100,**y))
    return records,scenes,exposure
def run(src,out,policy):
    from collections import defaultdict
    srcs=lock24(src);plans=lock24(policy)
    total=[];captures=[];allrefs=[];seals={}
    for n in NS:
        d=outdir(n,out)
        action=b24(n,src)[1]['stage']
        q=rows(valid24(n,src,'pair.csv'));dec=rows(valid24(n,policy,'choices.csv'))
        pairs=[];scene=[];exposure=[]
        for kind,part in sorted({(a['kind'],a['part']) for a in q}):
            D=[r for r in q if r['kind']==kind and r['part']==part]
            allrefs.extend([x for x in D if int(x['cam'])==-1])
            a,b,c=select(n,D,action,dec)
            pairs.extend(a);scene.extend(b);exposure.extend(c)
        total.extend(scene);captures.extend(exposure)
        files={}
        for name,data in [('decisions',pairs),('policies',scene),('exposures',exposure)]:
            p=d/(name+'.csv');table(p,data);files[p.name]=io.sha(p)
        io.put(d/'sealed.json',dict(scan=n,src=src,policy=policy,results=srcs,plans=plans,code=io.sha(Path(__file__)),files=files))
        seals[str(n)]=io.sha(d/'sealed.json')
        print('SCENE',n,len(pairs),len(scene),len(exposure),flush=True)
    r=folder('R24')/out;groups=defaultdict(list);primary=[];refs=[]
    for x in total:groups[x['arm'],x['policy'],x['kind'],x['part']].append(x)
    for (arm,method,k,p),data in sorted(groups.items()):
        assert len(data)==4 and len({x['scan'] for x in data})==4
        data.sort(key=lambda x:x['scan'])
        v=lambda t:[x[t] for x in data]
        primary.append(dict(arm=arm,policy=method,kind=k,part=p,scenes=sum(t>0 for t in v('delta')),worst=max(v('worst')),
            **{key:sum(v(key)) for key in 'win calls improved worse missed'.split()},
            **{key:float(np.mean(v(key))) for key in FIELDS+['gain_vs_uniform','regret']},
            **{'scan'+str(x['scan']):x['delta'] for x in data}))
    for arm,k,p in sorted({(x['arm'],x['kind'],x['part']) for x in allrefs}):
        a=[x for x in allrefs if (x['arm'],x['kind'],x['part'])==(arm,k,p)];assert len(a)==4
        refs.append(dict(arm=arm,kind=k,part=p,worst=100*max(float(x['H']) for x in a),
           **{f:np.mean([float(x[f]) for x in a])*(100 if f=='rel' else 1.) for f in FIELDS}))
    files={}
    for name,data in [('summary',primary),('reference',refs),('all_exposures',captures),('all_scenes',total)]:
        path=r/(name+'.csv');table(path,data);files[path.name]=io.sha(path)
    io.put(r/'verified.json',dict(source=src,policy=policy,scans=seals,files=files))
    for a in primary:
        if (a['kind'],a['part'],a['policy'])==('median','all','uniform'):
            print(a['arm'],*[round(a[f],5) for f in 'L delta worst net5 psnr scenes'.split()])
    print('DONE',len(primary),len(refs),len(captures),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='24B5');p.add_argument('--src',default='24B4')
    p.add_argument('--policy',default='24B1')
    a=p.parse_args();run(a.src,a.out,a.policy)
