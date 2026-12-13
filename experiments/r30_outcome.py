"""30B5. All views use common candidate-union rays. Evaluate frozen rules, keeping hidden truth separate."""
from .r30_policy import *
from .r30_axis import lock30
from .r29_truth import reference29,read_truth,lock28
from .r29_audit import classify
from .r28_tracks import lens
from .r30_policy import KEYS,ALGOS
def zmm(cam,f):
    x=render0(cam,f)
    return torch.where((x['depth']>.01)&(x['alpha']>=.5),x['depth']*1000.,0.).cpu().numpy()
def scores(n,out,src,locks):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out30(n,out);par,q,h=b30(n,src);assert locks[str(n)]==h
    if not q['tasks']:
        io.put(d/'sealed.json',dict(scan=n,tasks=0,files={},pre=locks,code=io.sha(Path(__file__))))
        print('NONE',n,flush=True);return
    env=source30(n);G,Q,C,R,V,J,tasks=env
    legal=read30(n,src,'legal.csv');choices=read30(n,src,'choice.csv')
    depth,anchors,truth=read_truth(n,lock28('28D3'))
    assert b29(n,'29C2')[1]['truth']==truth
    fields={};allcams={}
    for v in TARGETS:
        K,E=lens(n,v,1.,256)
        allcams[v]=(calibration(K,E,256,256),*reference29(n,v,depth[v],anchors))
    A=[];S=[];B=[];files={}
    for (a,b),cand in index30(legal,'route task').items():
        i,j=int(a),int(b);spec=dict(scan=n,route=i,task=j)
        fields,ok,test=context30(n,i,j,env)
        assert len(cand)==4 and all(digest(fields[x['case']])==x['state'] for x in cand)
        sub=[x for x in choices if x['task']==b and x['route']==a]
        names=sub[0]['names'];focus=int(sub[0]['focus']);assert len(sub)==len(ALGOS)*2
        L={x['case']:int(x['allowed']) for x in cand};assert L['empty']==ok
        pair={int(R[i][s]) for s in ('a','b')};assert pair<=set(TARGETS) and len(pair)==2
        cases=[k for k in KEYS if L[k]]
        events={};save={}
        for v,(c,y,hidden,observed,free) in allcams.items():
            z={k:zmm(c,f) for k,f in fields.items()}
            empty=z['empty'];hit=empty>0.
            act=lambda k:(hit!=(z[k]>0.))|((z[k]>0.)&hit&(abs(z[k]-empty)>.2))
            mask=np.logical_or.reduce([act(k) for k in KEYS[1:]])
            region={'all':mask,'hidden':mask&hidden,'observed':mask&observed,'other':mask&~(observed|hidden)}
            save[f'i{v}']=np.where(mask.ravel())[0]
            save[f'z{v}']=np.stack([z[k][mask] for k in KEYS]);save[f'y{v}']=y[mask]
            save[f'h{v}']=hidden[mask];save[f'o{v}']=observed[mask]
            for k in KEYS:
                for r in classify(empty,z[k],y,region):
                    A.append(dict(**spec,view=v,side='pair' if v in pair else 'other',focus=focus,names=names,
                                  case=k,legal=L[k],**r))
                    if r['part']=='all':events[k,v,r['region']]=r
        name=f'r{i}_j{j}.npz';io.npz_atomic(d/name,**save);files[name]=io.sha(d/name)
        for side,views in [('pair',pair),('other',set(TARGETS)-pair),('total',set(TARGETS))]:
            for r in region:
                values={}
                for k in KEYS:
                    w=[events[k,v,r] for v in views]
                    values[k]={f:sum(x[f] for x in w) for f in ('num','gain','cost','old5','within5','exceed20','rescue','hurt','n20','net5','positive','negative','capped')}
                sizes=set(x['num'] for x in values.values());assert len(sizes)==1
                den=sizes.pop();best=max(values[k]['gain'] for k in cases)
                base=dict(**spec,focus=focus,names=names,side=side,region=r,allowed=len(cases),evaluable=int(den>0))
                for k in KEYS:B.append(dict(**base,case=k,legal=L[k],**values[k]))
                for x in sub+[dict(seed=z,rule='uniform',case='rand') for z in SEEDS30]:
                    k=x['case'];assert k=='rand' or k in cases
                    cur=values[k] if k!='rand' else {p:np.mean([values[a][p] for a in cases]) for p in values['add']}
                    gain=cur['gain']
                    assert gain<=best+.00001
                    S.append(dict(**base,seed=int(x['seed']),rule=x['rule'],case=k,**cur,
                        best=best,regret=best-gain,vsnominal=gain-values['add']['gain'],
                        mean=gain/den if den else None,net20=cur['rescue']-cur['hurt']))
        table(d/'outcome.csv',S);table(d/'counterfactual.csv',B);table(d/'physical.csv',A)
        io.put(d/'progress.json',dict(task=j,route=i,outcomes=len(S),files=files,seconds=time.monotonic()-t))
        print('AUDIT',n,i,j,len(S),round(time.monotonic()-t,2),flush=True)
    assert len(S)==q['tasks']*12*2*(len(ALGOS)+1)
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,tasks=q['tasks'],pre=locks,truth=truth,rows=len(S),
         code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(S),len(B),len(A),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='30B5');p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    a=p.parse_args();locks=lock30('30B4')
    with torch.no_grad():
        for n in a.scan:scores(n,a.out,'30B4',locks)
