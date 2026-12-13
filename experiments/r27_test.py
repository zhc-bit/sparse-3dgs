"""27G2. Pose-fitting and held-out inverse-color readout for all precommitted trajectories.
All comparisons, including the previous primary, are rerun from the same control images.
"""
from .r27_query import *
from collections import defaultdict
from .r27_match import verified27

def utilities(x):
    a=int(x['positive'])+int(x['texture'])+int(x['novel'])
    hit=int(int(x['unsafe'])>0)
    return dict(pos=a,false=int(x['unsafe']),incident=hit,safe=int(x['strict']),offsets=int(x['allpos']),
            response=a/5.,gain=a/5.-hit,twice=a/5.-2.*hit)
def policies(n,scored,choices):
    selected=[];DB=defaultdict(list)
    for r in scored:
        if r['rule']=='verified':DB[r['task'],r['method']].append(r)
    for (j,m),lst in DB.items():
        R={x['idx']:utilities(x) for x in lst}
        assert len(R)==len(lst)
        names=[k for k in next(iter(R.values()))]
        sides=[x for x in choices if int(x['task'])==j]
        assert {q['policy'] for q in sides}==set(RULES)
        blank={k:0 for k in names};oracle=max([0.]+[x['gain'] for x in R.values()])
        def add(k,i,ask,rec):
            selected.append(dict(scan=n,task=j,method=m,policy=k,idx=i,query=ask,options=len(R),**rec,
                                 regret=oracle-rec['gain']))
        for s in sides:
            i=int(s['idx']);u=int(s['query']);add(s['policy'],i,u,R[i] if u else blank)
        add('none',-1,0,blank)
        add('uniform',-1,1,{k:np.mean([r[k] for r in R.values()]) for k in names})
        i=max(R,key=lambda a:(R[a]['gain'],R[a]['safe'],R[a]['offsets']))
        add('hindsight',i,int(oracle>0),R[i] if oracle>0 else blank)
        best=max(R,key=lambda a:(R[a]['safe'],R[a]['offsets'],R[a]['gain']))
        add('anysafe',best,1,R[best])
    return selected
def run(n,out,net,forecast,src='25A2'):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out27(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);files={}
    opt=[];choices=[];past={};saved={}
    if b27(n,'27G1')[1]['records']:
        opt=rows(verified27(n,'27G1','forecasts.csv'))
        choices=rows(verified27(n,'27G1','choices.csv'))
        past={(int(x['task']),x['method'],x['rule']):x for x in rows(verified27(n,'27E3','decisions.csv'))}
        saved={(int(x['task']),x['case']):x['hash'] for x in rows(verified27(n,'27E1','poses.csv'))}
    A=[];P=[];S=[];D=[]
    for j,B,X,r in task_list(n,src):
        assert digest(fuse([G,B]))==r['action'];origin=Q[int(r['cam'])][-1]
        for q in [v for v in opt if int(v['task'])==j]:
            idx,v,a,b,old=(int(q[k]) for k in ['idx','cam','a','b','primary'])
            inputs=stimuli(n,j,B,X,v,a,b,G,origin);s=dict(scan=n,task=j,idx=idx,cam=v,a=a,b=b,primary=old)
            rec=[];pack={}
            for cond in CASES:
                images=[o['case'][cond] for o in inputs]
                check=hashlib.sha256(np.stack(images).tobytes()).hexdigest()
                if old:assert saved[j,cond]==check
                pair=[]
                for side,o in enumerate(inputs):
                    K,E=o['K'],o['E'];ini=perturb(E,side)
                    with torch.inference_mode():pose,diag=estimate(net,K,ini,images[side],G,X)
                    px,mm,deg=measured(X,K,E,pose)
                    P.append(dict(**s,case=cond,side=side,hash=check,px=px,mm=mm,deg=deg,**diag))
                    pack[cond+'pose'+str(side)]=pose if pose is not None else np.full((4,4),np.nan)
                    pair.append((K,pose))
                result=score_case(G,B,X,origin,pair,images)
                if result is not None:pack[cond]=result[0];pack[cond+'_counts']=result[1]
                for y in decode(result):rec.append(dict(**s,case=cond,**y))
                if len(rec)%25==0:io.put(d/'progress.json',dict(task=j,idx=idx,case=cond,seconds=time.monotonic()-t))
            A.extend(rec)
            for y in summarize(rec):
                S.append(dict(**s,**y))
                if old:
                    y0=past[j,y['method'],y['rule']]
                    fields=[k for k in y if k not in ['method','rule'] and int(y[k])!=int(y0[k])]
                    D.append(dict(**s,method=y['method'],rule=y['rule'],changed=len(fields),fields='|'.join(fields) or 'none',
                            oldstrict=int(y0['strict']),newstrict=int(y['strict'])))
            name='option'+str(idx)+'.npz'
            io.npz_atomic(d/name,off=OFF,methods=np.array(CH),**pack);files[name]=io.sha(d/name)
            for title,body in [('profiles',A),('poses',P),('decisions',S),('replay',D)]:
                if body:table(d/(title+'.csv'),body)
            io.put(d/'progress.json',dict(task=j,idx=idx,complete=len(A),files=files))
            print('TEST',n,j,idx,len(A),len(S),sum(x['changed'] for x in D),round(time.monotonic()-t,1),flush=True)
    assert len(A)==len(opt)*len(CASES)*len(CH) and len(P)==len(opt)*len(CASES)*2
    pol=policies(n,S,choices);assert len(pol)==len(past)//3*(len(RULES)+4)
    if pol:
        table(d/'policies.csv',pol)
        for name in ['profiles','poses','decisions','replay','policies']:files[name+'.csv']=io.sha(d/(name+'.csv'))
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),forecast=forecast,
                  records=len(A),decisions=len(S),policies=len(pol),replay_changes=sum(x['changed'] for x in D),
                  model=SHA,seconds=time.monotonic()-t))
    print('DONE',n,len(A),len(P),len(S),len(pol),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();forecast=lock27('27G1');net=getnet()
    assert sum(b27(n,'27G1')[1]['records'] for n in NS)==69
    for n in a.scan:run(n,a.out,net,forecast)
