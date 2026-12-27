"""Source-level post-seal audit for 58B/58C against the exact same center-window result."""
import sys,torch,gc
from pathlib import Path
import r58_exchange as E
import r58_support as U,r58_fork as W
TAGS=U.TAGS+W.TAGS
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
P=sha(Path(__file__).resolve());OUT=J/'reports/58Ablate'/P[:12]
LOCK={'R58B':'b766450c42fda40d77a0f943ac3b1ce0fa73ba373c7279afb92872d266e638bf','R58C':'5ebd44b145fbfe53c71ca4634bee34cc67c4145e486c425c3078335f91242d45'}
def endpoints(n,task,digest,tags,obs,trip,w,u,b):
    root=J/'results'/task;p=root/f'scan{n}'
    meta=read(p/'sealed.json',read(root/'dev-sealed.json',digest)[str(n)])
    values,_=E.refine(n,w,u,b,{t:obs[t] for t in tags})
    out={}
    for t in tags:
        f=t+'-state.npz';state=load(R.match(p/f,meta['tables'][f]))
        R.match(p/t/'verified.json',meta['cells'][t]);pr=R.verify(p/t)
        assert B.sig(state)==B.sig(values[t][0])==pr['request']['data'],t
        out[t]=T(state['z'])*1000.,T(load(p/t/'median.npz')['z'])*1000.
    return out
def scan(n,p,req):
    if (p/'verified.json').is_file():R.verify(p,req);return
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    R.put(p/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    obs,di,base=U.collect(n,trip,w,u,b)
    other,dj,b2=W.collect(n,trip,w,u,b)
    assert all(torch.equal(base[t][key],b2[t][key]) for t in base for key in base[t])
    obs.update(other)
    assert list(obs)==TAGS
    obs.update(base)
    positions=endpoints(n,'R58B',LOCK['R58B'],U.TAGS,obs,trip,w,u,b)
    positions.update(endpoints(n,'R58C',LOCK['R58C'],W.TAGS,obs,trip,w,u,b))
    positions.update(endpoints(n,'R54C',E.FINE,['Fine','Small'],obs,trip,w,u,b))
    proof=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    R.match(src/'U70/verified.json',proof['cells']['U70']);R.verify(src/'U70')
    positions['U70']=T(v['z'])*1000.,T(load(src/'U70/median.npz')['z'])*1000.
    orig=T(b['valid']).bool();obs['U70']=dict(cycle=T(b['d']),cycle_valid=orig)
    R.put(p/'evidence.json',{t:dict(z=k.rawsha(k.arr(a)),med=k.rawsha(k.arr(c)),read=k.rawsha(k.arr(obs[t]['cycle'])),
        mask=k.rawsha(k.arr(obs[t]['cycle_valid']))) for t,(a,c) in positions.items()})
    target=T(X.profiles(n,w)[0],torch.float64);ok=target>0.;count=int(ok.sum())
    error=lambda x:(x.double()-target).abs().clamp_max(20.)
    z=T(u['z'])*1000.;fields={}
    for t,(a,med) in positions.items():
        mask=obs[t]['cycle_valid'];d=obs[t]['cycle']
        fields[t]=(mask,d,error(z+mask*d),error(a),error(med))
    counts=[];rows=[]
    for t in TAGS:
        m,d,raw,sol,med=fields[t]
        fine=fields['Fine'][0];a=m&~orig
        if t in W.TAGS:assert not (fine&~m).any() and int((a&~fine).sum())==sum(e['added'] for e in dj)
        counts.append(dict(scan=n,tag=t,added=int(a.sum()),overlay=int((a&fine).sum()),gain=int((a&~fine).sum()),
            lost=int((fine&~m).sum()),diff=float(abs(d-fields['Fine'][1])[fine&a].mean()),new_ties=int((a&T(w['keep']).bool()).sum()),
            votes=int((a&~fine).sum()),back=int((fine&~m).sum())))
        for parent_name in ['Fine','U70']:
            r,dr,x,y,g=fields[parent_name]
            regs=dict(all=ok,added=a,common=a&fine,novel=a&~fine,drop=fine&~m,absent=~fine&~m,old=orig)
            for key,select in regs.items():
                mask=ok&select;size=int(mask.sum())
                if not size:continue
                mean=lambda z:float(z[mask].double().mean())
                gain=lambda b,c:mean(b-c)*size/count
                net=lambda b,c:100.*mean((c<=1.).double()-(b<=1.).double())
                rows.append(dict(scan=n,tag=t,parent=parent_name,part=key,count=size,rate=size/count,
                    before=mean(x),after=mean(raw),raw=gain(x,raw),solve=gain(y,sol),median=gain(g,med),
                    direct1=net(x,raw),solve1=net(y,sol),med1=net(g,med),hit1=100*mean(raw<=1),
                    hit5=100*mean(raw<=5),readelta=mean((d-dr).abs())))
    R.table(p/'counts.csv',counts);R.table(p/'events.csv',rows)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
    print('READ',n,len(rows),flush=True)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    for task,program in zip(LOCK,[U.P,W.P]):
        spec=read(J/f'results/{task}/dev.json');assert spec['program']==program and spec['scenes']==list(S.DEV)
    locks={};rows=[];qty=[]
    for n in S.DEV:
        p=OUT/f'scan{n}';req=dict(scan=n,code=P,parent=E.P,input=LOCK,fine=E.FINE,base=PIN)
        scan(n,p,req);locks[str(n)]=sha(p/'verified.json')
        rows+=S.A.table(p/'events.csv');qty+=S.A.table(p/'counts.csv')
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['tag','parent','part'],[l for l in rows[0] if l not in ('scan','tag','parent','part')])
    totals=[]
    for t in TAGS:
        col=[a for a in qty if a['tag']==t];assert len(col)==4
        tot={k:sum(int(r[k]) for r in col) for k in ['added','overlay','gain','lost','new_ties']}
        totals.append(dict(tag=t,**tot,diff=sum(float(r['diff']) for r in col)/4.))
    d=OUT/'summary'
    for key,fields in [('contrib','rate raw solve median'),('abs','before after hit1 hit5'),('net','direct1 solve1 med1')]:
        S.compact(d/'short',key,('tag parent part '+fields).split(),avg,7)
    S.compact(d/'short','counts',list(totals[0]),totals,7)
    S.record(d,dict(code=P,locks=locks,note='Contribution divided by all valid source samples within each scene then equal scenes. No read means original U70 proposal.'),
         dict(events=rows,counts=qty,avg=avg,totals=totals))
if __name__=='__main__':main()
