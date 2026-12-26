"""58A common-support postseal diagnostic. Distinguish replacement of a
measurement from moving its supporting chart, compare to plain Fine and U70."""
import sys,torch,gc
from pathlib import Path
import r58_exchange as E
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
P=sha(Path(__file__).resolve());OUT=J/'reports/58Read'/P[:12]
LOCK='be09f95af0c30c4baa9eaf9e2f587d5b4afc0105cca8f28eaf3769b156a0aed0'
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
    obs,details,base=E.collect(n,trip,w,u,v,b)
    obs.update(base)
    positions=endpoints(n,'R58A',LOCK,E.TAGS,obs,trip,w,u,b)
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
    for t in E.TAGS:
        m,d,raw,sol,med=fields[t]
        fine=fields['Fine'][0];a=m&~orig
        ref=details[t];assert ref['added']==int(a.sum())
        counts.append(dict(scan=n,tag=t,added=int(a.sum()),overlay=int((a&fine).sum()),gain=int((a&~fine).sum()),
            lost=int((fine&~m).sum()),diff=ref['diff'],new_ties=int((a&T(w['keep']).bool()).sum()),
            outside=sum(x['outside'] for x in ref['pairs']),gradient=sum(x['gradient'] for x in ref['pairs'])/6.))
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
    spec=read(J/'results/R58A/dev.json')
    assert spec['program']==E.P and spec['scenes']==list(S.DEV)
    locks={};rows=[];qty=[]
    for n in S.DEV:
        p=OUT/f'scan{n}';req=dict(scan=n,code=P,parent=E.P,input=LOCK,fine=E.FINE,base=PIN)
        scan(n,p,req);locks[str(n)]=sha(p/'verified.json')
        rows+=S.A.table(p/'events.csv');qty+=S.A.table(p/'counts.csv')
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['tag','parent','part'],[l for l in rows[0] if l not in ('scan','tag','parent','part')])
    totals=[]
    for t in E.TAGS:
        col=[a for a in qty if a['tag']==t];assert len(col)==4
        tot={k:sum(int(r[k]) for r in col) for k in ['added','overlay','gain','lost','new_ties','outside']}
        totals.append(dict(tag=t,**tot,gradient=sum(float(r['gradient']) for r in col)/4.,diff=sum(float(r['diff']) for r in col)/4.))
    d=OUT/'summary'
    for key,fields in [('contrib','rate raw solve median'),('abs','before after hit1 hit5'),('net','direct1 solve1 med1')]:
        S.compact(d/'short',key,('tag parent part '+fields).split(),avg,7)
    S.compact(d/'short','counts',list(totals[0]),totals,7)
    S.record(d,dict(code=P,locks=locks,note='Contribution divided by all valid source samples within each scene then equal scenes. No read means original U70 proposal.'),
         dict(events=rows,counts=qty,avg=avg,totals=totals))
if __name__=='__main__':main()
