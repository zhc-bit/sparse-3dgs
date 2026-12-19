"""45C8. Independent path, held-side vote, and fixed point verification."""
from . import r45_shortpath as A,r45_withdrawread as V
from .r45_c7score import FRESH,parts
from .r45_withdrawread import U,table,H,subset,rec,meta,W,np,Path,argparse,time
def verify(n,name,d,v,old):
    a=subset(table(d,'proposals',v),n,name);z=subset(table(d,'details',v),n,name)
    p,r,b,g=A.get(n,name,old)
    y=A.weighted(r['rgb']);u=A.weighted(r['texture']);xx=np.arange(97)
    f=f'{n}-{name}.npz'
    with np.load(rec.match(d/f,v['files'][f]),allow_pickle=False) as data:arrays=dict(data)
    tests={};best={};alt={}
    for index,(t,s,j) in enumerate(zip(p['task'],p['side'],p['grid'])):
        end=48+.25*(j-48);other=1-s
        curve=y[t,s]
        x=xx[(xx>=min(48,end))&(xx<=max(48,end))]
        floor=min(curve[x].min(),np.interp(end,xx,curve))-curve[48]
        ok=[];harm=[]
        for k in (s,other,2):
            t1=np.interp(end,xx,u[t,k]);c=np.interp(end,xx,y[t,k]);base=y[t,k,48]
            ok.append(t1>=.02 and c>=.50 and c-base>=.01)
            harm.append(u[t,k,48]>=.02 and base>=.50 and c-base<-.01)
        safe=ok[0] and floor>=-.01;check=any(ok[1:]) and not any(harm[1:])
        assert bool(safe)==bool(arrays['safe'][index]) and bool(check)==bool(arrays['check'][index])
        assert abs(floor-arrays['drop'][index])<1.e-10
        tests[index]=(safe,check)
        for k in A.TOGGLE:
            h=(t,s,k);val=(-p[k][index],abs(j-48),s,j,index)
            if h not in best or val<best[h]:best[h]=val
    for j,row in enumerate(a):
        assert int(row['task'])==j and float(row['C7'])==float(b[j]['Reproject'])
        assert float(z[j]['K'])==float(g[j]['K'])
        for k in ('Path','Third',*A.TOGGLE):
            key=k if k in A.TOGGLE else 'Reproject';allowed=[]
            for s in range(2):
                pair=best.get((j,s,key))
                if pair is None or -pair[0]<.04:continue
                x=pair[-1];own,other=tests[x]
                if (own if k=='Path' else other if k=='Third' else own and other):allowed.append(pair)
            conflict=False
            if len(allowed)==2:
                one,two=[p['delta'][v[-1]] for v in allowed]
                conflict=one*two<0. or abs(one-two)>.002
            m=-1 if conflict or not allowed else min(allowed)[-1]
            assert int(float(z[j][k+'_row']))==m and float(row[k])==(0. if m<0 else p['delta'][m])
        assert bool(float(row['Reproject']))==bool(float(row['SameSites']))
    return a,z
def losses(n,k,a,z,t):
    labels=H.vector(a,'cls').astype(int);depth=H.vector(t,'depth');measured=depth>.1
    d0=H.vector(t,'center')-depth;first=abs(d0)*1.e3
    far=H.vector(a,'C7');prev=abs(d0+far)*1.e3
    mask=H.vector(a,'Reproject');now=abs(d0+mask)*1.e3
    fixed=H.vector(z,'C7safe')>0.;checked=H.vector(z,'C7valid')>0.
    passed=fixed&checked;hit=mask!=0.;prevhit=far!=0.
    assert not np.any(passed&~prevhit) and not np.any(hit&~prevhit)
    out=[]
    for group,idx in parts(labels):
        assert (hit&idx).sum()==((H.vector(a,'ByCount')!=0)&idx).sum()
        for band,m in [('all',measured),('0to1',first<=1.),('1to5',(first>1.)&(first<=5.)),
                   ('5to11',(first>5.)&(first<=11.)),('11to20',(first>11.)&(first<=20.)),('over20',first>20.)]:
            use=m&measured&idx
            c=lambda u:int((u&use).sum())
            change=lambda e:float((first-e)[use].sum())
            oldfix=(first>5)&(prev<=5);olderr=(first<=5)&(prev>5)
            out.append(dict(scan=n,model=k,group=group,band=band,valid=int(use.sum()),old=c(prevhit),
                raw_bad=c(prevhit&(H.vector(z,'C7gain')<0)),own=c(fixed),third=c(checked),joint=c(passed),
                priorFix=c(oldfix),priorHarm=c(olderr),ownLost=c(oldfix&~fixed),ownProtected=c(olderr&~fixed),
                jointLost=c(oldfix&~passed),jointProtected=c(olderr&~passed),conflict=c(H.vector(z,'Reproject_conflict')>0.),
                active=c(hit),changed=c(hit&(far!=mask)),base5=c(first<=5.),hit5=c(now<=5.),
                win=c((first>5.)&(now<=5.)),loss=c((first<=5.)&(now>5.)),reduction=change(now),previous=change(prev)))
    return out
def run(t,h):
    start=time.monotonic();d=A.folder(t);rec.match(d/'verified.json',h);v=rec.verify(d)
    assert v['n']==3981 and v['request']['locked']==A.LOCK
    for name,pin in v['request']['code'].items():rec.match(Path(__file__).parent/name,pin)
    old=A.old();data={(n,k):verify(n,k,d,v,old) for n in rec.DEV for k in W.SAMPLES}
    truth={'Original':U.ref(),'Repeat':V.baseline(FRESH)[2]}
    scores=[];alt=[];cases=[]
    for (n,k),(a,z) in data.items():
        b=subset(truth[k],n)
        ref=U.score(n,k,v['columns'],a,z,b)
        m=V.independently(n,k,a,b);V.validate(m,ref);scores+=ref;alt+=m
        cases+=losses(n,k,a,z,b)
    summary=V.reduce(alt)
    for row in summary:V.show(row)
    for name in W.SAMPLES:
        s=[x for x in cases if x['group']=='weak' and x['band']=='all' and x['model']==name]
        print('MECHANISM',name,*(sum(x[k] for x in s) for k in ('old','raw_bad','own','third','joint','priorFix','priorHarm',
             'ownLost','ownProtected','jointLost','jointProtected','conflict','active','changed')))
    dst=A.folder(t,'score')
    req=dict(tag=t,pin=h,proposals=A.LOCK,original=U.PIN,repeat=FRESH,**meta(__file__,A.__file__,V.__file__,U.__file__))
    rec.put(dst/'request.json',req);files=[dst/'request.json']
    for k,z in [('metrics',scores),('independent',alt),('summary',summary),('cases',cases)]:
        p=dst/(k+'.csv');rec.table(p,z);files.append(p)
    assert len(cases)==240 and len(alt)==len(v['columns'])*8*5
    rec.seal(dst,req,files,seconds=time.monotonic()-start)
    rec.verify(dst,req);print('C8_SCORED',rec.sha(dst/'verified.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--pin',required=True)
    q=p.parse_args();run(q.tag,q.pin)
