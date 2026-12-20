"""45C13. Read-only side diagnostics after locking one proposal per pixel."""
from . import r45_claims as J,r45_relread as V
from .r45_claims import G,O,B,S,C,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc
from statistics import mean
from collections import defaultdict
COUNTS=('raw','active','inside','front','back','invalid','right','add','lost','harm','repair','changed','prior_ok',
        'miss','miss_fix','existing_fix','bad20','before_bad','after_bad')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C13-audit'/t)
def book(h):
    p=J.root('side1')/'sealed';rec.match(p/'verified.json',h);q=rec.verify(p)['request']
    assert q['prior']==J.PIN and q['tag']=='side1'
    for n,w in q['code'].items():rec.match(Path(__file__).parent/n,w)
    return q['pins']
def inputs(n,pin):
    d=J.root('side1')/f'scan{n}'
    rec.match(d/'verified.json',pin);r=rec.verify(d)
    v=rk.arr(d/'claims.npz')
    assert r['digest']==L.digest(v) and r['request']['scan']==n
    masks=J.unpack(v)
    a,_,dep,proof=V.locked(n)
    assert r['request']['base']==L.digest(a)
    ix=v['row']
    assert np.array_equal(ix,J.first(a))
    assert np.array_equal(v['id'],a['id'][ix]) and np.array_equal(v['task'],a['task'][ix])
    arr={k:a[k][ix] for k in ('id','Front','Back')}
    y,b=V.domain(arr,dep)
    assert np.array_equal(y,dep.reshape(-1)[v['id']])
    return v,masks,y,b,proof
def assess(n,v,masks,y,b):
    idx=v['id'];task=v['task'].astype('i4');group=task*2+idx//1920000
    ok=~b['invalid'];old=v['original'];miss=old<=10.
    denom=int(ok.sum());assert denom>0 and len(np.unique(idx))==len(idx)
    e=np.where(miss,200.,np.minimum(200.,np.abs(old-y)))
    actual=ok&(e<=5.);hu=ok&(e<=20.);L0=e[ok].mean()
    rows=[];detail=[];budgets=[];frozen=v['protect']
    assert set(b)=={'front','back','inside','invalid'} and (sum(x.astype('i4') for x in b.values())==1).all()
    for g in np.unique(group):
        sc=group==g
        budgets.append(dict(scan=n,task=int(g)//2,cam=CAM[g%2],n=int(sc.sum()),valid=int((sc&ok).sum()),
            target=int((sc&b['inside']).sum()),guard=int((sc&frozen).sum()),known=int((sc&masks['Domain']).sum()),
            oldmiss=int((sc&ok&miss).sum()),oldgood=int((sc&actual).sum())))
    for alg in J.SHIFT:
        z=v['z'+alg];assert z.min()>100. and np.isfinite(z).all()
        new=np.minimum(200.,np.abs(y-z));delta=e-new
        fixed=(e>5.)&(new<=5.);broken=(e<=5.)&(new>5.)
        for key,mask in masks.items():
            active=mask&ok
            count=int(active.sum());invalid=int((mask&~ok).sum());raw=int(mask.sum())
            assert raw==count+invalid and not (mask&frozen).any()
            x=dict(scan=n,rule=key,arm=alg,N=len(e),valid=denom,protected=int(frozen.sum()),oldgood=int(actual.sum()),
                  n20=int(hu.sum()),L0=L0,raw=raw,active=count,invalid=invalid,
                  inside=int((mask&b['inside']).sum()),front=int((mask&b['front']).sum()),back=int((mask&b['back']).sum()),
                  right=int((active&(new<=5.)).sum()),add=int((fixed&active).sum()),lost=int((broken&active).sum()),
                  harm=int((hu&active&(new>20.)).sum()),repair=int((active&(e>20.)&(new<=20.)).sum()),
                  changed=int((active&(np.abs(old-z)>1.e-6)).sum()),prior_ok=int((active&actual).sum()),
                  miss=int((active&miss).sum()),miss_fix=int((active&miss&fixed).sum()),
                  existing_fix=int((active&~miss&fixed).sum()),bad20=int((active&(new>20.)).sum()),
                  before_bad=int((ok&(e>20.)).sum()),after_bad=int((ok&np.where(mask,new>20.,e>20.)).sum()))
            gain=delta[active].sum()/denom
            assert x['add']==x['existing_fix']+x['miss_fix'] and x['add']-x['lost']==x['right']-x['prior_ok']
            assert x['harm']-x['repair']==x['after_bad']-x['before_bad']
            assert x['inside']+x['front']+x['back']==count
            val=np.where(mask,new,e)[ok]
            assert abs(L0-val.mean()-gain)<1.e-8 and int((val<=5.).sum())==int(actual.sum())+x['add']-x['lost']
            x.update(dL=gain,L200=L0-gain,net=(x['add']-x['lost'])/denom,H20=x['harm']/denom,
                H20good=x['harm']/max(1,x['n20']),coverage=count/denom,
                purity=x['inside']/count if count else '',precision=x['right']/count if count else '',
                miss_gain=delta[active&miss].sum()/denom,hit_gain=delta[active&~miss].sum()/denom)
            rows.append(x)
            if alg=='Pair':
                g=group[active]
                agg=lambda v:np.bincount(g,weights=v[active],minlength=48)
                parts={k:agg(w) for k,w in [('count',ok),('target',b['inside']),('add',fixed),
                    ('lost',broken),('loss',delta),('damage',hu&(new>20.)),('miss',miss)]}
                for u in np.unique(group):
                    detail.append(dict(scan=n,task=int(u)//2,cam=CAM[u%2],rule=key,**{k:y[u] for k,y in parts.items()}))
    for depth in J.SHIFT:
        for j in (90,*J.COV):
            z=[r for r in rows if r['arm']==depth and r['rule'] in [k+str(j) for k in J.RANK]]
            assert len(z)==5 and len({r['raw'] for r in z})==1
    return rows,detail,budgets
def read(n,t,h,pin):
    start=time.monotonic();v,m,y,b,proof=inputs(n,pin);p=root(t)/f'scan{n}'
    req=dict(scan=n,tag=t,prior=h,pin=pin,proof=proof,**S.meta(__file__,J.__file__,G.__file__,V.__file__))
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);files=[p/'request.json']
    rows,detail,budgets=assess(n,v,m,y,b)
    for k,d in [('rows',rows),('by_task',detail),('denominator',budgets)]:
        f=p/(k+'.csv');rec.table(f,d);files.append(f)
    rec.seal(p,req,files,seconds=time.monotonic()-start);rec.verify(p,req)
    x,=[r for r in rows if r['rule']=='Pair90' and r['arm']=='Pair']
    print('CLAIM_AUDIT',n,x['active'],x['add'],x['lost'],round(x['dL'],6),flush=True)
def seal(t,h,pins):
    d=root(t)/'all';scenes={};tables={k:[] for k in ('rows','by_task','denominator')};avg=[]
    for n in rec.DEV:
        p=root(t)/f'scan{n}';q=rec.verify(p)['request']
        assert q['scan']==n and q['tag']==t and q['prior']==h and q['pin']==pins[str(n)]
        scenes[str(n)]=rec.sha(p/'verified.json')
        for k in tables:tables[k]+=V.table(p/(k+'.csv'))
    for arm in J.SHIFT:
        for key in J.NAMES:
            u=[r for r in tables['rows'] if r['arm']==arm and r['rule']==key]
            assert len(u)==4 and len(set(x['scan'] for x in u))==4
            row=dict(rule=key,arm=arm)
            for k in ('N','valid','protected','n20','oldgood',*COUNTS):row[k]=sum(int(x[k]) for x in u)
            for k in ('dL','L0','L200','net','coverage','purity','precision','H20','H20good','miss_gain','hit_gain'):
                z=[float(x[k]) for x in u if x[k]!='']
                row[k]=mean(z) if z else ''
            row.update(defined=sum(bool(int(x['active'])) for x in u),
                 wins=sum(float(x['dL'])>0 and float(x['net'])>0 for x in u),maxH=max(float(x['H20']) for x in u))
            assert abs(row['miss_gain']+row['hit_gain']-row['dL'])<1.e-8
            avg.append(row)
    z={r['rule']:r for r in avg if r['arm']=='Pair'}
    x=z['Pair90'];controls=[z[k+'90'] for k in J.RANK[1:]]
    gate=x['wins']>=3 and x['maxH']<=.005 and all(x['net']>r['net'] and x['dL']>r['dL'] for r in controls)
    tables['average']=avg
    req=dict(tag=t,prediction=h,scenes=scenes,**S.meta(__file__,J.__file__,V.__file__))
    files=[]
    for k,v in tables.items():
        f=d/(k+'.csv');rec.table(f,v);files.append(f)
    rec.seal(d,req,files,passed=bool(gate));rec.verify(d,req)
    print('CLAIM_SCORED',rec.sha(d/'verified.json'),gate,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='read1');p.add_argument('--lock',required=True)
    q=p.parse_args();assert __debug__;cv2.setNumThreads(1);refs=book(q.lock)
    for n in rec.DEV:read(n,q.tag,q.lock,refs[str(n)]);gc.collect()
    seal(q.tag,q.lock,refs)
