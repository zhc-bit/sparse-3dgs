"""G7 fixed image budgets. Reference measurements are imported only after both locks are available."""
from . import r44_dose as D,r44_rankscore as H
from .r44_dose import T,G,R,A,rec,np,torch,sh,Path,gc,argparse,ARMS,SUBSETS,DEV,RATES
from .r44_rankscore import W,N,geo,mean,math
PIN={'dev':('g7a','6bf45402e3ee01a2b7abd76f66b105dcf8f3c948e31badb892b0bd711c3aa377'),
     'prior':('k3a','d6a4558fdf11ab4dc8e3d476425f63ea71b1e0e9f489ccadf6c765cc21f14e40')}
def verify(group):
    t,h=PIN[group];f=D.root(t)/'sealed'
    rec.match(f/'verified.json',h);a=rec.verify(f)['request']
    assert a['origin']==D.CASES[group][1] and a['group']==group and a['tag']==t
    assert a['arms']==list(ARMS) and a['rates']==list(RATES)
    for k,v in a['code'].items():rec.match(Path(__file__).parent/k,v)
    return {(int(r['scan']),int(r['camera'])):r for r in A.table(f/'orders.csv')}
def collect(n,i,pack,ref,photo,y,sets,zones,m,b,claim):
    ranks,extra=D.order(n,i,pack,ref);row=D.sealrow(n,i,pack,ranks,extra)
    assert {k:str(v) for k,v in row.items()}==claim
    z=pack['z'].astype('f8')*1000.
    px=pack['index'].astype('i8');assert len(px)==int(ref['raw'])==len(z)
    fg=sets['fg'][0];use=fg&(y>0);idx=torch.as_tensor(px,device=y.device)
    at=lambda field:sh.numpy(field.flatten()[idx])
    sel=at(use);miss=~at(fg);gt=at(y).astype('f8');error=np.abs(z-gt)
    bucket=torch.full_like(use,-1,dtype=torch.int8);bucket[use]=(zones%8).to(torch.int8)
    hidden=at(bucket)==2
    ok=(error<=5.)&sel;gross=(error>20.)&sel
    nvalid=int(use.sum());nraw=y.numel();pixels=photo.reshape(-1,3)[idx]
    err=lambda c:(torch.as_tensor(pack[c],device=pixels.device).clamp(0.,1.)-pixels).square().mean(-1).double()
    change=sh.numpy(err('after')-err('before'))
    diff=np.where(sel,200.-np.minimum(200.,error),0.)
    entry=pack['entry'];limit=int(entry.sum());eligible=int(sel.sum());count=int((entry&sel).sum())
    assert count<=limit and limit==int(ref['quota']) and nvalid==int(m[i,'Full','fg']['n'])
    base=m[i,'Full','whole'];assert int(base['pixels'])==nraw
    value=float(base['mse'])
    rows=[]
    for rate in RATES:
        raw=D.limit(limit,rate)
        for name,q in ranks.items():
            s=np.sort(q[:raw])
            take=int(sel[s].sum());off=int(miss[s].sum());unknown=raw-take-off
            good=int(ok[s].sum());gross0=int(gross[s].sum());assert 0<=unknown<=raw
            gain=float(diff[s].sum())/nvalid
            psnr=-10.*math.log10(value+float(change[s].sum())/nraw)
            if rate==100 and (name.startswith('Entry') or name=='TopA'):
                arm='Entry' if name.startswith('Entry') else name
                old=b[i,arm]
                for k,v in [('take',take),('correct',good),('gross',gross0)]:
                    assert int(float(old[k]))==v,(n,i,arm,k,old[k],v)
                assert abs(gain-float(old['gain'])/nvalid)<1.e-6
                assert abs(psnr-float(m[i,arm,'whole']['psnr']))<1.e-6
            rows.append(dict(scan=n,camera=i,rate=rate,arm=name,N=nvalid,raw=raw,take=take,off=off,unknown=unknown,
                             good=good,gross=gross0,hidden=int(hidden[s].sum()),hiddenOK=int((hidden[s]&ok[s]).sum()),
                             hiddenBad=int((hidden[s]&gross[s]).sum()),gain=gain,dPSNR=psnr-float(base['psnr'])))
    return rows
def summary(rows):
    r=dict()
    for den,fields in [('raw','good gross off take unknown hidden hiddenOK hiddenBad'),('take','good gross'),('N','good gross')]:
        a=[x for x in rows if int(x[den])>0]
        for key in fields.split():
            r[key+'_'+den]=mean(int(x[key])/int(x[den]) for x in a) if a else 0.
        r['nonempty_'+den]=len(a)
    for key in 'raw good take gross off unknown hidden hiddenOK hiddenBad gain dPSNR'.split():
        r[key]=mean(float(x[key]) for x in rows)
    return r
@torch.no_grad()
def run(group,out):
    t,h=PIN[group];ns=SUBSETS[group];claims=verify(group)
    p=D.root(t)/out;pin={};scenes=[]
    for n in ns:
        src,manifest=D.original(group,n)
        m,b,truth=H.previous(group,n)
        target=N.target(ns);assert N.ready(ns)==rec.read(target/'eligibility.json')
        bank,_,_,sig=N.bank34(n,ns,target);cams=G.camera(n,group)
        Z=geo.Zones(n) if n in DEV else W.Zones(n)
        assert sig==truth['truth'] and Z.hashes==truth['masks'] and len(bank)==len(manifest)==25
        d=p/f'scan{n}';req=dict(group=group,scan=n,lock=h,tag=t,out=out,truth=sig,masks=Z.hashes,
            **R.meta(__file__,D.__file__,T.__file__,G.__file__,H.__file__,N.__file__,W.__file__))
        if not (d/'verified.json').exists():
            rec.put(d/'request.json',req);rows=[]
            for i,k,e,im,y,sets in bank:
                assert np.array_equal(k,cams[i].k) and np.array_equal(e,cams[i].e)
                pack=T.load(src/f'v{i:02d}.npz')
                z=Z.camera(k,e,y.double(),sets['fg'][0]&(y>0))
                rows+=collect(n,i,pack,manifest[i],im,y,sets,z,m,b,claims[n,i])
            assert len(rows)==25*len(ARMS)*len(RATES)
            rec.table(d/'views.csv',rows)
            rec.seal(d,req,[d/'request.json',d/'views.csv'])
        rec.verify(d,req);pin[str(n)]=rec.sha(d/'verified.json')
        table=A.table(d/'views.csv')
        for rate in RATES:
            for k in ARMS:
                rows=[x for x in table if int(x['rate'])==rate and x['arm']==k]
                assert len(rows)==25
                scenes.append(dict(scan=n,rate=rate,arm=k,**summary(rows)))
        print('DOSE_SCORED',n,len(table),flush=True)
        del bank,Z;gc.collect();torch.cuda.empty_cache()
    rows=[]
    for rate in RATES:
        for k in ARMS:
            sel=[x for x in scenes if x['rate']==rate and x['arm']==k];assert len(sel)==len(ns)
            fields={j:mean(x[j] for x in sel) for j in sel[0] if j not in ('scan','rate','arm')}
            rows.append(dict(rate=rate,arm=k,**fields))
        a=[x for x in rows if x['rate']==rate];assert len(set(x['raw'] for x in a))==1
        if rate==100:
            equal=[x for x in a if x['arm'].startswith('Entry')]
            for k in fields:assert len(set(x[k] for x in equal))==1
    d=p/'all';rec.table(d/'average.csv',rows);rec.table(d/'scene.csv',scenes)
    rec.seal(d,dict(lock=h,group=group,tag=t,out=out,pins=pin,**R.meta(__file__,D.__file__)),[d/'average.csv',d/'scene.csv'])
    rec.verify(d);print('DOSE_SEAL',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=list(PIN));p.add_argument('out')
    x=p.parse_args();assert __debug__ and x.out.isalnum();R.setup();run(x.group,x.out)
