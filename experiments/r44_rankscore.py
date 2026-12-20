"""44G6. Read fixed rankings after lock. Never use labels to score candidates."""
from . import r44_rayorder as T,r44_confscore as W
from .r44_rayorder import G,R,Q,A,rec,np,torch,sh,Path,gc,argparse,ARMS,SUBSETS
from .r44_confscore import geo,N,DEV
from statistics import mean
import math
ORIGINAL={'dev':'0feae482abf56f34d1c60353d6ea43e7299e92c7d3876ddab99f8897a5dd6ba9',
          'prior':'bda42bce97683e114695b8249044e1161097bf6a4e91afb4ff19cb504a30f9b2'}
BUDGET=('Image','Equal','Q10','Q25','Q50','Q75','Q100')
def authenticate(t,h):
    p=T.root(t)/'frozen';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request'];assert q['tag']==t and q['arms']==list(ARMS)
    for x,y in q['code'].items():rec.match(Path(__file__).parent/x,y)
    assert set(q['pins'])==set(map(str,SUBSETS[q['group']]))
    return q
def previous(group,n):
    t,h=T.CASES[group];p=G.root(t)/'audit'
    a=p/'all';rec.match(a/'verified.json',ORIGINAL[group])
    r=rec.verify(a)['request'];assert r['seal']==h and r['group']==group
    z=p/f'scan{n}';rec.match(z/'verified.json',r['pins'][str(n)])
    u=rec.verify(z)['request'];assert u['predictions']==h and u['scan']==n
    m={(int(x['camera']),x['arm'],x['part']):x for x in A.table(z/'metrics.csv')}
    b={(int(x['camera']),x['arm']):x for x in A.table(z/'regions.csv') if x['zone']=='all'}
    return m,b,u
def collect(n,i,pack,ref,photo,y,sets,zones,m,b):
    assert T.R.L.digest(pack)==ref['inputs'];order=T.rank(n,i,pack)
    assert T.R.L.digest(order)==ref['order'];z=pack['z'].astype('f8')*1000.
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
    rows=[];curves=[]
    for method,q in order.items():
        u=q[sel[q]]
        assert len(u)==eligible
        if method=='Entry':
            assert np.array_equal(np.sort(q[:limit]),np.flatnonzero(entry))
            assert np.array_equal(np.sort(u[:count]),np.flatnonzero(entry&sel))
        if eligible:
            integrate=lambda x:float(np.mean(np.cumsum(x[u],dtype='f8')/np.arange(1,len(u)+1)))
            curves.append(dict(scan=n,camera=i,arm=method,N=nvalid,k=eligible,good=integrate(ok),gross=integrate(gross),
                               clipped=integrate(np.minimum(200.,error)),exact=integrate(error)))
        for mode in BUDGET:
            if mode=='Image':s=q[:limit]
            elif mode=='Equal':s=u[:count]
            else:s=u[:(eligible*int(mode[1:])+99)//100]
            take=int(sel[s].sum());success=int(ok[s].sum());failed=int(gross[s].sum())
            if mode!='Image':assert take==len(s)
            psnr=-10.*math.log10(value+float(change[s].sum())/nraw) if mode=='Image' else 0.
            ss=s[sel[s]];bad=int((~sel[s]&~miss[s]).sum());off=int(miss[s].sum())
            assert take+bad+off==len(s)
            row=dict(scan=n,camera=i,arm=method,mode=mode,N=nvalid,raw=len(s),take=take,off=off,unknown=bad,
                good=success,gross=failed,hidden=int(hidden[s].sum()),hiddenOK=int((hidden[s]&ok[s]).sum()),
                hiddenBad=int((hidden[s]&gross[s]).sum()),gain=float(diff[s].sum())/nvalid,
                exact=float(error[ss].sum()),clipped=float(np.minimum(200.,error[ss]).sum()),
                dPSNR=psnr-float(base['psnr']) if mode=='Image' else 0.)
            arm='Cond' if mode=='Q100' else method if mode=='Image' and method in ARMS[:3] else None
            if arm is not None:
                old=b[i,arm]
                for k,v in [('take',take),('correct',success),('gross',failed)]:
                    assert int(float(old[k]))==v,(n,i,arm,k,old[k],v)
                assert abs(row['gain']-float(old['gain'])/nvalid)<1.e-6
                if mode=='Image':assert abs(psnr-float(m[i,arm,'whole']['psnr']))<1.e-6
            rows.append(row)
    assert all(len({r['raw'] for r in rows if r['mode']==mode})==1 for mode in BUDGET)
    assert len({(r['good'],r['gross']) for r in rows if r['mode']=='Q100'})==1
    return rows,curves
@torch.no_grad()
def run(n,t,h,tag):
    doc=authenticate(t,h);group=doc['group'];scans=SUBSETS[group]
    m,b,truth=previous(group,n)
    src=T.root(t)/'rank'/f'scan{n}';rec.match(src/'verified.json',doc['pins'][str(n)])
    assert rec.verify(src)['request']['seal']==T.CASES[group][1]
    manifest={int(x['camera']):x for x in A.table(src/'freeze.csv')}
    target=N.target(scans);assert N.ready(scans)==rec.read(target/'eligibility.json')
    bank,_,_,sig=N.bank34(n,scans,target);cams=G.camera(n,group)
    Z=geo.Zones(n) if n in DEV else W.Zones(n)
    assert sig==truth['truth'] and Z.hashes==truth['masks'] and len(bank)==len(manifest)==25
    d=T.root(t)/tag/f'scan{n}'
    req=dict(tag=t,out=tag,group=group,scan=n,lock=h,truth=sig,prior=ORIGINAL[group],masks=Z.hashes,
        **R.meta(__file__,T.__file__,G.__file__,N.__file__,W.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);rows=[];curves=[]
    for i,k,e,im,y,sets in bank:
        assert np.array_equal(k,cams[i].k) and np.array_equal(e,cams[i].e)
        pack=T.load(src/f'v{i:02d}.npz')
        z=Z.camera(k,e,y.double(),sets['fg'][0]&(y>0))
        x,c=collect(n,i,pack,manifest[i],im,y,sets,z,m,b);rows+=x;curves+=c
    assert len(rows)==25*len(ARMS)*len(BUDGET)
    rec.table(d/'views.csv',rows);rec.table(d/'risk.csv',curves)
    rec.seal(d,req,[d/'request.json',d/'views.csv',d/'risk.csv']);rec.verify(d,req)
    print('RANK_CHECK',n,len(rows),len(curves),flush=True)
def summary(s,c):
    rate=lambda k:mean(float(x[k])/float(x['N']) for x in s)
    live=[x for x in s if float(x['take'])>0]
    r={k:rate(k) for k in ['take','good','gross','hidden','hiddenOK','hiddenBad','clipped','exact']}
    for k in ['gain','dPSNR','off','raw','unknown']:r[k]=mean(float(x[k]) for x in s)
    for k in ('good','gross','clipped','exact'):
        r[k+'Cond']=mean(float(x[k])/float(x['take']) for x in live) if live else 0.
        r[k+'Area']=mean(float(x[k]) for x in c) if c else 0.
    r['live']=len(live);r['riskLive']=len(c)
    return r
def report(t,h,tag):
    q=authenticate(t,h);ns=SUBSETS[q['group']];p=T.root(t)/tag
    pins={};scene=[];total=[]
    for n in ns:
        d=p/f'scan{n}';a=rec.verify(d)['request'];assert a['lock']==h and a['scan']==n and a['out']==tag
        pins[str(n)]=rec.sha(d/'verified.json')
        rows=A.table(d/'views.csv');c=A.table(d/'risk.csv')
        for key in ARMS:
            for mode in BUDGET:
                s=[x for x in rows if x['arm']==key and x['mode']==mode];assert len(s)==25
                r=summary(s,[x for x in c if x['arm']==key])
                scene.append(dict(scan=n,arm=key,mode=mode,**r))
    for mode in BUDGET:
        for key in ARMS:
            s=[x for x in scene if x['arm']==key and x['mode']==mode];assert len(s)==len(ns)
            row={k:mean(x[k] for x in s) for k in s[0] if k not in ('scan','arm','mode')}
            total.append(dict(arm=key,mode=mode,**row))
            if mode=='Equal':print('RANK_PAIR',key,round(row['goodCond'],6),round(row['grossCond'],6),flush=True)
        if mode!='Image':assert len(set(x['take'] for x in total if x['mode']==mode))==1
    d=p/'all';r=dict(tag=t,out=tag,lock=h,group=q['group'],pins=pins,**R.meta(__file__,T.__file__))
    rec.table(d/'average.csv',total);rec.table(d/'scene.csv',scene)
    rec.seal(d,r,[d/'average.csv',d/'scene.csv']);rec.verify(d,r)
    print('RANK_RESULT',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['score','report'])
    p.add_argument('--tag',required=True);p.add_argument('--lock',required=True);p.add_argument('--out',default='score1')
    a=p.parse_args();assert __debug__ and a.out.isalnum()
    if a.action=='report':report(a.tag,a.lock,a.out)
    else:
        R.setup()
        for n in SUBSETS[authenticate(a.tag,a.lock)['group']]:run(n,a.tag,a.lock,a.out);gc.collect();torch.cuda.empty_cache()
