"""25B3. After all decisions are frozen, audit actual new surface support in both directions."""
from .r25_joint import *
from .r24_coverage import s,hits,visibility,dist
def evalspace(n,d):
    obs,plane,cloud,refs,sig=s.loadref(n)
    ok=np.logical_and(*s.domain(cloud,obs,plane))
    domain=cloud[ok];z=[]
    for x in np.array_split(domain,max(1,len(domain)//160000)):
        z.append(x[visibility(x,refs)['robust']])
    hidden=np.vstack(z);_,i=np.unique(np.floor(hidden).astype(np.int32),axis=0,return_index=True)
    X=hidden[np.sort(i)]
    models={};D={};hashes={}
    for name,k,rule in [('std','23A2M','half'),('trained','23B1aM','unsigned_reg')]:
        a,q,h=bundle23(n,k);b=q['bank'][rule];mesh,plane3=s.tri(b)
        D[name]=dist(plane3,X);hashes[name]=b['sha']
        models[name]=(mesh,plane3)
    x=[dict(scan=n,parent=k,raw=len(hidden),unique=len(X),missing=int((D[k]>5).sum()),far=int((D[k]>10).sum()),
            sign=hashes[k]) for k in PARENTS]
    print('VOLUME',n,x,flush=True)
    table(d/'sets.csv',x)
    return obs,plane,cloud,refs,sig,X,D,models
def reference(X,zone,n,d):
    obs,plane,cloud,refs,sig,HX,D,models=zone
    inside=np.logical_and(*s.domain(X,obs,plane))
    exact=s.Engine('cuda',d).fit(cloud).kneighbors(X,1,True)[0][:,0]
    t=s.cKDTree(cloud)
    near,ids=t.query(X,distance_upper_bound=20.000001,workers=2)
    np.testing.assert_allclose(near.clip(0,20),exact.clip(0,20),rtol=0.,atol=1.e-7)
    assert ((near<=5)==(exact<=5)).all()
    near5=inside&(exact<=5)
    f=visibility(X,refs);truth=np.zeros(len(X),bool);unique={}
    if near5.any():
        ref=cloud[ids[near5]]
        truth[near5]=visibility(ref,refs)['robust']&np.logical_and(*s.domain(ref,obs,plane))
    out={}
    for k,(_,plane3) in models.items():
        new=dist(plane3,X)>5.
        true_new=np.zeros(len(X),bool)
        if near5.any():true_new[near5]=dist(plane3,ref)>5.
        keep=truth&new&true_new&near5&f['robust']
        out[k]=dict(inside=inside,hit2=inside&(exact<=2),hit5=near5,far10=inside&(exact>10),
            robust=f['robust'],front=f['front'],strict=keep,strict2=keep&(exact<=2),missing_geo=new&inside&f['robust'])
    return out,ids
def assess(sel,X,flags,HX,D,ids):
    close=hits(X[sel],HX);out={}
    for k in PARENTS:
        f=flags[k];missing=D[k]>5.;far=D[k]>10.
        keep=sel[f['strict'][sel]]
        lab=dict(N=len(sel),**{a:int(b[sel].sum()) for a,b in f.items()},
            distinct=len(np.unique(ids[keep])),missing=int(missing.sum()),far=int(far.sum()),
            rec2=int((missing&(close<=2.)).sum()),rec5=int((missing&(close<=5.)).sum()),
            far2=int((far&(close<=2.)).sum()),far5=int((far&(close<=5.)).sum()))
        lab.update(p2=100.*lab['hit2']/lab['inside'] if lab['inside'] else None,
            p5=100.*lab['hit5']/lab['inside'] if lab['inside'] else None,
            r2=100.*lab['rec2']/lab['missing'],r5=100.*lab['rec5']/lab['missing'])
        out[k]=lab
    return out
def plates(n,src):
    P=[];W=[];bank=[]
    for r in rows(verified25(n,src,'tasks.csv')):
        with np.load(verified25(n,src,r['source'])) as z:
            tr=z['X'][z['tri']].astype(float)*1000.
            w=np.linalg.norm(np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]),axis=1)*.5
            q=(np.array([[4,1,1],[1,4,1],[1,1,4],[2,2,2]],float)/6.@tr).reshape(-1,3)
            W.append(np.repeat(w*.25,4));P.append(q);bank.append(r)
    return P,W,bank
@torch.no_grad()
def run(n,out,src,opt,prior):
    precision();torch.set_num_threads(2);t=time.monotonic();d=out25(n,out)
    zone=evalspace(n,d);obs,plane,cloud,refs,sig,HX,D,models=zone
    with np.load(verified25(n,src,'pool.npz')) as z:X=z['xyz'].astype(float)*1000.
    P,W,bank=plates(n,opt)
    points=np.concatenate([X,*P]);flags,ids=reference(points,zone,n,d)
    a=len(X);tiles=[]
    for r,x,w in zip(bank,P,W):
        for k in PARENTS:
            area={s:float(w[v[a:a+len(x)]].sum()) for s,v in flags[k].items()}
            eligible=area['inside']>=.5*w.sum() and area['inside']>0.
            tiles.append(dict(scan=n,task=int(r['task']),parent=k,admit=int(r['admit']),area=float(w.sum()),**area,
                eligible=int(eligible),positive=int(eligible and area['hit5']>.5*area['inside']),
                distant=int(eligible and area['far10']>.5*area['inside'])))
        a+=len(x)
    assert a==len(points);table(d/'area.csv',tiles)
    records=[];cache={}
    for i,g in enumerate(GROUPS):
        with np.load(verified25(n,src,f'insert{i}.npz')) as z:
            for arm in RULES:
                ix=z[arm];h=hashlib.sha256(ix.tobytes()).hexdigest()
                if h not in cache:cache[h]=assess(ix,X,flags,HX,D,ids)
                for k,res in cache[h].items():records.append(dict(scan=n,idx=i,budget=len(g),parent=k,arm=arm,**res))
        table(d/'support.csv',records)
        io.put(d/'progress.json',dict(scan=n,last=i,prior=prior))
        if i in (7,15,24):print('TEST',n,i,len(records),round(time.monotonic()-t,2),flush=True)
    assert len(records)==600
    files={f:io.sha(d/f) for f in ['area.csv','support.csv','sets.csv','knn-cost.json']}
    io.put(d/'sealed.json',dict(scan=n,prior=prior,files=files,code=io.sha(Path(__file__)),refs=sig,seconds=time.monotonic()-t,
          tested=len(points),readings=len(records),tasks=len(bank)))
    print('DONE',n,len(records),len(bank),len(points),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25B1');p.add_argument('--opt',default='25A2');p.add_argument('--out',default='25B3')
    a=p.parse_args();prior={k:lock25(k) for k in (a.src,a.opt)}
    for n in a.scan:run(n,a.out,a.src,a.opt,prior)
