"""45C8. Validate actual partial motion within a pair, then use the third image to veto."""
from . import r45_peakselect as S
from .r45_peakselect import I,rec,np,H,W,meta,Path,argparse,time
LOCK='fd00fce889dcfa3f014c38f78fe8e606d02f9ef8d08d1f0c0ba8fa18e6b70880'
TOGGLE=('Reproject','RGB','Shift','Plane','Frozen','Replay','Full')
def folder(t,phase='path'):
    assert t.isalnum() and phase in ('path','score')
    return rec.checked(rec.base(45)/'results'/('45C8-'+phase)/t)
def weighted(y):
    assert y.shape[1:]==(2,3,97) and np.isfinite(y).all()
    return .6*y[:,0].astype('f8')+.4*y[:,1].astype('f8')
def at(x,i,s,j):
    a=np.floor(j).astype(int);b=j-a
    return (1.-b)*x[i,s,a]+b*x[i,s,a+1]
def signal(p,r):
    i,s,j=p['task'],p['side'],p['grid']
    Y=weighted(r['rgb']);T=weighted(r['texture'])
    np.testing.assert_array_equal(Y[i,s,j],p['corr'])
    np.testing.assert_array_equal(Y[i,s,48],p['old'])
    np.testing.assert_array_equal(T[i,s,j],p['texture'])
    u=48.+(j-48)*.25
    np.testing.assert_allclose((u-48)*.0005*p['axis'],p['delta'],rtol=0.,atol=1.e-10)
    lowest=np.zeros(len(i))
    # A piecewise linear curve attains its minimum on an endpoint or an interior knot.
    for k in range(1,13):
        a=48.+np.sign(j-48)*np.minimum(k,np.abs(u-48))
        lowest=np.minimum(lowest,at(Y,i,s,a)-p['old'])
    res=dict(drop=lowest)
    for name,b in [('own',s),('other',1-s),('cross',np.full(len(s),2))]:
        old=Y[i,b,48];new=at(Y,i,b,u);diff=new-old
        tx=at(T,i,b,u)
        res[name+'_gain']=diff
        res[name+'_ok']=(tx>=.02)&(new>=.50)&(diff>=.01)
        res[name+'_harm']=(T[i,b,48]>=.02)&(old>=.50)&(diff<-.01)
    res['safe']=res['own_ok']&(lowest>=-.01)
    res['check']=(res['other_ok']|res['cross_ok'])&~(res['other_harm']|res['cross_harm'])
    return res
def choose(p,n,y,gate):
    i,s,j=p['task'],p['side'],p['grid'];u=p['delta']
    rank=S.best(2*i+s,s,j,y,2*n)
    per=np.zeros(len(i),bool);per[rank[rank>=0]]=True
    good=per&(y>=.04)&gate
    side=np.zeros((n,2));side[i[good],s[good]]=u[good]
    clash=(side!=0.).all(1)&((side.prod(1)<0.)|(abs(side[:,0]-side[:,1])>.002))
    rank=S.best(i,s,j,np.where(good,y,-np.inf),n)
    use=(rank>=0)&good[rank]&~clash
    return np.where(use,u[rank],0.),np.where(use,rank,-1),clash,per&(y>=.04)
def process(p,r,c):
    l=r['label'].astype(int);n=len(l)
    w=signal(p,r)
    out=dict(K=np.zeros(n));diag={};i=p['task'];s=p['side'];j=p['grid'];u=p['delta'];y=p['Reproject']
    best=S.best(i,s,j,y,n);take=(best>=0)&(y[best]>=.04)
    out['C7']=np.where(take,u[best],0.)
    np.testing.assert_allclose(H.vector(c,'Reproject'),out['C7'],rtol=0.,atol=1.e-12)
    for key in ['Path','Third',*TOGGLE]:
        m=key if key in TOGGLE else 'Reproject'
        gate=w['safe'] if key=='Path' else w['check'] if key=='Third' else w['safe']&w['check']
        value,k,conflict,offered=choose(p,n,p[m],gate)
        out[key]=value
        diag[key+'_row']=k;diag[key+'_conflict']=conflict
        if key=='Reproject':
            for a,b in [('source',offered),('own',offered&w['safe']),('third',offered&w['check']),('joint',offered&gate)]:
                diag[a]=np.bincount(i[b],minlength=n)
            diag['C7safe']=take&w['safe'][best]
            diag['C7valid']=take&w['check'][best]
            diag['C7gain']=np.where(take,w['own_gain'][best],0.)
            diag['C7drop']=np.where(take,w['drop'][best],0.)
    raw=S.best(i,s,j,p['RGB'],n)
    control=out['Reproject']!=0.;idx=np.zeros(n,bool)
    for lab in np.unique(l):
        group=l==lab;valid=np.flatnonzero(group&(raw>=0));cnt=int((control&group).sum())
        assert cnt<=len(valid)
        idx[valid[np.argsort(-p['RGB'][raw[valid]],kind='stable')[:cnt]]]=True
    out['ByCount']=np.where(idx,u[raw],0.)
    out['SameSites']=np.where(control,u[raw],0.)
    assert np.array_equal(np.bincount(l[control],minlength=4),np.bincount(l[idx],minlength=4))
    assert all(abs(x).max()<=.006 and np.isfinite(x).all() for x in out.values())
    return out,diag,w
def old():
    d=I.home('proj1','peaks');rec.match(d/'verified.json',LOCK);q=rec.verify(d)
    for name,h in q['request']['code'].items():rec.match(Path(__file__).parent/name,h)
    assert q['request']['foot']==S.FOOT and q['n']==3981
    return d,q,H.records(d,q,'proposals.csv'),H.records(d,q,'details.csv')
def get(n,k,a):
    d,v,proposals,debug=a
    f=f'{n}-{k}.npz'
    with np.load(rec.match(d/f,v['files'][f]),allow_pickle=False) as z:p=dict(z)
    r,loc=W.get(n,k)
    assert loc in (S.G.LOCK,W.NEW)
    group=lambda x:[u for u in x if int(u['scan'])==n and u['model']==k]
    c,g=group(proposals),group(debug)
    assert np.array_equal(H.vector(c,'cls'),r['label']) and np.array_equal(H.vector(g,'task'),np.arange(len(c)))
    return p,r,c,g
def run(t):
    start=time.monotonic();src=old();d=folder(t);req=dict(locked=LOCK,tag=t,margin=.04,drift=.01,join=.002,
        **meta(__file__,S.__file__,I.__file__,W.__file__))
    rec.put(d/'request.json',req);files=[d/'request.json']
    actions=[];extra=[];counts=[]
    for n in rec.DEV:
        for name in W.SAMPLES:
            p,r,c,g=get(n,name,src);labels=r['label'].astype(int)
            out,diag,w=process(p,r,c);idx=labels<2
            f=d/f'{n}-{name}.npz'
            with rec.produce(f) as fp:np.savez_compressed(fp,**w)
            files.append(f)
            for j,y in enumerate(c):
                a=dict(scan=n,model=name,task=j,cls=int(labels[j]))
                actions.append(dict(**a,**{k:float(v[j]) for k,v in out.items()}))
                extra.append(dict(**a,K=float(g[j]['K']),**{k:float(v[j]) for k,v in diag.items()}))
            counts.append(dict(scan=n,model=name,**{k:int((v[idx]!=0.).sum()) for k,v in out.items()}))
    assert len(actions)==len(extra)==3981
    for lab,rows in [('proposals',actions),('details',extra),('summary',counts)]:
        p=d/(lab+'.csv');rec.table(p,rows);files.append(p)
    rec.seal(d,req,files,n=len(extra),columns=list(out),seconds=time.monotonic()-start);rec.verify(d,req)
    print('C8_PATH',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);run(p.parse_args().tag)
