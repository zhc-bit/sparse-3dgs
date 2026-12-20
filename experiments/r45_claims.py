"""45C13 projection-only selector. No side-depth, frozen probe tags or later-view
information are used. Side photographs are an explicit extra-input experiment.
"""
from . import r45_maskord as G
from .r45_maskord import O,B,S,C,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc
R,P,torch=S.R,S.P,S.torch
PIN='df6336436680b7973910b550c826b648da38e90cf1ff874e095b255ff9a2fff5'
METHODS=('DA3Layer','DecLayer','ReplayLayer','ShiftLayer')
SHIFT=('Pair','Closest','DA3Layer','NoGuide')
RANK=('Pair','DA3','Replay','Shift','Random')
FIXED=('Eligible','KRange','Hole','DAAbs','PairAbs','Domain')
COV=(10,25,50,100)
NAMES=FIXED+tuple(k+str(j) for j in (90,*COV) for k in RANK)
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C13-known'/t)
def base(n):
    p=G.root('mask1')/'sealed';rec.match(p/'verified.json',PIN);q=rec.verify(p)['request']
    assert q['base']==G.BASE
    for k,v in q['code'].items():rec.match(Path(__file__).parent/k,v)
    d=G.root('mask1')/f'scan{n}';rec.match(d/'verified.json',q['pins'][str(n)])
    v=rec.verify(d);z=rk.arr(d/'frozen.npz');assert v['digest']==L.digest(z)
    a,w,h=G.frozen(n);assert h==v['request']['original']
    weights={m:z['KFront'+m] for m in G.ARMS}
    return a,weights,h
def first(a):
    # First interval in the ray, with the task number as the last tie break.
    u=np.lexsort((a['task'],a['Front'],a['id']))
    ix=u[np.r_[True,np.diff(a['id'][u])>0]]
    assert np.array_equal(a['id'][ix],np.unique(a['id']))
    return ix
def empirical(x,ref):
    assert len(ref)>0
    r=np.sort(ref)
    lo=np.searchsorted(r,x,'left');hi=np.searchsorted(r,x,'right')
    return (lo+hi)*(.5/len(r))
def order(x,valid,left,right):
    z=np.ones(len(x),dtype='f8');known=False
    for mask,sign in ((left,1),(right,-1)):
        u=mask&valid
        if u.sum()<32:continue
        z=np.minimum(z,empirical(sign*x,sign*x[u]));known=True
    return np.where(valid&known,z,-1.)
def camera(n,a):
    saved,fields=S.loadfields(n,B.OLD);X,part,_,prior=S.Routes.source(n)
    K,E,photos,pin=S.images(n)
    q=S.link(n,B.OLD,'fields')['request']
    assert q['anchors']==prior and q['rgb']==pin
    z=np.zeros(len(a['id']),dtype='f8');safe=np.zeros(len(z),bool)
    proof=[]
    for j,v in enumerate(CAM):
        u=saved[v]
        assert np.array_equal(u['sensor'],K[j]) and np.array_equal(u['e'],E[j])
        old=R.cpu(R.render(X.obj,P.View('extra',u['k'],u['e'],504,672,'explore',v)))
        assert np.array_equal(old['z'],u['original'])
        y=R.cpu(R.render(X.obj,P.View('extra',K[j],E[j],1200,1600,'explore',v)))
        good,_,_=P.reliable(y,photos[j]);id0=y['id']
        keep=good&(id0>=0)&part['stable2'][id0.clip(min=0)]
        f=a['id']//1920000==j;loc=a['id'][f]%1920000
        z[f]=y['z'].ravel()[loc].astype('f8')*1.e3
        safe[f]=keep.ravel()[loc]
        proof.append(dict(camera=v,picture=pin[str(v)],work=R.digest(old['z']),depth=R.digest(y['z']),
                rgb=R.digest(y['rgb']),mid=R.digest(id0),alpha=R.digest(y['alpha']),protected=R.digest(keep)))
    assert not (safe&(z<=10.)).any()
    return z,safe,dict(fields=fields,baseline=prior,render=proof)
def background(n,a,z,safe):
    group=a['task'].astype('i4')*2+a['id']//1920000
    pred={k:np.full(len(z),-1.,dtype='f8') for k in METHODS};info=[]
    for u in np.unique(group):
        ix=np.flatnonzero(group==u);old=safe[ix]
        left=old&(z[ix]<a['Front'][ix]-5.);right=old&(z[ix]>a['Back'][ix]+5.)
        assert not (left&right).any()
        q=dict(scan=n,task=int(u)//2,camera=CAM[int(u)%2],total=len(ix),stable=int(old.sum()),
              front=int(left.sum()),back=int(right.sum()))
        for k in METHODS:
            val=a['source'+k][ix];valid=a['full'+k][ix]
            pred[k][ix]=order(val,valid,left,right)
            q[k+'L']=int((left&valid).sum());q[k+'R']=int((right&valid).sum())
        info.append(q)
    return pred,info
def allocation(n,task,ids,missing,ok,ranks):
    # Common eligible set including all four prior streams. A deterministic
    # random tie break independent of source and measured geometry.
    u=(task.astype('i4')*2+ids//1920000)*2+missing.astype('i4')
    out={k+str(j):np.zeros(len(ids),bool) for k in RANK for j in (90,*COV)}
    rows=[]
    for cell in np.unique(u):
        pick=np.flatnonzero(ok&(u==cell))
        if not len(pick):continue
        rng=np.random.default_rng(451379+100*n+int(cell))
        g=rng.random(len(pick))
        orders={k:pick[np.lexsort((g,-v[pick]))] for k,v in ranks.items()}
        orders['Random']=pick[np.argsort(g)]
        n90=int((ranks['Pair'][pick]>=.9).sum())
        for j in (90,*COV):
            count=n90 if j==90 else (len(pick)*j)//100
            for k,w in orders.items():out[k+str(j)][w[:count]]=True
        rows.append(dict(scan=n,task=int(cell)//4,camera=CAM[(int(cell)//2)%2],
                    missing=int(cell)%2,count=len(pick),threshold=n90))
    assert np.array_equal(out['Pair90'],ok&(ranks['Pair']>=.9))
    for j in (90,*COV):
        ref=np.bincount(u[out['Pair'+str(j)]],minlength=96)
        assert all(np.array_equal(ref,np.bincount(u[out[k+str(j)]],minlength=96)) for k in RANK)
    return out,rows
def product(n,a,w,depth,protected):
    ix=first(a);z=depth[ix];safe=protected[ix];hit=z>10.
    assert (z[~hit]==0.).all()
    ids=a['id'][ix];task=a['task'][ix];pred,info=background(n,a,depth,protected)
    prior,dec,rep,wrong=[pred[k][ix] for k in METHODS]
    scores=dict(Pair=np.minimum(prior,dec),DA3=prior,Replay=np.minimum(prior,rep),Shift=np.minimum(prior,wrong))
    ok=~safe&np.logical_and.reduce([x>=0 for x in scores.values()])
    def within(val):return (val>=a['Front'][ix]-5.)&(val<=a['Back'][ix]+5.)
    da=within(a['sourceDA3Layer'][ix]);two=da&within(a['sourceDecLayer'][ix])
    flags=dict(Eligible=~safe,KRange=~safe&(~hit|within(z)),Hole=~hit,DAAbs=~safe&da,PairAbs=~safe&two,Domain=ok)
    extra,counts=allocation(n,task,ids,~hit,ok,scores);flags.update(extra)
    assert set(flags)==set(NAMES) and not any((f&safe).any() for f in flags.values())
    blob=np.packbits(np.stack([flags[k] for k in NAMES]),axis=1,bitorder='little')
    result=dict(row=ix.astype('i4'),id=ids,task=task,original=z,protect=safe,flags=blob,
         **{'score'+k:v for k,v in scores.items()},**{'z'+k:O.depth(a,w,k)[ix] for k in SHIFT})
    return result,info,counts,[dict(scan=n,mask=k,total=len(z),count=int(flags[k].sum()),
            missing=int((flags[k]&~hit).sum())) for k in NAMES]
def unpack(v):
    mask=np.unpackbits(v['flags'],axis=1,bitorder='little')[:,:len(v['id'])].astype(bool)
    assert len(mask)==len(NAMES) and not (mask&v['protect'][None]).any()
    return dict(zip(NAMES,mask))
def write(d,rows):
    if rows:rec.table(d,rows)
    else:
        with rec.produce(d,'w') as f:f.write('scan,task,camera,missing,count,threshold\n')
@torch.no_grad()
def run(n,t):
    p=root(t)/f'scan{n}';start=R.now();torch.cuda.reset_peak_memory_stats()
    a,w,h=base(n);depth,safe,proof=camera(n,a)
    req=dict(scan=n,tag=t,prior=PIN,base=h,views=proof,arms=list(NAMES),depths=list(SHIFT),
            **S.meta(__file__,G.__file__,O.__file__,S.__file__,S.Routes.__file__))
    if (p/'verified.json').is_file():rec.verify(p,req);return
    rec.put(p/'request.json',req);ans,info,counts,rows=product(n,a,w,depth,safe)
    rk.pack(p/'claims.npz',**ans)
    z=rk.arr(p/'claims.npz');assert L.digest(ans)==L.digest(z)
    masks=unpack(z);assert all(masks[r['mask']].sum()==r['count'] for r in rows)
    for name,r in [('reference',info),('budget',counts),('active',rows)]:write(p/(name+'.csv'),r)
    fs=[p/key for key in ('request.json','claims.npz','reference.csv','budget.csv','active.csv')]
    rec.seal(p,req,fs,digest=L.digest(ans),rows=len(z['row']),seconds=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(p,req)
    print('CLAIMS',n,len(z['row']),int(masks['Domain'].sum()),int(masks['Pair90'].sum()),flush=True)
def seal(t):
    pins={};count=0
    for n in rec.DEV:
        p=root(t)/f'scan{n}';r=rec.verify(p);q=r['request']
        assert q['prior']==PIN and q['scan']==n and q['tag']==t and q['arms']==list(NAMES)
        assert L.digest(rk.arr(p/'claims.npz'))==r['digest']
        pins[str(n)]=rec.sha(p/'verified.json');count+=r['rows']
    d=root(t)/'sealed';req=dict(tag=t,prior=PIN,pins=pins,**S.meta(__file__,G.__file__,O.__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json'],count=count);rec.verify(d,req)
    print('CLAIM_LOCK',rec.sha(d/'verified.json'),flush=True)
def test():
    np.testing.assert_allclose(empirical(np.array([1.,2.,3.]),np.array([1.,1.,2.])),[1/3,5/6,1.])
    x=np.arange(100);l=x<36;r=x>65;ok=np.ones_like(l)
    h=order(x,ok,l,r);assert np.all(h[36:66]==1.) and h[0]<.02 and h[-1]<.02
    assert (order(x,ok,x<2,x>95)==-1).all()
    z=np.array([1,1,2,2]);c=first(dict(id=z,Front=np.array([2.,1.,3.,3.]),task=np.array([1,2,1,0])))
    assert np.array_equal(c,[1,3])
    d,g=allocation(24,x%2,x,l,ok,dict(Pair=h,DA3=h,Replay=h,Shift=1.-h))
    assert len(g)==4 and np.array_equal(d['Shift100'],ok)
    for n in rec.DEV:
        a,w,_=base(n);u=first(a)
        assert len(u)>0 and set(w)==set(G.ARMS)
        print('CHECK_CLAIM',n,len(u),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['test','run','seal'])
    p.add_argument('--tag',default='side1');q=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if q.action=='test':test()
    elif q.action=='seal':seal(q.tag)
    else:
        R.setup()
        for n in rec.DEV:run(n,q.tag);gc.collect();torch.cuda.empty_cache()
