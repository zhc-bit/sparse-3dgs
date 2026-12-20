"""45D5b isolated, post-lock diagnostics. No prediction, ranking or release files are writable here."""
from . import r44_rgbspace as H,r44_rgbwrite as A,r43_score as N,r34_fov as F
from .r44_rgbspace import V,J,rec,R,rk,L,I,DEV,sh,task,B,Path,np,torch,argparse,gc,P
SIGN='ddce57a4efca1e08c262a998a21f99bd87827130cb6d787e52691a7e3db75433'
TAG='photoA'
CAM=(46,42,47,43)
def path(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-photoAudit'/t)
def masks(valid,v,loss):
    assert valid.shape==loss.shape
    err=v-loss[:,None]
    lo=err.min(1);hi=err.max(1)
    return dict(ok=valid&(lo>=-5.)&(hi<=5.),free=valid&(lo>5.),
        far=valid&(lo>20.),back=valid&(hi< -5.),back20=valid&(hi< -20.))
def probe(pts,k,e,dep,fg):
    p,d=P.project(pts,k,e);d=d.astype('f8')*1000.
    u,v=np.floor(p).astype('i8').T;h,w=dep.shape
    inside=(d>0.)&(u>=0)&(v>=0)&(u+1<w)&(v+1<h)
    x=(u[:,None]+[0,1,0,1]).clip(0,w-1);y=(v[:,None]+[0,0,1,1]).clip(0,h-1)
    z=dep[y,x].astype('f8')
    raw=inside&(z.min(1)>200.)
    valid=raw&(np.ptp(z,axis=1)<=6.)
    a=inside&fg[y,x].all(1)
    return dict(frame=inside,fg=a,raw=raw,valid=valid,fgvalid=valid&a,**masks(valid,z,d))
def donor(pts,index,k,e,dep,fg):
    v,u=np.divmod(index%1920000,1600);project,d=P.project(pts,k,e)
    assert np.all((u>0)&(u<1599)&(v>0)&(v<1199))
    drift=np.max(abs(project-np.column_stack((u,v))),axis=1)
    assert (drift<.05).all()
    y=v[:,None]+[0,0,0,-1,1];x=u[:,None]+[0,-1,1,0,0]
    z=dep[y,x].astype('f8');seen=z[:,0]>200.
    stable=(z.min(1)>200.)&(np.ptp(z,axis=1)<=6.)
    return dict(center=seen,patch=stable,fg=fg[v,u],background=~fg[v,u],
                **masks(seen,z[:,0:1],1000.*d),dz=np.where(seen,1000.*d-z[:,0],0.),drift=drift)
def anchor(n,key,bank):
    full,accepted,o,q=A.read(TAG,key,n,'Native',bank)
    sel=np.flatnonzero(full['chosen'])
    c=dict(row=sel,x=full['x'][sel].astype('f8'))
    for k in ('id','donor','task','fresh'):c[k]=full[k][sel]
    assert len(np.unique(c['id']))==len(sel)
    for m in H.MODES:
        _,active,_,_=A.read(TAG,key,n,m,bank);assert np.isin(active,sel).all()
        c[m]=np.isin(sel,active)
    assert np.array_equal(accepted,sel[c['Native']])
    return c
def bank25(n):
    folder=N.target(DEV);assert N.ready(DEV)==rec.read(folder/'eligibility.json')
    test,proof,_,sig=N.bank34(n,DEV,folder)
    views={i:(k,e,sh.numpy(y),sh.numpy(sets['fg'][0]).astype(bool)) for i,k,e,img,y,sets in test}
    assert len(views)==25 and set(CAM).issubset(views)
    for phase in H.IDS:
        K,E,z,h,_=V.P.actual(n,phase,'D1')
        for j,i in enumerate(H.IDS[phase]):
            k,e,y,g=views[i]
            assert np.allclose(k,sh.numpy(K[j]),rtol=1.e-5,atol=1.e-6)
            assert np.allclose(e,sh.numpy(E[j]),rtol=1.e-5,atol=1.e-6)
            assert np.array_equal(y,sh.numpy(z[j])) and proof[str(i)]['depth']==h[str(i)]
    return views,dict(signature=sig,targets={str(i):dict(depth=proof[str(i)]['depth'],mask=proof[str(i)]['mask']) for i in views})
def enrich(c,views):
    n=len(c['id']);pts=c['x'];cols={}
    for j,cam in enumerate(CAM[:2]):
        ids=c['donor']==j
        for k,v in donor(pts[ids],c['id'][ids],*views[cam]).items():
            cols.setdefault('fit'+k,np.zeros(n,v.dtype))[ids]=v
    for j,cam in enumerate(CAM[2:]):
        ids=c['donor']==j
        for k,v in probe(pts[ids],*views[cam]).items():
            cols.setdefault('check'+k,np.zeros(n,v.dtype))[ids]=v
    ids=sorted(set(views)-set(CAM));assert len(ids)==21
    values=[probe(pts,*views[cam]) for cam in ids]
    for k in values[0]:
        z=np.column_stack([a[k] for a in values])
        cols['each'+k]=z
        cols['held'+k]=z.sum(1).astype('i1')
        if k in ('ok','free','far','back'):
            hits=z&np.column_stack([a['fg'] for a in values])
            cols['heldfg'+k]=hits.sum(1).astype('i1')
    c.update(cols)
    c['cameras']=np.array(ids)
    c['joint']=c['fitok']&c['checkok']
    c['fitStableOK']=c['fitpatch']&c['fitok']
    c['heldonlyBack']=(c['heldback']>0)&(c['heldok']==0)&(c['heldfree']==0)
    c['heldclean']=(c['heldok']>0)&(c['heldfree']==0)
    c['heldboth']=(c['heldok']>0)&(c['heldfree']>0)
    c['heldstrong']=(c['heldok']>1)&(c['heldfree']==0)
    c['heldout']=c['heldframe']==0
    c['heldunseen']=(c['heldframe']>0)&(c['heldvalid']==0)
    c['allquiet']=~c['fitcenter']&~c['checkvalid']&(c['heldvalid']==0)
    c['donorAgreement']=c['fitStableOK']&c['checkok']
    c['alldepthBad']=c['fitfree']|c['checkfree']|(c['heldfree']>0)
    c['allgroup']=c['joint']&(c['heldok']>0)&~c['alldepthBad']
    return c
def groups(c):
    base=np.ones(len(c['id']),bool);n,p,s=[c[x] for x in H.MODES]
    return {'Fit':base,'Native':n,'NoPose':p,'Swapped':s,'NS':n&s,'Nonly':n&~s,'Sonly':s&~n,
            'NPS':n&p&s,'Nunique':n&~p&~s,'NP':n&p,'NPoseOnly':n&~p,'Nreject':~n}
def tabulate(n,key,c):
    t=[];rows=[]
    ignore=('row','x','id','donor','task','fresh','fitdz','fitdrift','cameras')
    cols=[k for k in c if k not in ignore and not k.startswith('each') and k not in H.MODES]
    assert all(c[k].shape==c['id'].shape for k in cols)
    def row(mode,r,label):
        z=c['fitdz'][r&c['fitcenter']]
        return dict(scan=n,policy=key,mode=mode,region=label,count=int(r.sum()),
                    **{k:int(np.count_nonzero(c[k][r])) for k in cols},
                    signed=float(np.median(z)) if len(z) else '',absmed=float(np.median(abs(z))) if len(z) else '')
    for m,r in groups(c).items():
        for part,w in [('all',r),('in',r&~c['fresh']),('out',r&c['fresh'])]:
            rows.append(row(m,w,part))
        for i in range(24):t.append(row(m,r&(c['task']==i),i))
    return rows,t
def main(t):
    book=A.pair(TAG,SIGN);pins={};allrows=[];clock=R.now()
    for n in DEV:
        st=R.now()
        src={k:anchor(n,k,book) for k in H.KEYS}
        cam,truth=bank25(n);d=path(t)/f'scan{n}'
        meta=dict(source=book[-1],tag=t,scan=n,inputs={k:L.digest(a) for k,a in src.items()},
                  targets=truth,poses=V.P.CAMPIN,**H.meta(A.__file__,__file__,N.__file__,F.__file__))
        if not (d/'verified.json').exists():
            rec.put(d/'request.json',meta);files=[d/'request.json'];rows=[];tasks=[];identity={}
            for k,c in src.items():
                data=enrich(c,cam);z=d/(k+'.npz');rk.pack(z,**data)
                files.append(z);identity[k]=L.digest(data);assert identity[k]==L.digest(rk.arr(z))
                r,y=tabulate(n,k,data);rows+=r;tasks+=y
                a,=[x for x in r if x['mode']=='Native' and x['region']=='out']
                print('D5B_AUDIT',n,k,*[a[v] for v in ('count','fitcenter','fitok','checkok','heldok','heldfree')],flush=True)
            rec.table(d/'regions.csv',rows);rec.table(d/'tasks.csv',tasks)
            rec.seal(d,meta,files+[d/'regions.csv',d/'tasks.csv'],identity=identity,seconds=R.now()-st)
        rec.verify(d,meta);pins[str(n)]=rec.sha(d/'verified.json')
        allrows+=H.C.rows(d/'regions.csv');del cam,src;gc.collect();torch.cuda.empty_cache()
    d=path(t)/'all';rec.table(d/'regions.csv',allrows)
    rec.seal(d,dict(tag=t,prior=SIGN,pins=pins,**H.meta(A.__file__,F.__file__,__file__)),[d/'regions.csv'],seconds=R.now()-clock)
    rec.verify(d);print('D5B_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    x=p.parse_args();assert __debug__;R.setup();main(x.tag)
