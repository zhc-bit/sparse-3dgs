"""Per-scene numeric sensitivity for R39, computed after prediction and kept out of model fitting."""
from .r39_state import *
def chain39(s,n):
    t='T' if n in TRANSFER else ''
    key='Cross' if s in ('N','B') else 'Atlas'
    if s in 'DB':
        return key,{'prior':('39Ar'+t,'evidence'),'motion':('39B'+t,key+'/state'),
            'refit':('39C'+t,key),'field':('39D'+t,key),'grid':('39Er'+t,key)}
    root='39'+s+t
    return key,{'prior':(root+'Input','evidence'),'motion':(root+'Motion',key+'/state'),
        'refit':(root+'Measure',key),'field':(root,key),'grid':('39'+s+'E'+t,key)}
TESTS39={'KL':['prior','motion','refit','field','grid'],'KN':['prior','refit','field','grid'],
         'DK':['prior','motion','refit','field','grid'],'BN':['prior','refit','field','grid']}
def deps39(n):
    return sorted({chain39(k,n)[1][step][0] for pair,vs in TESTS39.items() for step in vs for k in pair})
def report39(n,tag,lock):
    arms=list(TESTS39)
    if saved39(n,tag,lock,arms):return
    beg=time.monotonic();d=out39(n,tag);rows=[];vh=[]
    def add(a,b,name,units='native',scale=1.):
        assert a.shape==b.shape and a.size and a.dtype==b.dtype
        x,y=map(np.ascontiguousarray,(a,b))
        diff=np.abs(x.astype(np.float64)-y)*scale
        assert np.isfinite(diff).all()
        hb=lambda u:hashlib.sha256(u.view(np.uint8)).hexdigest()
        l,r=hb(x),hb(y)
        rows.append(dict(scan=n,pair=pair,step=step,attr=name,n=x.size,bytes=x.nbytes,
              identical=int(l==r),changed=int((x!=y).sum()),units=units,mae=diff.mean(),
              q95=np.quantile(diff,.95),maximum=diff.max(),left=l,right=r))
    for pair,steps in TESTS39.items():
        (l,U),(r,V)=[chain39(k,n) for k in pair]
        if pair=='KL':
            gpu=lambda ref:receipt39(n,ref['prior'][0])[1]['placement']
            assert gpu(U)!=gpu(V)
        for step in steps:
            u=get39(n,*U[step]);v=get39(n,*V[step])
            assert set(u)^set(v) <= ({'basis'} if pair in ('KN','BN') and step=='prior' else set())
            for key in sorted(set(u)&set(v)):
                if key in ['z','center','xyz']:add(u[key],v[key],key,'mm',1000.)
                elif key in ['basis','target'] or key=='delta' and step=='motion':add(u[key],v[key],key,'mm')
                else:add(u[key],v[key],key)
            if step=='refit':
                m=u['mask']&v['mask']
                add(u['target'][m],v['target'][m],'common_target','mm')
            if step=='grid':
                x=u['z'];y=v['z'];m=(x>0)&(y>0)
                add(x[m],y[m],'joint_hit','mm',1000.);add(x>0,y>0,'hit')
            del u,v
        def records(src,key):
            with sealed39(n,src,'view_hashes.csv').open() as f:
                a={r['view']:r for r in csv.DictReader(f) if r['arm']==key}
            assert len(a)==25
            return a
        x=records(U['grid'][0],l);y=records(V['grid'][0],r)
        assert x.keys()==y.keys()
        for cam in sorted(x):
            vh.append(dict(scan=n,pair=pair,camera=cam,**{k:int(x[cam][k]==y[cam][k]) for k in ['median','alpha','rgb']}))
    table(d/'drift.csv',rows);table(d/'ray_equal.csv',vh)
    finish39(n,tag,d,{},__file__,beg,arms=arms,lock=lock,type='drift')
if __name__=='__main__':
    a,ns=args39();torch.set_num_threads(1)
    lock=freeze39(deps39(ns[0]),ns)
    for n in a.scan:report39(n,a.out,lock)
