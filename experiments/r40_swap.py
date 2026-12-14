"""R40A. Attribution on independently reconstructed fields with identical surfel indices.
Only the two learned extinction coefficients travel when optical parameters are swapped.
Geometry, reference sampling density and everything camera-dependent stay with the recipient.
All distances and thresholds in output tables are millimetres.
"""
from .r40_state import *
from .r34_fov import scaled,ready,bank34,target,SIDE,msha
from .r34_atlas import pts,unpack
from .r32_audit import referee
from .r32_sources import camera
def field40(n,key):
    f=sealed39(n,root39(n,key),branch40(key)+'.npz')
    a=pts.cuda(pts.read(f));assert a['xyz'].shape==(3*504*672,3)
    return a
def check40(n,keys,proof):
    refs={};grids={}
    for u in keys:
        s=root39(n,u+'E')
        assert receipt39(n,s)[1]['proof']==proof
        with sealed39(n,s,'view_hashes.csv').open() as f:
            for x in csv.DictReader(f):
                assert x['arm']==branch40(u)
                refs[u,int(x['view'])]=x
        grids[u]=get39(n,s,branch40(u))
    assert len(refs)==25*len(keys)
    return refs,grids
def source40(n,g):
    K,E=camera(n,SOURCES);h,b=504,672
    v,u=np.indices((h,b));uv=np.stack([u,v,np.ones_like(u)],-1)
    views=[];hashes={}
    for j,src in enumerate(SOURCES):
        k,e=g['K'][j],g['E'][j]
        np.testing.assert_allclose(e,E[j],atol=1.e-6)
        z,digest=referee(n,src);hashes[str(src)]=digest
        q=(uv@np.linalg.inv(k).T)@K[j].T
        x,y=np.rint(q[...,:2]).astype(int).transpose(2,0,1)
        ok=(x>=0)&(x<1600)&(y>=0)&(y<1200)
        a=np.where(ok,z[y.clip(0,1199),x.clip(0,1599)],0.)
        views.append((src,k,e,None,T(a),dict(source=(T(ok,torch.bool),None))))
    return views,hashes
def original40(n,k,e,h,b,key,M,v,refs,grids):
    z,c,_,a,_=scaled(k,e,h,b,M,1)
    if v in SOURCES:
        assert torch.equal(z,T(grids[key]['z'][SOURCES.index(v)]))
    else:
        for nm,p in [('median',z),('alpha',a),('rgb',c)]:
            assert refs[key,v][nm]==msha(p),(n,key,v,nm)
    return z.double()*1000.,a
def dif40(n,v,part,pair,t,p,z,truth,mask):
    # p=00, t=11; z[0]=10 geometry intervention, z[1]=01 optical intervention.
    good=mask&(truth>0)
    y=truth[good].double();a=p[good];b=t[good];g,o=(x[good] for x in z)
    assert y.numel()>0
    def loss(x):return torch.where(x>0.,abs(x-y).clamp_max(200.),200.)
    A,B,G,O=map(loss,(a,b,g,o))
    err=B-A;f=.5*(G-A+B-O);q=.5*(O-A+B-G)
    both=(a>0)&(b>0);switch=(a>0)^(b>0)
    assert abs(err-f-q).max()<1.e-8
    delta=abs(b-a)
    d=torch.where(both,delta,0.)
    # Separate additive decomposition for CHANGES in risk, not an assertion about physical cause.
    ranges={'joint01':both&(d<=1.),'joint15':both&(d>1.)&(d<=5.),
        'joint520':both&(d>5.)&(d<=20.),'joint20plus':both&(d>20.),
        'switch':switch,'empty':(a==0)&(b==0)}
    stats=[torch.ones_like(d),d,A,B,G,O,err,abs(err),f,q,abs(f),abs(q),abs(G+O-A-B),
        A<=5.,B<=5.,A>20.,B>20.,(A<=5.)&(B>5.),(A>5.)&(B<=5.),
        (A<=5.)&(B>20.),(A>20.)&(B<=5.),(g>0)&(a>0)&(abs(g-a)>20.),(o>0)&(a>0)&(abs(o-a)>20.)]
    names='n dz A B G O change absolute geometry optical geom_abs opt_abs interaction goodA goodB badA badB harm fix ruin rescue geom_jump opt_jump'.split()
    assert len(stats)==len(names)
    L=torch.stack([r.double() for r in ranges.values()])
    X=torch.stack([r.double() for r in stats])
    out=(L@X.T).cpu().numpy()
    assert round(out[:,0].sum())==y.numel()
    rows=[]
    for label,r in zip(ranges,out):
        rows.append(dict(scan=n,camera=v,part=part,pair=pair,band=label,valid=y.numel(),
            **{k:float(x) for k,x in zip(names,r)}))
    return rows
@torch.no_grad()
def run40a(n,tag,ns,lock):
    arms=['K','L','N']
    if saved40(n,tag,lock,arms):return
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    d=out40(n,tag)
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,ns,root)
    refs,grids=check40(n,arms,proof);extra,hashes=source40(n,grids['K'])
    fields={k:field40(n,k) for k in arms}
    mixed={u+v:unpack(dict(fields[u],axis=fields[v]['axis'])) for u,v in ['KK','LL','NN','LK','KL','NK','KN']}
    rows=[]
    for v,k,e,im,y,sets in extra+bank:
        H,W=y.shape
        z={u:original40(n,k,e,H,W,u,mixed[u+u],v,refs,grids)[0] for u in arms}
        for other in ['L','N']:
            hybrids=[scaled(k,e,H,W,mixed[a],1)[0].double()*1000 for a in (other+'K','K'+other)]
            for part,(mask,_) in sets.items():
                rows+=dif40(n,v,part,'K'+other,z[other],z['K'],hybrids,y,mask)
        if v in SOURCES or len(rows)%120==0:table(d/'drift.csv',rows)
    assert len(rows)==53*2*6
    table(d/'drift.csv',rows)
    finish40(n,tag,d,{},__file__,t,arms=arms,lock=lock,manifest=hh,source=hashes,
             type='drift',confirmed=25*3,replayed=9,video=0)
if __name__=='__main__':
    a,ns=args40();torch.set_num_threads(2)
    lock=freeze40(trip40(ns[0],'KLN'),ns)
    for n in a.scan:run40a(n,a.out,ns,lock)
