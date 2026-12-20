"""44G4a. Complete a ray behind a depth jump from one or both visible ends.
Strictly source-only. Never infer ground truth from visibility at a new camera.
"""
from . import r44_nativefield as F
from .r44_nativefield import DEV,R,L,P,sh,eq,rec,np,Path
import time,gc,csv,argparse
SEED=440492
H,W=504,672
MAXLEN,BRIM=96,48
BANDS=('Pair','Solo','Rim')
ARMS=('Copy','Slope','Bridge','Disrupt')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-strips'/t)
def anchored(z,w):
    """A reciprocal-depth line anchored on a visible endpoint. Extend towards +x."""
    u=1./z
    a=[np.roll(u,j,axis=1) for j in range(1,6)]
    d=sum(j*(u-v) for j,v in enumerate(a,1))/55.
    residual=np.maximum.reduce([np.abs((u-j*d)-v) for j,v in enumerate(a,1)])*z*z
    ok=(np.abs(d)*z*z<=.002)&(residual<=.0025)
    ok[:,:5]=False
    for j in range(6):ok&=np.roll((w>.01)&(abs(w-z)<=.004),j,axis=1)
    assert np.isfinite(d).all()
    return d,ok
def projected(z,gap,d):
    return 1./np.maximum(.25,1./z+gap*d)
def inward(z,w):
    h,b=z.shape;d,v=anchored(z,w)
    x=np.arange(b)[None]
    # Last qualified endpoint before a run of nearer samples. Do not step past
    # a second intervening back surface. At most three transition pixels.
    jump=np.zeros_like(z,bool);carry=jump|True
    for k in range(1,5):
        f=np.roll(z,-k,axis=1);r=np.roll(w,-k,axis=1)
        jump|=carry&(f<=z-.008)&(r>.01)&(r<=z-.005)&(x+k<b)
        carry&=(f<=z+.003)
    a=np.maximum.accumulate(np.where(jump&v,x,-1),axis=1)
    a=np.column_stack([np.full(h,-1),a[:,:-1]])
    lo=np.maximum(a,0);q=np.arange(h)[:,None]
    gap=x-lo;at=z[q,lo];dp=d[q,lo];t=projected(at,gap,dp)
    blocked=(at>=z+.005)&(at>=w+.005)&(w>.01)
    stop=np.maximum.accumulate(np.where(((gap>3)&~blocked)|(z>at+.003),x,-1),axis=1)
    live=(a>=0)&(stop<=a)&(gap<=MAXLEN)&blocked
    return live,gap,at,t,dp
def proposals(z,w,rng):
    assert z.shape==w.shape and z.ndim==2 and (z>.20).all()
    h,b=z.shape
    l=inward(z,w);r=tuple(t[:,::-1] for t in inward(z[:,::-1],w[:,::-1]))
    y,x=np.where(l[0]|r[0])
    left=l[0][y,x]&(~r[0][y,x]|(l[1][y,x]<=r[1][y,x]))
    seq=lambda a,b:np.where(left,a[y,x],b[y,x])
    k,z0,ch,d0=[seq(i,j) for i,j in zip(l[1:],r[1:])]
    g,z1,_,d1=[seq(i,j) for i,j in zip(r[1:],l[1:])]
    span=k+g
    assert (k>=1).all() and (k<=MAXLEN).all() and (span>0).all()
    # Only an independent opposite tangent permits interpolation.
    err=np.maximum(abs(projected(z0,span,d0)-z1),abs(projected(z1,span,d1)-z0))
    both=l[0][y,x]&r[0][y,x]
    dual=both&(err<=np.minimum(.016,.008+.000125*span))
    # If the second end conflicts, do not commit to either hidden sheet.
    keep=~both|dual
    def blend(end):
        return 1./((g/z0+k/end)/span)
    interp=blend(z1)
    alt=z1.copy()
    valid=np.flatnonzero(dual)
    if len(valid)>1:
        perm=rng.permutation(valid)
        alt[perm]=z1[np.roll(perm,1)]
    foil=blend(alt)
    pl=[y[keep],x[keep],(~dual)[keep].astype('i1'),k[keep],np.where(dual,span,0)[keep],
        np.where(left,x-k,x+k)[keep],np.where(dual,np.where(left,x+g,x-g),-1)[keep],
        np.stack((z0,ch,np.where(dual,interp,0.),np.where(dual,foil,0.)),axis=1)[keep]]
    parts=[pl]
    for side in (1,-1):
        dp,va=anchored(z[:,::side],w[:,::side]);q=np.where(va[:,-1])[0]
        r0=np.repeat(q,BRIM);k0=np.tile(np.arange(1,BRIM+1),len(q))
        edge=np.full(len(r0),b-1 if side==1 else 0)
        z0=z[r0,edge];z2=projected(z0,k0,dp[r0,-1]);empty=np.zeros_like(z0)
        parts.append([r0,edge+side*k0,np.full(len(r0),2,'i1'),k0,k0*0,edge,k0*0-1,
                      np.stack((z0,z2,empty,empty),axis=1)])
    return [np.concatenate(q) for q in zip(*parts)],int((both&~dual).sum())
def pixel(xyz,k,e,z):
    uv,d=P.project(xyz,k,e);u,v=np.floor(uv+.5).astype(int).T
    h,w=z.shape
    inside=(u>=0)&(u<w)&(v>=0)&(v<h)&(d>.01)
    ref=z[np.clip(v,0,h-1),np.clip(u,0,w-1)]
    behind=(d-ref>=.005)&(ref>.01)&inside
    return inside,behind
def bank(a,axis,view,K,E,Z):
    y,x,band,gap,span,near,other,depth=a
    u,v=(x,y) if axis==0 else (y,x)
    anchors=(y*W+near) if axis==0 else (near*W+y)
    remote=np.where(other<0,-1,(y*W+other) if axis==0 else (other*W+y))
    c=np.stack([u,v],1).astype('i2')
    z=depth.astype('f4')
    good=(z>.20)&(abs(z-z[:,0:1])<=.08)&(z<2.)
    flags=np.zeros(z.shape,'u1')
    for j in range(len(ARMS)):
        xy=P.unproject(c,z[:,j].astype(float),K[view],E[view])
        total=np.zeros(len(c),'i1');seen=total.copy()
        for ki,ei,zi in zip(K,E,Z):
            inside,behind=pixel(xy,ki,ei,zi)
            total+=inside;seen+=behind
        good[:,j]&=(total==seen)
        flags[:,j]=np.where(good[:,j],1+seen,0)
    q=np.full(len(c),view,'u1')
    assert ((anchors>=0)&(anchors<H*W)).all() and np.all((remote>=0)==(band==0))
    assert not flags[band!=0,2:].any()
    return dict(view=q,axis=np.full_like(q,axis),pixel=c,band=band,gap=gap.astype('i2'),span=span.astype('i2'),
                anchor=(anchors+view*H*W).astype('i4'),far=np.where(remote<0,-1,remote+view*H*W).astype('i4'),
                z=z,flags=flags)
def build(data,K,E,Z,n):
    start=time.perf_counter()
    rng=np.random.default_rng(SEED+n);parts=[];rows=[]
    for j,(k,e,w,pts) in enumerate(zip(K,E,Z,np.split(data['xyz'],3))):
        uv,v=P.project(pts,k,e);y,x=np.indices((H,W))
        err=float(np.max(abs(uv-np.column_stack((x.ravel(),y.ravel())))))
        assert err<.02 and len(v)==H*W and (v>.20).all()
        z=v.reshape(H,W)
        for axis,(zz,ww) in enumerate(((z,w),(z.T,w.T))):
            raw,cross=proposals(zz,ww,rng)
            s=bank(raw,axis,j,K,E,Z)
            for b,name in enumerate(BANDS):
                i=s['band']==b;f=s['flags'][i]
                paired=(f>0).all(1) if b==0 else (f[:,:2]>0).all(1)
                rows.append(dict(scan=n,camera=rec.INPUTS[j],axis=axis,band=name,projection=err,n=int(i.sum()),
                    rejected=cross if b==0 else 0,common=int(paired.sum()),
                    **{arm:int((f[:,u]>0).sum()) for u,arm in enumerate(ARMS)},
                    **{f'behind{k}':int((f[:,2 if b==0 else 1]==1+k).sum()) for k in range(4)}))
            keep=(s['flags']>0).any(1)
            parts.append({k:v[keep] for k,v in s.items()})
    pack={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
    print('STRIP',n,len(pack['z']),round(time.perf_counter()-start,3),flush=True)
    return pack,rows
def test():
    z=np.full((28,120),.7)
    z[:,31:58]=.61;w=z.copy()
    rng=np.random.default_rng(SEED)
    a,c=proposals(z,w,rng)
    y,x,group,gap,span,near,far,d=a
    both=group==0
    assert c==0 and both.sum()==28*27
    assert (abs(d[both]-.7)<1e-9).all() and (span[both]==28).all()
    assert ((group==2).sum()==28*BRIM*2) and not (group==1).any()
    z[:,58:]=.78
    a,c=proposals(z,z.copy(),rng)
    assert c==28*27 and (a[2]!=0).all() and not (((a[1]>=31)&(a[1]<58))).any()
    z=1./np.broadcast_to(1.35+.001*np.arange(120)[None],z.shape).copy()
    ref=z.copy();z[:,31:58]-=.09
    a,c=proposals(z,z.copy(),rng);y,x,b,*_,d=a;i=b==0
    assert i.sum()==28*27 and not c
    q=ref[y[i],x[i]]
    assert max(abs(d[i,1]-q))<1.e-9 and max(abs(d[i,2]-q))<1.e-9
    assert max(abs(d[i,0]-q))>.005 and max(abs(d[i,3]-q))>.005
    z[:,58:]=.58
    a,c=proposals(z,z.copy(),rng)
    assert (a[2]==1).any()
    print('STRIP_UNIT_OK')
def run(n,t):
    assert n in DEV
    start=time.perf_counter()
    data,K,E,Z,rgb,h,spec=F.field(n)
    req=dict(scan=n,tag=t,identity=h,profile=spec,seed=SEED+n,k=MAXLEN,brim=BRIM,
        arms=list(ARMS),bands=list(BANDS),**R.meta(__file__,F.__file__))
    d=root(t)/f'scan{n}'
    if (d/'verified.json').exists():rec.verify(d,req);return
    out,rows=build(data,K,E,Z,n)
    a=d/'rays.npz';b=d/'proposals.csv';p=d/'request.json'
    rec.put(p,req);rec.table(b,rows)
    with rec.produce(a) as fd:np.savez_compressed(fd,**out)
    with np.load(a,allow_pickle=False) as g:assert L.digest(dict(g))==L.digest(out)
    rec.seal(d,req,[a,b,p],identity=L.digest(out),seconds=time.perf_counter()-start)
    rec.verify(d,req)
def seal(t):
    pins={};allrows=[];meta=R.meta(__file__,F.__file__)
    for n in DEV:
        d=root(t)/f'scan{n}'
        a=rec.verify(d);r=a['request'];assert r['tag']==t and n==r['scan'] and r['profile']['definition']==F.CONFIG
        assert r['code']==meta['code'] and r['commit']==meta['commit']
        pins[str(n)]=rec.sha(d/'verified.json')
        with (d/'proposals.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==18;allrows+=rows
    req=dict(tag=t,scans=pins,**meta)
    q=root(t)/'sealed';rec.put(q/'request.json',req);rec.table(q/'proposals.csv',allrows)
    rec.seal(q,req,[q/'request.json',q/'proposals.csv']);rec.verify(q,req)
    print('STRIP_LOCK',rec.sha(q/'verified.json'),flush=True)
def load(n,t,h):
    assert n in DEV
    p=root(t)/'sealed';rec.match(p/'verified.json',h);q=rec.verify(p)['request'];assert q['tag']==t
    for key,val in q['code'].items():rec.match(Path(__file__).parent/key,val)
    d=root(t)/f'scan{n}';rec.match(d/'verified.json',q['scans'][str(n)])
    a=rec.verify(d);r=a['request']
    _,_,ident,k,E,Y=eq.state(n,'Native')
    assert r['scan']==n and r['identity']==ident and F.training(n)[-1]==r['profile']
    with np.load(d/'rays.npz',allow_pickle=False) as f:out=dict(f)
    assert L.digest(out)==a['identity']
    return out,k,E
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['test','run','seal'])
    p.add_argument('--tag',default='gap1');p.add_argument('--scan',type=int,nargs='+',choices=DEV,default=list(DEV))
    a=p.parse_args();assert __debug__
    if a.action=='seal':seal(a.tag)
    else:
        test()
        if a.action=='run':
            for n in a.scan:run(n,a.tag);gc.collect()
