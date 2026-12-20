"""44F7. A depth ceiling inferred solely from the original triplet, before any side-view scoring."""
from . import r44_confidence as G,r44_independent as I
from .r44_confidence import R,Q,O,rec,DEV,torch,sh,np,gc,argparse,Path
import torch.nn.functional as F
CAM=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,45)
assert len(CAM)==21 and set(CAM).isdisjoint(set(rec.INPUTS)|{42,43,46,47})
MODES=('Median','Cond','Entry','Near','Three','Wide','Window')
ARMS=('Raw',)+tuple(p+k for p in ('N','M') for k in MODES)+('Agree','Either')
LIMIT=1.e4
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-screen'/t)
def window(z,w):
    h,x=z.shape;r=w//2
    p=F.pad(z,(r,r,r,r),value=LIMIT)
    s=p.unfold(0,w,1).unfold(1,w,1).reshape(h,x,w*w)
    v=torch.topk(s,k=3,dim=2,largest=False,sorted=True).values
    return v[:,:,0],v[:,:,2]
def filters(base,cond,entry):
    near,quant=window(entry,3)
    wide=window(entry,5)[1]
    out=dict(Median=base,Cond=cond,Entry=entry,Near=near,Three=torch.minimum(quant,entry),
             Wide=torch.minimum(wide,entry),Window=quant)
    assert tuple(out)==MODES
    assert torch.all((cond<=entry)&(entry<=base)&(near<=out['Three'])&(out['Wide']<=out['Three']))
    return out
def build(n,t):
    n0=G.source(n,'dev')
    m0,_,proof=I.parent(n)
    dev=O.Device(root(t)/'cuda'/f'scan{n}',G.KERNEL,('collect','confidence'))
    vs=G.camera(n,'dev')
    assert set(CAM)<=set(vs)
    req=dict(scan=n,tag=t,native=n0.info,matched=m0.req,proof=proof,arms=list(ARMS),views=list(CAM),
        camera=Q.cam.HASHES[n][0],ptx=dev.sha,**R.meta(__file__,G.__file__,I.__file__,G.C.__file__,Q.__file__,O.__file__,G.F.__file__))
    return req,(n0,m0,dev,vs)
def single(n,i,v,o,dev):
    result,(r,d,_,mask,g)=G.maps(n,i,v,o,dev)
    front=r['id']>=0;z=r['z']
    assert not (front&mask).any() and torch.isfinite(z[front]).all() and z[front].min()>.01
    b=torch.where(front,z,LIMIT)
    c=torch.where(mask,d,b)
    a=b.clone();a[mask]=torch.where(g['Entry'],d[mask],LIMIT)
    assert torch.isfinite(c).all() and torch.all((c>.01)&(c<=LIMIT))
    return filters(b,c,a),result
@torch.no_grad()
def pred(n,i,source):
    n0,m0,dev,vs=source;v=vs[i]
    assert i in CAM and v.role=='readout' and (v.height,v.width)==(1200,1600)
    u,a=single(n,i,v,n0,dev);w,b=single(n,i,v,m0,dev)
    y=u['Three'];z=w['Three']
    out=dict(Raw=torch.full_like(y,LIMIT))
    out.update({'N'+k:x for k,x in u.items()});out.update({'M'+k:x for k,x in w.items()})
    out.update(Agree=torch.maximum(y,z),Either=torch.minimum(y,z))
    assert tuple(out)==ARMS
    row=dict(scan=n,camera=i,**{k:R.digest(d) for k,d in out.items()})
    row.update(n0=a['id'],m0=b['id'],native=a['Entry'],matched=b['Entry'])
    return row,out
def freeze(n,t):
    d=root(t)/'freeze'/f'scan{n}'
    req,s=build(n,t)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    rows=[]
    for i in CAM:
        a,q=pred(n,i,s);rows.append(a);del q
        if len(rows)%7==0:print('SCREEN_VIEW',n,len(rows),flush=True)
    rec.table(d/'rays.csv',rows)
    rec.seal(d,req,[d/'request.json',d/'rays.csv']);rec.verify(d,req)
    print('SCREEN_SCENE',n,rec.sha(d/'verified.json'),flush=True)
def lock(t):
    hashes={};rows=[]
    for n in DEV:
        d=root(t)/'freeze'/f'scan{n}';r=rec.verify(d)['request']
        assert r['tag']==t and r['scan']==n and r['arms']==list(ARMS) and r['views']==list(CAM)
        for k,v in r['code'].items():rec.match(Path(__file__).parent/k,v)
        hashes[str(n)]=rec.sha(d/'verified.json')
        a=G.A.table(d/'rays.csv');assert [int(x['camera']) for x in a]==list(CAM)
        rows+=a
    d=root(t)/'sealed'
    req=dict(tag=t,pins=hashes,arms=list(ARMS),**R.meta(__file__,G.__file__,I.__file__))
    rec.table(d/'all.csv',rows);rec.seal(d,req,[d/'all.csv']);rec.verify(d,req)
    print('SCREEN_LOCK',rec.sha(d/'verified.json'),flush=True)
def unit():
    a=torch.full((4,6),LIMIT);a[0,0]=2.;a[1,0]=1.;a[0,1]=3.
    q=filters(a,a,a)
    assert q['Window'][0,0]==3. and q['Three'][0,0]==2. and q['Near'][0,0]==1.
    assert q['Window'][1,1]==3. and q['Three'][2,1]==LIMIT and q['Wide'][2,1]==3.
    assert all(v[-1,-1]==LIMIT for v in q.values())
    print('SCREEN_TEST',len(ARMS))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','lock','test'])
    p.add_argument('--tag',default='front1');p.add_argument('--scan',nargs='+',type=int,choices=DEV)
    a=p.parse_args();assert __debug__ and a.tag.isalnum()
    if a.stage=='test':unit()
    elif a.stage=='lock':lock(a.tag)
    else:
        R.setup()
        for n in a.scan or DEV:freeze(n,a.tag);gc.collect();torch.cuda.empty_cache()
