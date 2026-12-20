"""44G6 and 46K2. Empirical support on the projected subpixel footprint.
Labels, held masks, scanner points and withheld RGB are unavailable to ranking.
"""
from . import r44_confidence as G
from .r44_confidence import R,P,Q,A,S,O,rec,np,torch,sh,csv,Path,DEV,TRANSFER,SUBSETS,gc,argparse
from unittest.mock import patch
CASES={'dev':('proof1','845e2f7c316c2c76f8ccc580f87f993350051be0aedbe5a4c949447af976bc99'),
       'prior':('proofT1','304d9070facc64ccc9b2c01d0e7faadfbee55e27b404c5e4d3cf76b546f17162')}
ARMS=('TopA','Random','Entry','Count','Shape','Foot','Joint')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-rank'/t)
def base(group):
    a,h=CASES[group];d=G.root(a)/'sealed';rec.match(d/'verified.json',h)
    r=rec.verify(d)['request'];assert r['group']==group and r['tag']==a and tuple(r['arms'])==G.ARMS
    for f,v in r['code'].items():rec.match(Path(__file__).parent/f,v)
    return r
def reproj(pts,k,e,z):
    T=lambda x:torch.as_tensor(np.array(x,copy=True),device=pts.device,dtype=torch.float64)
    K=T(k);E=T(e);img=T(z);h,w=z.shape[1:]
    rays=pts[None,:,:]@E[:,:3,:3].transpose(1,2)+E[:,None,:3,3];D=rays[:,:,2]
    uv=(rays@K.transpose(1,2))[:,:,:2]/D.clamp_min(.01)[:,:,None]
    origin=uv.floor().long();fx,fy=(uv-origin).unbind(-1)
    idx=torch.arange(3,device=pts.device)[:,None]
    votes=torch.zeros_like(D);bad=torch.zeros_like(D)
    for xx in (0,1):
        for yy in (0,1):
            x=origin[:,:,0]+xx;y=origin[:,:,1]+yy
            p=img[idx,y.clamp(0,h-1),x.clamp(0,w-1)]
            legal=(D>.01)&(x>=0)&(y>=0)&(x<w)&(y<h)&(p>.01)
            s=(fx if xx else 1.-fx)*(fy if yy else 1.-fy)*legal
            diff=(D-p)/.005
            votes+=s*(1.-diff.abs()).clamp_min(0.)
            bad+=s*(diff< -1.)
    assert votes.min()>=0 and bad.min()>=0 and (votes+bad).max()<1.+1.e-9
    return (1.-(1.-votes).prod(0)).clamp(0.,1.)*(1.-bad).prod(0).clamp(0.,1.)
def rank(n,i,a):
    alpha=a['alpha'].astype('f8');shape=a['mass'].astype('f8')*a['plane'].astype('f8')
    soft=a['soft'].astype('f8')
    count=a['count'].astype('i4')
    count=np.where(a['free']>0,-1,count)
    index=np.arange(len(alpha),dtype='i4')
    order=lambda score:np.lexsort((index,-alpha,-score)).astype('i4')
    out=dict(TopA=order(alpha),Random=np.random.default_rng(G.SEED+n*4096+i).permutation(len(alpha)).astype('i4'),
       Entry=order(a['entry'].astype('i4')),Count=order(count),Shape=order(alpha*shape),
       Foot=order(alpha*soft),Joint=order(alpha*shape*soft))
    assert tuple(out)==ARMS
    for x in out.values():assert np.array_equal(np.sort(x),index)
    return out
def disk(f,a):
    with rec.produce(f) as stream:np.savez_compressed(stream,**a)
def load(f):
    with rec.checked(f).open('rb') as s:
        with np.load(s,allow_pickle=False) as b:return dict(b)
def collect(n,i,v,obj,dev,old):
    raw=G.condition;values=[]
    def extract(*args):
        z=raw(*args);values.append(z[-2]);return z
    with patch.object(G,'condition',extract):record,data=G.maps(n,i,v,obj,dev)
    assert all(str(x)==old[k] for k,x in record.items())
    field,median,rgb,mask,gate=data;frac,=values
    y,x=torch.where(mask);z=median[mask]
    points=G.unproject(v,y,x,z);cnt,free,use=G.support(points,obj.K,obj.E,obj.Z)
    p=reproj(points,obj.K,obj.E,obj.Z)
    a=dict(index=(y*v.width+x).int(),z=z,alpha=field['alpha'][mask],mass=frac[:,0],plane=frac[:,1],
      count=cnt.byte(),free=free.byte(),valid=use.byte(),soft=p.float(),entry=gate['Entry'],
      before=field['rgb'][mask],after=rgb[mask])
    a={k:sh.numpy(o) for k,o in a.items()};order=rank(n,i,a)
    n0=int(a['entry'].sum());assert np.all(np.diff(a['index'])>0) and len(z)==int(old['Cond'])
    for mode in ARMS[:3]:
        pick=np.sort(order[mode][:n0])
        assert np.array_equal(pick,np.flatnonzero(sh.numpy(gate[mode])))
    return a,dict(scan=n,camera=i,raw=len(z),quota=n0,inputs=R.L.digest(a),order=R.L.digest(order))
@torch.no_grad()
def freeze(n,group,t):
    tag,pin=CASES[group];prior=base(group)
    d=G.root(tag)/'freeze'/f'scan{n}';rec.match(d/'verified.json',prior['pins'][str(n)])
    q=rec.verify(d)['request'];views=G.camera(n,group)
    manifest={int(x['camera']):x for x in A.table(d/'sealed.csv')}
    o=G.source(n,group);dev=O.Device(root(t)/'cuda'/f'scan{n}',G.KERNEL,('collect','confidence'))
    assert dev.sha==q['ptx'] and o.info==q['model'] and set(views)==set(manifest) and len(views)==25
    req=dict(scan=n,group=group,tag=t,seal=pin,arms=list(ARMS),seed=G.SEED,
          **R.meta(__file__,G.__file__,G.C.__file__,Q.__file__,O.__file__))
    p=root(t)/'rank'/f'scan{n}'
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);files=[p/'request.json'];rows=[]
    for v,cam in views.items():
        a,r=collect(n,v,cam,o,dev,manifest[v]);f=p/f'v{v:02d}.npz'
        disk(f,a);files.append(f)
        b=load(f);assert R.L.digest(b)==r['inputs'] and R.L.digest(rank(n,v,b))==r['order']
        rows.append(r)
        if len(rows)%10==0:print('RANK_CAM',n,len(rows),flush=True)
    rec.table(p/'freeze.csv',rows);files.append(p/'freeze.csv')
    rec.seal(p,req,files);rec.verify(p,req)
    print('RANK_SCENE',n,sum(r['raw'] for r in rows),sum(r['quota'] for r in rows),flush=True)
def lock(t,group):
    pins={};rows=[]
    for n in SUBSETS[group]:
        p=root(t)/'rank'/f'scan{n}';q=rec.verify(p)['request']
        assert q['scan']==n and q['seal']==CASES[group][1] and q['group']==group and tuple(q['arms'])==ARMS
        for f,v in q['code'].items():rec.match(Path(__file__).parent/f,v)
        rows+=A.table(p/'freeze.csv');pins[str(n)]=rec.sha(p/'verified.json')
    assert len(rows)==len(pins)*25
    p=root(t)/'frozen';q=dict(group=group,tag=t,arms=list(ARMS),pins=pins,**R.meta(__file__,G.__file__))
    rec.table(p/'all.csv',rows);rec.seal(p,q,[p/'all.csv']);rec.verify(p,q)
    print('RANK_LOCK',rec.sha(p/'verified.json'),flush=True)
def test():
    k=np.eye(3)[None].repeat(3,0);e=np.eye(4)[None].repeat(3,0)
    z=np.zeros((3,2,2));z[0,0,0]=1.
    a=torch.tensor([[0.,0.,1.],[.5,.5,1.],[-.5,.5,1.],[0.,0.,1.01]],dtype=torch.float64)
    p=reproj(a,k,e,z)
    torch.testing.assert_close(p,torch.tensor([1.,.25,.25,0.],dtype=p.dtype),rtol=0.,atol=1.e-11)
    z[1,0,0]=1.02;p=reproj(a,k,e,z)
    assert p[0]==0. and p[1]==.1875
    print('RANK_UNIT_OK')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['test','rank','seal'])
    p.add_argument('--tag',default='choose1');p.add_argument('--group',choices=SUBSETS,default='dev')
    v=p.parse_args();assert __debug__
    if v.stage=='test':test()
    elif v.stage=='seal':lock(v.tag,v.group)
    else:
        R.setup()
        for n in SUBSETS[v.group]:freeze(n,v.group,v.tag);gc.collect();torch.cuda.empty_cache()
