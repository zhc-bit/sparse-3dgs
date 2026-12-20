"""44F14. Instantiate only immutable depth IDs and locked source colours from D7."""
from . import r44_finite as X
from .r44_finite import H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A
def side(q,raw,rgb,sel,ids,j):
    donor=raw['id'][sel]//1920000;u=donor==j;v=sel[u];label=ids[u]
    rows=raw['id'][v];level=raw['level'][v].astype('i8')
    y,x=np.divmod(rows%1920000,1600)
    z=q['levels'][j,raw['cell'][v],level]
    k,e=q['k'][j],q['e'][j];uv=np.column_stack([x,y])
    p=H.P.unproject(uv,z,k,e);color=rgb[j,y,x].astype('f4')/255.
    rot=np.broadcast_to(e[:3,:3].T,(len(p),3,3)).astype('f4').copy()
    assert np.all(abs(np.linalg.det(rot)-1.)<1.e-5)
    if len(p):
        a,b=H.P.project(p,k,e)
        assert abs(uv-a).max()<.02 and abs(b-z).max()<1.e-5
    cos=np.abs((J.unit(p-H.P.center(e))*rot[:,:,2]).sum(1))
    return dict(x=p.astype('f4'),rot=rot,color=color,id=rows.astype('i8'),task=label.astype('i4'),
             dist=raw['dist'][v],err=np.zeros(len(v),'f8'),cos=cos,donor=donor[u].astype('i2'),
             plane=level.astype('i1'),cost=raw['score'][v],slack=raw['margin'][v])
def inputbook(t,h):
    p=X.root(t)/'matched'/'sealed';rec.match(p/'verified.json',h);r=rec.verify(p)['request'];assert t==r['tag']
    for name,v in r['code'].items():rec.match(Path(__file__).parent/name,v)
    return r,X.book(t,r['bank'])
def pool(t,m):return X.root(t)/'pool'/m
@torch.no_grad()
def prepare(t,h,m):
    r,bank=inputbook(t,h);pins={};rows=[]
    for n in DEV:
        q,rgb=X.load(t,bank,n);d=X.root(t)/'matched'/f'scan{n}'
        rec.match(d/'verified.json',r['pins'][str(n)]);v=rec.verify(d);raw=rk.arr(d/'pixels.npz')
        assert v['identity']==L.digest(raw) and v['request']['bank']==r['bank'] and v['request']['scan']==n
        obj,part,old=D.parent(n)
        driver=task.O.Device(pool(t,m)/'driver'/f'scan{n}')
        base=pool(t,m)/f'scan{n}'
        req=dict(tag=t,method=m,scan=n,source=obj.req,parent=old,matched=h,balls=V.BALLS,**X.meta(__file__))
        if not (base/'verified.json').exists():
            rec.put(base/'request.json',req);files=[base/'request.json'];identity={};stats=[];st=R.now();counts=[]
            torch.cuda.reset_peak_memory_stats()
            for idx,k in enumerate(H.KEYS):
                center=V.centres(n,k)[0];assert np.array_equal(q['centers'][q['group'][idx]],center)
                sel,ids,dup=X.select(raw,q,k,m)
                views=[side(q,raw,rgb,sel,ids,j) for j in (0,1)]
                a,total,stats0=V.offers(n,k,views,obj,part,driver)
                assert total==len(sel) and np.isin(a['id'],raw['id'][sel]).all()
                y=V.counts(n,k,a,strict=a['strict'],safe=a['legal'],fit=a['chosen']);stats+=y
                counts.append(dict(arm=k,admitted=total,duplicates=dup,voxel=len(a['id']),
                    strict=int(a['strict'].sum()),legal=int(a['legal'].sum()),chosen=int(a['chosen'].sum()),
                    tasks=sum(row['fit']>0 for row in y)))
                f=base/(k+'.npz');rk.pack(f,**a);files.append(f)
                identity[k]=L.digest(a);assert L.digest(rk.arr(f))==identity[k]
                print('ADMISSIBLE',n,m,k,total,len(a['id']),int(a['strict'].sum()),int(a['legal'].sum()),int(a['chosen'].sum()),flush=True)
            for label,data in [('tasks',stats),('counts',counts)]:
                f=base/(label+'.csv');rec.table(f,data);files.append(f)
            rec.seal(base,req,files,identity=identity,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-st)
        rec.verify(base,req);pins[str(n)]=rec.sha(base/'verified.json');rows+=C.rows(base/'tasks.csv')
        del obj,part;gc.collect();torch.cuda.empty_cache()
    d=pool(t,m)/'sealed';rec.table(d/'tasks.csv',rows);rec.seal(d,dict(tag=t,method=m,matched=h,pins=pins,**X.meta(__file__)),[d/'tasks.csv'])
    rec.verify(d);print('D7_FIT',m,rec.sha(d/'verified.json'),flush=True)
def pair(t,h,m):
    p=pool(t,m)/'sealed';rec.match(p/'verified.json',h)
    r=rec.verify(p)['request'];assert t==r['tag'] and r['method']==m
    for file,z in r['code'].items():rec.match(Path(__file__).parent/file,z)
    return r,dict(pool=h,matched=r['matched'],tag=t,balls=V.BALLS)
def read(t,k,n,m,z):
    r,sig=z
    d=pool(t,m)/f'scan{n}';rec.match(d/'verified.json',r['pins'][str(n)]);v=rec.verify(d)
    assert v['request']['matched']==r['matched'] and v['request']['method']==m and v['request']['scan']==n
    a=rk.arr(d/(k+'.npz'));assert L.digest(a)==v['identity'][k]
    assert np.array_equal(V.centres(n,k)[0],a['centres']) and np.array_equal(a['chosen'],J.pick(a))
    return a,np.flatnonzero(a['chosen']),dict(request=v['request'],hash=v['identity'][k]),dict(policy=k,method=m,**sig)
def model(m):return 'D7'+m
def run(t,h,p,m):
    bank=pair(t,h,m);pins={};rows=[]
    for n in DEV:
        ctx,_=V.context(n,p+m)
        for k in H.KEYS:
            a,ix,o,q=read(t,k,n,m,bank)
            W.write(ctx,p+k,model(m),o,a,J.layer(a),ix,q,(__file__,X.__file__,M.__file__,V.__file__,J.__file__,H.__file__,C.__file__))
            d=W.dest(n,model(m),p+k);r=rec.verify(d);s=r['request']
            assert s['pin']==q and s['actions']==o['hash'] and s['selection']==L.digest(dict(ix=ix))
            assert r['summary']['valid'] and r['summary']['live']<=len(ix)
            pins[str(n)+k]=rec.sha(d/'verified.json')
            for row in C.rows(d/'tasks.csv'):
                row['policy']=k;rows.append(row)
            gc.collect();torch.cuda.empty_cache()
        del ctx;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==4*24*len(H.KEYS)
    d=X.root(t)/'release'/p/m
    q=dict(tag=t,method=m,seal=h,out=p,pins=pins,**X.meta(__file__))
    rec.table(d/'tasks.csv',rows);rec.seal(d,q,[d/'tasks.csv']);rec.verify(d,q)
    print('D7_RELEASE',m,rec.sha(d/'verified.json'),flush=True)
def loader(t,h,p,m):
    d=X.root(t)/'release'/p/m;rec.match(d/'verified.json',h)
    r=rec.verify(d)['request']
    assert r['tag']==t and r['method']==m and r['out']==p
    for name,z in r['code'].items():rec.match(Path(__file__).parent/name,z)
    bank=pair(t,r['seal'],m)
    def load(n,k,unused):
        a,ids,src,proof=read(t,k,n,m,bank)
        q=W.dest(n,model(m),p+k);rec.match(q/'verified.json',r['pins'][str(n)+k])
        v=rec.verify(q);meta=v['request']
        assert meta['pin']==proof and meta['actions']==src['hash'] and meta['selection']==L.digest(dict(ix=ids))
        data=rk.arr(q/'layer.npz');assert v['identity']==L.digest(data) and v['summary']['valid']
        y=B.restore(data);j=sh.numpy(y['ix'])
        assert np.isin(j,ids).all() and np.array_equal(sh.numpy(y['row']),a['id'][j])
        assert all(torch.equal(q0,w) for q0,w in zip(B.pick(J.layer(a),y['ix']),y['layer']))
        tasks=a['task'][j].astype('i4')
        return y,tasks,dict(policy=k,field=v['identity'],balls=V.BALLS,seal=h,source=t,method=m,
            protected=r['pins'][str(n)+k],task=L.digest(dict(x=tasks)))
    return load
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','protect','add','judge'])
    p.add_argument('--data',default='sides1');p.add_argument('--tag',default='f14a')
    p.add_argument('--out',default='f14read1');p.add_argument('--pin');p.add_argument('--method',choices=X.ARMS,required=True)
    p.add_argument('--locks',nargs='+');x=p.parse_args()
    assert __debug__ and x.tag.isalnum();R.setup();R.renderer.check_id()
    m=x.method;t=x.tag+m+'Low'
    if x.phase=='prepare':prepare(x.data,x.pin,m)
    elif x.phase=='protect':run(x.data,x.pin,x.tag,m)
    elif x.phase=='add':A.add(t,H.KEYS,loader(x.data,x.pin,x.tag,m),(__file__,X.__file__,M.__file__,H.__file__))
    else:A.judge(t,H.KEYS,x.locks,x.out,m,{k:k for k in H.KEYS},(__file__,X.__file__,M.__file__,H.__file__))
