"""44F13. Commit frozen real-side photometric interventions without any evaluation data."""
from . import r44_parallax as X
from .r44_parallax import H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A
def pair(t,h):
    r=X.read(t,h);bank=M.pair(X.TAG,X.SIGN)
    return r,bank,dict(photometric=h,tag=t,balls=V.BALLS,prior=X.SIGN)
def read(t,k,n,m,z):
    r,bank,sig=z
    a,native,o,old=M.read(X.TAG,k,n,'Native',bank)
    w=X.load(t,n,k,r);ids=w['ix']
    assert np.array_equal(ids,np.flatnonzero(a['chosen'])) and np.array_equal(ids[w['Native']],native)
    for key in ('task','donor','id','fresh'):assert np.array_equal(w[key],a[key][ids])
    assert m in X.MODES
    return a,ids[w[m]],o,dict(policy=k,method=m,selection=L.digest(w),**sig)
def model(m):return 'D6'+m
def run(t,h,p,m):
    bank=pair(t,h);pins={};rows=[]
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
    print('D6_RELEASE',m,rec.sha(d/'verified.json'),flush=True)
def loader(t,h,p,m):
    d=X.root(t)/'release'/p/m;rec.match(d/'verified.json',h)
    r=rec.verify(d)['request']
    assert r['tag']==t and r['method']==m and r['out']==p
    for name,z in r['code'].items():rec.match(Path(__file__).parent/name,z)
    bank=pair(t,r['seal'])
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
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['protect','add','judge'])
    p.add_argument('--data',default='vis1');p.add_argument('--tag',default='f13a')
    p.add_argument('--out',default='f13read1');p.add_argument('--pin');p.add_argument('--method',choices=X.MODES,required=True)
    p.add_argument('--locks',nargs='+');x=p.parse_args()
    assert __debug__ and x.tag.isalnum();R.setup();R.renderer.check_id()
    m=x.method;t=x.tag+m+'Low'
    if x.phase=='protect':run(x.data,x.pin,x.tag,m)
    elif x.phase=='add':A.add(t,H.KEYS,loader(x.data,x.pin,x.tag,m),(__file__,X.__file__,M.__file__,H.__file__))
    else:A.judge(t,H.KEYS,x.locks,x.out,m,{k:k for k in H.KEYS},(__file__,X.__file__,M.__file__,H.__file__))
