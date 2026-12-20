"""45D10. Screen, protect and test the four-camera vote, a matched draw and swapped cameras."""
from . import r44_crossbaseline as X
from .r44_crossbaseline import H,M,V,J,D,C,rec,R,rk,L,I,DEV,sh,task,B,W,Path,np,torch,argparse,gc,A,KEYS,read
def model(m):return "D10"+m
def run(t,h,p,m):
    bank=h;pins={};rows=[]
    for n in DEV:
        ctx,_=V.context(n,p+m)
        for k in KEYS:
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
    assert len(rows)==4*24*len(KEYS)
    d=X.folder(t)/'release'/p/m
    q=dict(tag=t,method=m,seal=h,out=p,pins=pins,**R.meta(__file__,X.__file__,H.__file__,V.__file__,J.__file__,W.__file__))
    rec.table(d/'tasks.csv',rows);rec.seal(d,q,[d/'tasks.csv']);rec.verify(d,q)
    print('D10_RELEASE',m,rec.sha(d/'verified.json'),flush=True)
def loader(t,h,p,m):
    d=X.folder(t)/'release'/p/m;rec.match(d/'verified.json',h)
    r=rec.verify(d)['request']
    assert r['tag']==t and r['method']==m and r['out']==p
    for name,z in r['code'].items():rec.match(Path(__file__).parent/name,z)
    bank=r['seal']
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
    p.add_argument('--data',default='d10a');p.add_argument('--tag',default='f16a')
    p.add_argument('--out',default='f16read1');p.add_argument('--pin');p.add_argument('--method',choices=X.MODES,required=True)
    p.add_argument('--locks',nargs='+');x=p.parse_args()
    assert __debug__ and x.tag.isalnum();R.setup();R.renderer.check_id()
    m=x.method;t=x.tag+m+'Low'
    if x.phase=='protect':run(x.data,x.pin,x.tag,m)
    elif x.phase=='add':A.add(t,KEYS,loader(x.data,x.pin,x.tag,m),(__file__,X.__file__,M.__file__,H.__file__))
    else:A.judge(t,KEYS,x.locks,x.out,m,{k:k for k in KEYS},(__file__,X.__file__,M.__file__,H.__file__))
