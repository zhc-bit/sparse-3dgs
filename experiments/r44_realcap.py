"""44F9. Rebuild both CapLive budgets on the locked full-frame K field."""
from . import r44_nativeadd as X,r44_rear as C,r44_independent as I
from .r44_nativeadd import rec,F,R,B,L,rk,sh,H,torch,np,DEV,gc,Path,argparse,SimpleNamespace,aperture
from unittest.mock import patch
from contextlib import ExitStack
BUDGET={'Low':10160,'Mid':25401}
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-nativeB'/t)
def parent(n):
    x,part=F.restore(n,'full3',X.NATIVE)
    p=F.support(n,'full3')
    return x,part,rec.sha(p/'verified.json')
def run(t,n):
    with ExitStack() as u:
        meta=R.meta
        u.enter_context(patch.object(I,'parent',parent));u.enter_context(patch.object(I,'ORIGIN',X.NATIVE))
        u.enter_context(patch.object(R,'meta',lambda *z:meta(__file__,X.__file__,F.__file__,*z)))
        I.create(n,t);gc.collect();torch.cuda.empty_cache()
        for label,budget in BUDGET.items():
            C.run(n,SimpleNamespace(tag=t,pool=t,budget=budget,arms=['CapLive']))
            gc.collect();torch.cuda.empty_cache()
            v=rec.verify(B.outdir(n,t,budget,'CapLive'))
            print('NATIVE_CAP',n,label,v['summary'][0]['live'],v['summary'][0]['gain_new'],flush=True)
def lock(t):
    pins={};pools={};data=[]
    for n in DEV:
        pool=I.pathsaved(n,t);entry=rec.verify(pool)
        pools[str(n)]=rec.sha(pool/'verified.json')
        assert entry['request']['book']==X.NATIVE and entry['request']['tag']==t
        for key,k in BUDGET.items():
            d=B.outdir(n,t,k,'CapLive');q=rec.verify(d);r=q['request']
            for f,v in r['code'].items():rec.match(Path(__file__).parent/f,v)
            assert r['name']=='CapLive' and r['budget']==k and r['tag']==t and r['pool_sha']==pools[str(n)]
            assert r['source']==entry['request']['source'] and q['parent_unchanged']==r['source']['field']
            a,=q['summary']
            assert a['valid'] and not (a['source_all_z'] or a['source_gained'] or a['source_lost'])
            assert a['live']<=k and a['proposed']<=k and max(a['source_all_rgb'],a['source_all_alpha'])<=.01
            pins[f'{n}-{key}']=rec.sha(d/'verified.json')
            assert L.digest(rk.arr(d/'layer.npz'))==q['identity']
            data.append(dict(branch=key,limit=k,**a,sec=q['seconds'],bytes_peak=q['peak'],setup=entry['seconds']))
    out=root(t)/'sealed'
    r=dict(tag=t,budget=BUDGET,origin=X.NATIVE,pins=pins,pools=pools,**R.meta(__file__,F.__file__,X.__file__,I.__file__,C.__file__,B.__file__))
    rec.table(out/'baseline.csv',data);rec.seal(out,r,[out/'baseline.csv']);rec.verify(out,r)
    print('LOCK_CAP',rec.sha(out/'verified.json'),flush=True)
def book(t,h):
    d=root(t)/'sealed';rec.match(d/'verified.json',h)
    b=rec.verify(d)['request']
    assert b['tag']==t and b['budget']==BUDGET and b['origin']==X.NATIVE
    for f,v in b['code'].items():rec.match(Path(__file__).parent/f,v)
    return b
def load(n,key,reg,ctx):
    k=BUDGET[key];p=B.outdir(n,reg['tag'],k,'CapLive');h=reg['pins'][f'{n}-{key}']
    rec.match(p/'verified.json',h);q=rec.verify(p)
    assert q['request']['source']==ctx.X.req
    raw=rk.arr(p/'layer.npz');assert L.digest(raw)==q['identity']
    a=B.restore(raw);assert a['law']=='CapLive' and len(a['ix'])==q['summary'][0]['live']
    aperture.attach(a,ctx.X.obj,ctx.stable,ctx.dev)
    return a
def context(n,tag):
    x,y,h=parent(n);dev=aperture.engine(n,tag)
    return SimpleNamespace(X=x,n=n,dev=dev,stable=y['stable2'],pin=h)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['run','lock'])
    p.add_argument('--tag',default='fullcap1');p.add_argument('--scan',type=int,nargs='+',choices=DEV)
    a=p.parse_args();assert __debug__ and a.tag.isalnum()
    if a.phase=='lock':lock(a.tag)
    else:
        R.setup();R.renderer.check_id()
        for n in a.scan or DEV:run(a.tag,n);gc.collect();torch.cuda.empty_cache()
