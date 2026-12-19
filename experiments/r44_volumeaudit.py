"""Re-use the frozen scanner, exact shared K and the same measurement code for a new layer cohort.
Only the cohort adapters are replaced. Re-check the null at every scan and resolution.
"""
from unittest.mock import patch
import gc,time,csv,argparse,numpy as np,torch
from . import r44_physical as H, r44_virtualgrid as V
from .r44_physical import A,Q,F,R,rec,rk,L
from .r44_scanbank import S,N
original_meta=R.meta
native_path=N.scorepath
def with_files(*files):
    return original_meta(__file__,A.__file__,F.__file__,S.__file__,V.__file__,H.__file__,Q.__file__,N.__file__,*files)
def loadbooks(n,index,arms):
    rows=[]
    for j,(tag,sig) in enumerate(index):
        d=S.dest(n,tag);rec.match(d/'verified.json',sig)
        q=rec.verify(d);b=q['request'];assert b['scan']==n and b['tag']==tag and b['m']==1016064
        if j:
            assert b['field']==rows[0][1]['request']['field'] and tuple(b['order'])==tuple(arms)
        else:
            assert tag=='bankD1' and 'Null' in b['order']
            q=dict(q,request=dict(b,order=['Null']))
        rows.append((d,q))
    return rows
def same(n,tag):
    def data(name):
        d=V.place(n,name);reg=rec.verify(d)
        with (d/'summary.csv').open() as f:rows=[r for r in csv.DictReader(f) if r['arm']=='Null']
        with (d/'cost.csv').open() as f:signatures={r['grid']:r['signature'] for r in csv.DictReader(f) if r['arm']=='Null'}
        return rows,signatures
    assert data(tag)==data('virtual1')
def stock_by_tag(n,books,native):
    names=F.names(books);pins={};paths={};meta={};stats={}
    for i,(folder,book) in enumerate(books):
        tag='nativeD1' if i==0 else native;v=rk.arr(folder/'lookup.npz')
        for a in book['request']['order']:
            d=N.scorepath(tag,n,a);doc=rec.verify(d);r=doc['request']
            assert r['scan']==n and r['tag']==tag and r['arm']==a and r['cameras']==list(N.COMMON)
            assert r['candidate']==book['request']['sets'][a] and r['base']=='K'
            pins[a]=rec.sha(d/'verified.json');paths[a]=d
            meta[a]=(v[a+'_task'],v[a+'_action'])
            stats[a]={x['arm']:x for x in book['summary']}[a]
    pieces={k:[] for k in names}
    for j in range(12,84):
        f=F.load_view(books,j)
        for k in names:
            idx=f[k+'_i']-1016064
            live=idx>=0
            ix=idx[live];t,a=meta[k]
            px=f[k+'_p'][live]
            pieces[k].append(dict(x=F.points(f,px,f[k+'_z'][live]),task=t[ix],act=a[ix],
                view=np.full(len(ix),j-12,'i2'),pixel=px))
    clouds={k:{field:np.concatenate([p[field] for p in p0]) for field in p0[0]} for k,p0 in pieces.items()}
    for k in names:assert len(clouds[k]['act'])==stats[k]['appended']
    return paths,clouds,pins
def run(n,bench,bank,native,arms,locks,scoring):
    gt,old,w=A.inputs(n)
    index=[('bankD1',F.PINS[str(n)][0]),(bank,locks[str(n)])]
    b=loadbooks(n,index,arms)
    names=['Null',*arms]
    assert len(set(names))==len(names)
    def books(i):
        assert i==n
        return b
    scan='scan'+bench;match='match'+bench;area='physical'+bench;tag='virtual'+bench
    with patch.object(R,'meta',with_files),patch.object(F,'banks',books),patch.object(F,'names',lambda _:names),patch.object(F,'PINS',{str(n):[x[1] for x in index]}):
        if scoring=='grid':
            V.score(n,tag,['1c','2c','1h','2h']);same(n,tag)
            print('NULL_EQUAL44D',n,bench,flush=True);return
        F.measure(n,scan)
        d=F.area_dir(n,scan);doc=rec.verify(d)
        m=rk.arr(d/'membership.npz');assert L.digest(m)==doc['digest']
        for k in ('source_K','virtual_K','Null_5','Null_1','zone','stlIndex'):
            assert np.array_equal(m[k],old[k]),(k,n)
        def same_input(i):
            assert i==n
            return gt,m,w
        with patch.object(A,'inputs',same_input),patch.object(A,'stock',lambda i,bs:stock_by_tag(i,bs,native)):
            A.audit(n,match)
        p=A.place(n,match);rec.verify(p);ref=rec.sha(p/'verified.json')
        def verified(i):
            assert i==n and rec.sha(p/'verified.json')==ref
            return p,gt,m,w
        with patch.object(F,'area_dir',lambda i:d),patch.object(H,'PINS',{str(n):ref}),patch.object(H,'gather',verified):
            H.physical(n,area)
        print('MATCHED44D',n,bench,len(arms),rec.sha(d/'verified.json'),ref,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',required=True,type=int,choices=rec.DEV)
    p.add_argument('--bench',required=True);p.add_argument('--native',required=True);p.add_argument('--bank',required=True)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--mode',choices=['grid','area'],required=True)
    p.add_argument('--locks',nargs=4,required=True)
    a=p.parse_args();assert all(s.isalnum() for s in [a.bench,a.native,a.bank,*a.arms])
    assert len(set(a.locks))==4 and a.bench!='1'
    locks=dict(zip(map(str,rec.DEV),a.locks));R.setup()
    for i in rec.DEV:rec.match(S.dest(i,a.bank)/'verified.json',locks[str(i)])
    if a.mode=='grid':V.test()
    for n in a.scan:
        run(n,a.bench,a.bank,a.native,a.arms,locks,a.mode);gc.collect();torch.cuda.empty_cache()
