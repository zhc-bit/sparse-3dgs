"""45D11. Reread and exact deletion check for the frozen complementary merge."""
from . import r44_mergerelease as P, r44_capread as Y
from .r44_capread import X,D,B,R,rec,rk,L,sh,DEV,Path,np,torch,gc,argparse
from unittest.mock import patch
from scipy.spatial import cKDTree
PINS11={"Resolve":{"rel":"a25f73cd8b9f5764496739406654d6a09dca8d9c2322f831a271580e9da1cc67","add":"b5c05036c14e50803be0cbe5cec4a7ae793d773475abfe3150613ab411274824","score":"045e916132d9da3dd011eb8e3eb29a1b89ba5568189d8619c7e337c3455d1dbc"},"Local":{"rel":"b63763f9dec0329c2c8d4b6e0b822b42b34c19dad51368e6ab421339604c4ba0","add":"3286d4edab4e189365b7c3b12d2ba56641dd7a5e04c56464446839845a011405","score":"507c8d63d7063e9fed4efac3010c86e5a20741ac6469482ebe83d4cd3e9e5bf5"}}
BANK='3930ff4b4ecf7c345cf796007e2ce070d9c659779767a0f3f488f030f6991711'
from .r44_mergepair import MODES,BASE,original,select
from .r44_mergerelease import W,A,model,J,H,V,M,C
def producer():
    # Compare every current producer file byte-for-byte, but use the recorded producer revision.
    code=P.X.code()["code"]
    for name,h in code.items():rec.match(Path(P.X.__file__).resolve().parent/name,h)
    return dict(code=code,commit="e56bbb3b4b8d5ec3a22169c0ad926338bbc8f6a1")
def signed_read(t,k,n,m,h):
    assert k=="Long" and m in MODES and n in DEV
    p=P.X.folder(t)/"sealed";rec.match(p/"verified.json",h);v=rec.verify(p)
    if m=="Local":assert v["different"]>0
    q=v["request"];assert q==dict(tag=t,pins=q["pins"],base=BASE,**producer())
    a,e,o,pr=original(n)
    d=P.X.folder(t)/f"scan{n}";rec.match(d/"verified.json",q["pins"][str(n)])
    b=rec.verify(d,dict(tag=t,scan=n,base=BASE,proof=pr,actions=o["hash"],**producer()))
    w=rk.arr(d/"selection.npz");assert L.digest(w)==b["selection"]
    assert np.array_equal(select(a,e,m)[0],w[m])
    return a,w[m],o,dict(policy=k,method=m,bank=h,tag=t,balls=V.BALLS,ids=b["selection"])
def signed_loader(t,h,p,m):
    d=P.X.folder(t)/'release'/p/m;rec.match(d/'verified.json',h)
    r=rec.verify(d)['request']
    assert r['tag']==t and r['method']==m and r['out']==p
    for name,z in r['code'].items():rec.match(Path(__file__).parent/name,z)
    bank=r['seal']
    def load(n,k,unused):
        a,ids,src,proof=signed_read(t,k,n,m,bank)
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

def folder(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44F-capProof'/t)
@torch.no_grad()
def run(n,t,loader,bank):
    q=folder(t)/f'scan{n}'
    req=dict(scan=n,tag=t,release=REL,bank=BANK,raw=TAG,layer=LOCK,balls=P.V.BALLS,cap=X.PIN,
             **R.meta(__file__,Y.__file__,X.__file__,P.__file__,P.X.__file__,D.__file__,B.__file__))
    if (q/'verified.json').exists():rec.verify(q,req);return
    start=R.now();torch.cuda.reset_peak_memory_stats()
    a,tx,cloud,record,v,src=Y.book(n,TAG,'Long',LOCK)
    ctx=D.context(n,'proof'+t);ctx.label='Low'
    ctx.base=D.load(n,'Low',D.book('fullcap1',X.PIN),ctx);assert ctx.X.req==src
    y,ty,_=loader(n,'Long',None)
    p=X.folder(TAG,n,'Long');ix=rk.arr(p/'selection.npz')['index']
    y=B.reduced(y,B.move(ix));assert np.array_equal(tx,ty[ix])
    assert L.digest(B.payload(y))==L.digest(B.payload(a))
    data,sel,_,_=signed_read('merge1','Long',n,METHOD,bank)
    j=sh.numpy(a['ix']);row=sh.numpy(a['row']);x=sh.numpy(a['layer'][0]).astype('f8')
    assert len(np.unique(j))==len(j)==len(np.unique(row)) and np.isin(j,sel).all()
    assert np.array_equal(row,data['id'][j]) and np.array_equal(x,data['x'][j]) and np.array_equal(tx,data['task'][j])
    assert np.isin(tx,np.arange(24)).all() and np.isin(data['donor'][j],[0,1]).all()
    assert np.isin(cloud['act'],j).all()
    centers=P.V.centres(n,'Long')[0]*1000.
    sep=cKDTree(centers).query(centers,2)[0][:,1].min()
    assert sep>=29.9999
    err=0.;depth=0.;dist=0.
    k,e=P.V.P.cams(n,P.H.IDS['fit'])
    for l in (0,1):
        z=data['donor'][j]==l
        if not z.any():continue
        uv,h=P.H.P.project(x[z],k[l],e[l]);pix=row[z]%1920000
        d=np.column_stack((pix%1600,pix//1600));err=max(err,float(abs(uv-d).max()))
        chk=R.P.unproject(uv,h,k[l],e[l])
        depth=max(depth,float(np.linalg.norm(chk-x[z],axis=1).max())*1000.)
        dist=max(dist,float(np.linalg.norm(x[z]*1000.-centers[tx[z]],axis=1).max()))
        assert h.min()>.2
    assert err<.05 and depth<.001
    results=[]
    for phase in ('Empty','Written'):
        u=a if phase=='Written' else B.reduced(a,B.move(np.empty(0,'i8')))
        tasks=tx if phase=='Written' else tx[:0]
        rows,med,cred,cl=X.inspect(ctx,u,tasks,True)
        assert len(rows)==len(record)==108
        for i,(r,s) in enumerate(zip(rows,record)):
            assert r['view']==s['view'] and not r['id_or_z'] and r['deletion']==s['deletion']
            if phase=='Empty' or i<12:
                assert r['result']==r['deletion'] and not (r['alpha'] or r['rgb'] or r['new_median'] or r['active'])
            if phase=='Written':
                assert r['result']==s['result'] and r['depth']==s['depth']
            results.append(dict(phase=phase,**r))
        if phase=='Written':
            c=rk.arr(p/'credits.npz');assert np.array_equal(c['medians'],med) and (cred.max(0)>0).all()
            assert L.digest(cl)==L.digest(cloud)
        else:assert not len(cl['x']) and med.shape==(72,0)
        print('REPLAYED',n,phase,len(rows),len(cl['x']),flush=True)
    info=dict(scan=n,inserted=len(j),tasks=len(np.unique(tx)),views=len(rows),virtual=len(cloud['x']),
              error=err,roundmm=depth,sep=float(sep),dist=dist,ma=max(x['alpha'] for x in rows),mr=max(x['rgb'] for x in rows),
              peak=torch.cuda.max_memory_allocated(),sec=R.now()-start)
    rec.table(q/'replay.csv',results);rec.seal(q,req,[q/'replay.csv'],summary=info);rec.verify(q,req)
    print('VERIFIED_BACK',n,len(j),err,depth,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--method',choices=PINS11,required=True);u=a.parse_args()
    METHOD=u.method;u.tag='merge17'+METHOD+'B';TAG='f17a'+METHOD+'Low'
    LOCK=PINS11[METHOD]['add'];REL=PINS11[METHOD]['rel']
    assert __debug__;R.setup();R.renderer.check_id()
    with patch.object(X,'KEYS',P.KEYS):
        load=signed_loader('merge1',REL,'f17a',METHOD);bank=BANK
        pins={};agg=[]
        for n in DEV:
            run(n,u.tag,load,bank);q=folder(u.tag)/f'scan{n}'
            pins[str(n)]=rec.sha(q/'verified.json');agg.append(rec.verify(q)['summary'])
            gc.collect();torch.cuda.empty_cache()
        d=folder(u.tag)/'all';rec.table(d/'replay.csv',agg)
        req=dict(pins=pins,tag=u.tag,layer=LOCK,**R.meta(__file__))
        rec.seal(d,req,[d/'replay.csv']);rec.verify(d,req)
        print('D11_PROOF',rec.sha(d/'verified.json'),flush=True)
