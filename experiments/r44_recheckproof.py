"""44F13b. Exact reimport and independent render/deletion proof for fixed Long actions."""
from . import r44_parawrite as P, r44_capread as Y
from .r44_capread import X,D,B,R,rec,rk,L,sh,DEV,Path,np,torch,gc,argparse
from unittest.mock import patch
from scipy.spatial import cKDTree
LOCK='2d3fc658675a20c3aa39f553f8b7248a39e6c8956907ccff985db5ca4c0cc274'
REL='4d6388402ad6742b8d7737f632bfda9f58ae407ea7c5792ce72f5b5ce645e51a'
BANK='ebc4719db89846632f094dc38039aefa5e1ae3d81c05dfc33e2206f5ab21bc67'
TAG='f13aRecheckLow'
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
    data,sel,_,_=P.read('vis1','Long',n,'Recheck',bank)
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
    a=argparse.ArgumentParser();a.add_argument('--tag',default='recheckA');u=a.parse_args()
    assert __debug__;R.setup();R.renderer.check_id()
    with patch.object(X,'KEYS',P.H.KEYS):
        load=P.loader('vis1',REL,'f13a','Recheck');bank=P.pair('vis1',BANK)
        pins={};agg=[]
        for n in DEV:
            run(n,u.tag,load,bank);q=folder(u.tag)/f'scan{n}'
            pins[str(n)]=rec.sha(q/'verified.json');agg.append(rec.verify(q)['summary'])
            gc.collect();torch.cuda.empty_cache()
        d=folder(u.tag)/'all';rec.table(d/'replay.csv',agg)
        req=dict(pins=pins,tag=u.tag,layer=LOCK,**R.meta(__file__))
        rec.seal(d,req,[d/'replay.csv']);rec.verify(d,req)
        print('IMPORT_PROOF',rec.sha(d/'verified.json'),flush=True)
