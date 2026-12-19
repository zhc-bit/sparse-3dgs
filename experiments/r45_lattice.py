"""R45C7 source-side reconstruction. One GPU pass to replay exact stable masks. No reference-depth or held-out camera access."""
from . import r45_withdraw as W
from .r45_withdraw import G,A,J,C,H,B,F,P,R,rec,meta,np,argparse,time,SOURCES,Path,gc,torch,cKDTree
TRIAL='0759479d14ad71cc49e08365406564428a503d49e0619e62107ece81f8752ab0'
ORIGINAL='e065fb286a0f5477547e298efddd7047c030347cd6d2da9e5466db4a17edeecc'
POOL=G.W.GRID
def home(t,stage='footprints'):
    assert t.isalnum() and stage in ('footprints','peaks','scored')
    return rec.checked(rec.base(45)/'results'/('45C7-'+stage)/t)
def group(n,name):
    assert n in rec.DEV and name in W.SAMPLES
    if name=='Original':
        base,d,pin=J.root('guide3'),J.where(n,'guide3'),W.GUIDE
    else:
        base,d,pin=C.book('replicate1'),C.where(n,'replicate1'),TRIAL
    rec.match(base/'verified.json',pin);q=rec.verify(base)['request']
    rec.match(d/'verified.json',q['book'][str(n)]);v=rec.verify(d)
    assert v['request']['scan']==n
    if name=='Original':
        joint=H.root('joint1');rec.match(joint/'verified.json',ORIGINAL)
        actions=H.records(joint,rec.verify(joint),'proposals.csv')
    else:actions=H.records(d,v,'proposals.csv')
    y=[r for r in actions if int(r['scan'])==n and r['model']=='Dec']
    r,location=W.get(n,name)
    assert np.array_equal(H.vector(y,'task'),np.arange(len(r['x']))) and np.array_equal(H.vector(y,'cls'),r['label'])
    return d,v,y,r,location
def save(t):
    st=time.monotonic();d=home(t)
    assert list(SOURCES)==[22,25,28] and np.array_equal(POOL,np.arange(-48,49)*.0005)
    req=dict(tag=t,inputs=[W.GUIDE,TRIAL],points=[G.LOCK,W.NEW],original=ORIGINAL,radius=6.,**meta(__file__,W.__file__,A.__file__,B.__file__,C.__file__,J.__file__,G.W.__file__))
    rec.put(d/'request.json',req);files=[d/'request.json'];rows=[]
    R.setup();torch.cuda.reset_peak_memory_stats()
    for n in rec.DEV:
        X,part,_,source=B.M.source(n)
        for name in W.SAMPLES:
            path,v,labels,r,loc=group(n,name)
            if name=='Original':assert v['request']['source']==loc
            else:assert v['request']['lock']==loc
            record=H.records(path,v,'summary.csv');pack=dict(x=r['x'],label=r['label'],ray=r['ray'])
            for b in range(3):
                s=A.anchors(X,part,r,b);view=X.work[b]
                f=rec.match(path/f'Dec-{b}.npz',v['files'][f'Dec-{b}.npz'])
                with np.load(f,allow_pickle=False) as z:y=z['y']
                base,logs,sd=A.estimates(n,s,y,'Dec')
                old,=[j for j in record if int(j['b'])==b and j['model']=='Dec']
                mae=float(np.mean([x['anchor_mae'] for x in logs if x['shift']==0]))
                assert abs(mae-float(old['mae']))<1.e-7
                if b==1:np.testing.assert_allclose(base['MarLocalQ']-s['z'],H.vector(labels,'MarLocalQ'),rtol=0.,atol=1.e-9)
                if name=='Repeat':assert B.M.sha(s['pts'])==old['ash']
                data=dict(K=view.k,E=view.e,pts=s['pts'],az=s['az'],z=s['z'],uv=s['uv'],check=base['MarLocal'],sigma=sd)
                pack.update({f'b{b}_'+k:a for k,a in data.items()})
                rows.append(dict(scan=n,group=name,camera=SOURCES[b],location=loc,source=source,registered=rec.sha(path/'verified.json'),
                     anchors=len(s['az']),total=len(r['x']),min_distance=float(s['ds'].min()),anchor_mae=mae,
                     pts=B.M.sha(s['pts']),range_sha=B.M.sha(s['az'])))
            f=d/f'{n}-{name}.npz'
            with rec.produce(f) as w:np.savez_compressed(w,**pack)
            files.append(f)
        del X,part;gc.collect();torch.cuda.empty_cache()
        print('FOOTPRINTS',n,time.monotonic()-st,flush=True)
    assert len(rows)==24 and sum(x['total'] for x in rows)==3*3981 and min(x['min_distance'] for x in rows)>6.
    rec.table(d/'summary.csv',rows);files.append(d/'summary.csv')
    rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('PROJECTION_INPUT',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    save(p.parse_args().tag)
