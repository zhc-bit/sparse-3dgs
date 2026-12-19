"""Read-only 44F4/45C9 referee. F2 common rays and actual accepted surfels are different denominators."""
from . import r45_sidequery as U,r44_volumecheck as Prev
from .r45_sidequery import S,C,P,D,R,L,sh,rk,B,rec,torch,np,Path,CAM,argparse,time,csv,gc,cv2
F2FIT='55f4ee5a22ffd5e6bd09b048105a6defc551ae5f827a307fbfc28609b58907da'
F2CHECK='729b36a7fb3821cf5c8cb10f71280e62196e2ae3ee33bff7b4034c419ac6f2e0'
F2FINAL='1ea185187e3fe48e67a90db34ad0e93fd450c6cfad12c558a6a6d01e96bd14af'
DONOR='volumeprobes1'
def previous(n):
    Prev.locked(DONOR,'fit',F2FIT);Prev.locked(DONOR,'check',F2CHECK);Prev.FPIN=F2FIT
    a,h=D.read(n,DONOR);assert a['request']['balls']==S.Z.REACH
    assert np.array_equal(h['centres'],S.Z.volume(n)['xyz'].astype('f8'))
    x=Prev.selected(n,DONOR);ids=x['DepthFit']
    r=rec.base(44)/'results/44F-protected-lock/protectedF2'
    m=rec.read(r/'sealed.json',F2FINAL);arm='Low' if n==37 else 'Mid'
    p=rec.base(44)/f'results/44F-protected/scan{n}/protectedF2'/arm
    rec.match(p/'verified.json',m['files'][f'{n}-{arm}']);q=rec.verify(p)
    model=B.restore(rk.arr(p/'addition.npz'));ix=sh.numpy(model['ix'])
    assert len(ix)==q['summary']['retained'] and np.isin(ix,x['DepthCheck']).all()
    assert np.array_equal(h['id'][ix],sh.numpy(model['row']))
    labels={k:h[k][ids] for k in ('x','donor','task','id')};labels.update(accepted=x['yes'],retained=np.isin(ids,ix))
    assert (labels['donor']==labels['id']//1920000).all()
    return labels
def ideal(x,ref):
    xyz=B.move(x)
    return {k:sh.numpy(v) for k,v in P.side.ideal(xyz,*ref[:3]).items()}
def common(n,t,pin,ref):
    a=previous(n);g=C.read(n,t,pin)
    K,E,Z=[sh.numpy(x) for x in ref[:3]];flag=ideal(a['x'],ref)
    assert np.all(~flag['dual']|flag['match'])
    N=len(a['id']);rows=[];tasks=[]
    x=a['id']%1600;y=a['id']//1600%1200;i=a['donor']
    depth=Z[i,y,x].astype('f8');assert (depth>200.).all()
    for j,cam in enumerate(CAM):
        ix=i==j
        if not ix.any():continue
        pt,z=R.P.project(a['x'][ix],K[j],E[j])
        np.testing.assert_allclose(pt,np.column_stack([x[ix],y[ix]]),atol=.1,rtol=0.)
        np.testing.assert_allclose(z*1.e3,depth[ix],atol=.05,rtol=0.)
        if cam in g:
            mask=C.full(g[cam]['query'].astype('f4'))
            assert (mask[y[ix],x[ix]]>.999).all()
    data=dict(**a,dual=flag['dual'],supported=flag['match'],observed_mm=depth)
    strata={'all':np.ones(N,bool),'confirmed':a['accepted'],'retained':a['retained'],'dual':flag['dual'],
        'single':flag['match']&~flag['dual'],'unsupported':~flag['match'],'from46':i==0,'from42':i==1}
    for method in C.MODES:
        pred=np.zeros(N,'f8')
        for j,cam in enumerate(CAM):
            ix=i==j
            if cam in g:
                yhat=C.full(g[cam][method])
                pred[ix]=yhat[y[ix],x[ix]].astype('f8')*1000.
        assert np.isfinite(pred).all()
        exists=pred>10.;err=np.where(exists,np.abs(pred-depth),np.inf);loss=np.minimum(err,200.)
        data[method]=pred
        def entry(sel):
            return dict(total=int(sel.sum()),valid=int((sel&exists).sum()),hit3=int((sel&(err<=3)).sum()),
                hit5=int((sel&(err<=5)).sum()),hit20=int((sel&(err<=20)).sum()),
                early5=int((sel&exists&(pred<depth-5.)).sum()),late5=int((sel&exists&(pred>depth+5.)).sum()),
                cost=float(loss[sel].sum()),L200=float(loss[sel].mean()) if sel.any() else '')
        for name,mask in strata.items():
            out=entry(mask);assert out['valid']==out['early5']+out['late5']+out['hit5']
            rows.append(dict(scan=n,model=method,part=name,**out))
        for task in range(24):tasks.append(dict(scan=n,model=method,task=task,**entry(a['task']==task)))
    return rows,tasks,data
def truth(n,t,ref,test,votes,queries):
    rows=[];tasks=[];arrays={}
    for key in S.PHOTO:
        _,a=U.keep(n,t,'query',queries,key);_,b=U.keep(n,t,'veto',votes,key)
        ids=b['eligible'];assert np.array_equal(ids,np.flatnonzero(a['chosen']))
        assert np.isin(b['accepted'],ids).all()
        left=a['donor'][ids]==0;N=len(ids)
        source=ideal(a['x'][ids],ref) if N else None
        target=ideal(a['x'][ids],test) if N else None
        cause=lambda r,k:r[k] if N else np.empty(0,bool)
        same=lambda r:np.where(left,cause(r,'left'),cause(r,'right'))
        unsafe=cause(source,'conflict')|cause(target,'conflict')
        support=same(source)&same(target)&~unsafe
        yes=np.isin(ids,b['accepted']);swap=np.isin(ids,b['exchange'])
        assert np.array_equal(yes,np.where(left,b['left_yes'],b['right_yes']))
        flags=dict(chosen=np.ones(N,bool),sameFit=same(source),sameCheck=same(target),same=support,
            both=cause(source,'dual')&cause(target,'yes'),anyPair=cause(source,'yes')&cause(target,'yes'),
            accepted=yes,correct=yes&support,conflict=yes&unsafe,unproven=yes&~support&~unsafe,
            swapped=swap,swappedCorrect=swap&support,swappedUnsafe=swap&unsafe)
        row,per=U.counts(n,key,a['task'][ids],flags)
        assert row['accepted']==row['correct']+row['conflict']+row['unproven']
        assert row['same']>=row['correct']
        rows.append(row);tasks+=per
        arrays.update({key+'_'+k:x for k,x in flags.items()})
        arrays[key+'_eligible']=ids;arrays[key+'_task']=a['task'][ids]
        print('SAME_SIDE',n,key,*[row[k] for k in ('chosen','same','accepted','correct','correctTasks','conflict','swappedCorrect')],flush=True)
    return rows,tasks,arrays
@torch.no_grad()
def run(n,t):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    v,pin=U.previous(t,'veto');q,p0=U.previous(t,'query');a,depth=U.previous(t,'depth')
    assert v['previous']==p0 and q['previous']==depth
    fit=P.actual(n,'fit','D1');test=P.actual(n,'check','D1')
    req=S.request(n,t,'audit',__file__,C.__file__,U.__file__,D.__file__,P.side.__file__,Prev.__file__,Path(fit[4][0]),
        previous=pin,query=p0,inputs=depth,source=fit[3],test=test[3],base=[F2FIT,F2CHECK,F2FINAL])
    p,done=S.start(n,t,'audit',req)
    if done:return
    measurements,tasks,data=common(n,t,depth,fit)
    new,newtasks,arrays=truth(n,t,fit,test,v,q)
    files=[p/'request.json']
    for name,z in [('fixed',measurements),('fixedtasks',tasks),('offered',new),('newtasks',newtasks)]:
        f=p/(name+'.csv');rec.table(f,z);files.append(f)
    for name,z in [('rays',data),('judgment',arrays)]:
        f=p/(name+'.npz');rk.pack(f,**z);files.append(f);assert L.digest(z)==L.digest(rk.arr(f))
    rec.seal(p,req,files,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated());S.link(n,t,'audit')
def seal(t):
    v,pin=U.previous(t,'veto')
    fixed=[];offered=[];pins={}
    for n in rec.DEV:
        d=S.site(n,t,'audit');a=S.link(n,t,'audit');pins[str(n)]=rec.sha(d/'verified.json')
        assert a['request']['previous']==pin
        data=rk.arr(d/'rays.npz')
        with (d/'fixed.csv').open() as f:raw=list(csv.DictReader(f))
        with (d/'fixedtasks.csv').open() as f:cells=list(csv.DictReader(f))
        for k in C.MODES:
            row,=[r for r in raw if r['model']==k and r['part']=='all']
            sub=[r for r in cells if r['model']==k];assert len(sub)==24
            p=data[k];q=data['observed_mm']
            errors=[min(abs(float(x)-float(y)),200.) if x>10 else 200. for x,y in zip(p,q)]
            for mm in (3,5,20):
                name='hit'+str(mm)
                assert int(row[name])==sum(z<=mm for z in errors)==sum(int(r[name]) for r in sub)
            assert abs(sum(errors)-float(row['cost']))<1.e-6 and abs(sum(float(x['cost']) for x in sub)-float(row['cost']))<1.e-6
        fixed+=raw
        with (d/'offered.csv').open() as f:offered+=list(csv.DictReader(f))
    summary=[];total=[]
    for k in C.MODES:
        for group in ('all','confirmed','retained','single','dual','unsupported','from46','from42'):
            vs=[r for r in fixed if r['part']==group and r['model']==k and int(r['total'])>0]
            if not vs:continue
            record=dict(model=k,part=group,scenes=len(vs))
            for key in ('total','valid','hit3','hit5','hit20','early5','late5'):record[key]=sum(int(r[key]) for r in vs)
            record['L200']=float(np.mean([float(r['L200']) for r in vs]))
            record['acc5']=float(np.mean([float(r['hit5'])/int(r['total']) for r in vs]))
            if group=='all':
                assert record['total']==2625 and len(vs)==4
                print('COMMON9',k,record['hit5'],round(record['L200'],6),round(record['acc5'],6),flush=True)
            summary.append(record)
    for k in S.PHOTO:
        rows=[r for r in offered if r['arm']==k];assert len(rows)==4
        total.append(dict(arm=k,**{col:sum(int(r[col]) for r in rows) for col in rows[0] if col not in ('arm','scan')}))
    d=U.book(t,'audit');req=dict(tag=t,balls=S.Z.REACH,previous=pin,pins=pins,models=list(S.PHOTO),**S.meta(__file__,U.__file__,S.__file__,C.__file__))
    rec.put(d/'request.json',req);files=[d/'request.json']
    for name,z in [('common',summary),('actions',total),('fixed',fixed),('offered',offered)]:
        f=d/(name+'.csv');rec.table(f,z);files.append(f)
    rec.seal(d,req,files);rec.verify(d,req);print('C9_AUDIT',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',nargs='+',choices=rec.DEV,type=int)
    a=p.parse_args()
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup();cv2.setNumThreads(1)
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
