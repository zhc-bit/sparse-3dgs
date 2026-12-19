"""Compare sealed B and extra-view physical samples without any proposal re-ranking."""
import argparse,gc,time,csv
import numpy as np,torch
from scipy.spatial import cKDTree
from . import r44_pairbase as J,r44_physical as H
from .r44_pairbase import R,P,A,N,F,L,rk,rec,sh
PINS={"24":"e9be375f792637790817289b895ed89a25edadb206bb2819cb8c9b1adf5d31c7","37":"d424de02f5cd14b65839dd205877cf30341f7bb1be374dbd888cc0af7805eb77","40":"d306e1893af62f1250619c5804ef81d949b3ea91772ff3efb624239c270b8c96","106":"ded0b38eb524ce3ff1897a5159dbd5baade3dabe1c5b5b2f852ecd081858036c"}
D_MATCH={"24":"f076584c8fa7250c5721291b6b970e793e4c6792e2769830adb88e8fa7c02db5","37":"f120f55519b0b78e6cf3d42d30614b4f0beed67e996ed846fdd710efd4e0d01d","40":"7f1e070727ca34decf743a196327e42beb8e19c71841dfa536525c9d3d0233ac","106":"3dbdf5b97621e5f835642cf2bf9f401facfec14399dcbbc018e8fbff2da4525f"}
D_SCAN={"24":"67caaace819707a10791679134ebd2c5b615409febdb01ce1498be2e84263b9b","37":"a2e15d009bce2212f9108aed86c3fdcb31a1d40ccc7a014a341e497b4b7ed388","40":"d2f9dc9cdeed16a1bd03fd6a3f55974270b84197b865e1cfc43974e1e688e20e","106":"467da117367c5dd23cc0fc0f6d156b24d4fb4ab95f03f689905089c7f422fe84"}
BREF=['K','Low','Mid','Shared']
ARMS=['DepthFit','DepthCheck','OutPool']
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def events(q):
    v=q['pixel']
    assert (v[1:]>v[:-1]).all()
    return v
def pairframe(b,x):
    p=np.union1d(events(b),events(x));ii=[np.searchsorted(p,q['pixel']) for q in (b,x)]
    y=np.empty(len(p),'f8');old=np.empty_like(y);z=np.empty(len(p),'i2')
    take=np.zeros(len(p),bool)
    for a,r in zip((b,x),ii):
        mask=take[r];j=r[mask]
        assert np.array_equal(y[j],a['measured'][mask],equal_nan=True)
        assert np.array_equal(old[j],a['z_ref'][mask]) and np.array_equal(z[j],a['zone'][mask])
        y[r]=a['measured'];old[r]=a['z_ref'];z[r]=a['zone'];take[r]=True
    assert take.all();err=[];hit=[]
    for a,i in zip((b,x),ii):
        q=old.copy();q[i]=a['z_trial'];valid=q>.01
        assert np.array_equal(valid[i],a['now']>=0)
        hit.append(valid);err.append(np.where(valid,abs(q*1000.-y),np.inf))
    good=z>=0;assert (y[good]>0).all()
    a,d=err;before=a<=5;after=d<=5
    flags={'lost':before&~after,'wrong':~hit[0]&hit[1]&~after,'corrected':~before&after,'hurt20':(a<=20)&(d>20)}
    delta=np.minimum(d,200.)-np.minimum(a,200.)
    stats={k:int((g&good).sum()) for k,g in flags.items()}
    stats.update(diffSum=float(delta[good].sum()),optimistic=float(np.minimum(a[good],200.).sum()),
         changes=int(good.sum()),newRight=int((~hit[0]&after&good).sum()),lost5=int((before&~hit[1]&good).sum()))
    return p,z,flags,before,stats
def work(n,tag,vpin):
    start=time.monotonic();torch.cuda.reset_peak_memory_stats();out=R.location(n,tag,'44D-paired')
    src=J.path(n,'pairB1');stamp=PINS[str(n)];rec.match(src/'verified.json',stamp)
    assert rec.verify(src)['request']['books']==J.LOCKS
    gt,k,w=A.inputs(n);disc=w['area'];T=lambda x:torch.as_tensor(x,dtype=torch.float64,device='cuda')
    mref=F.area_dir(n,'pairB1');dref=F.area_dir(n,'scanD3b');obs=A.place(n,'matchD3b')
    for folder,h in [(mref,vpin),(dref,D_SCAN[str(n)]),(obs,D_MATCH[str(n)])]:
        rec.match(folder/'verified.json',h);rec.verify(folder)
    bm=rk.arr(mref/'membership.npz');dm=rk.arr(dref/'membership.npz')
    for m in [bm,dm]:
        for f in ('source_K','virtual_K','Null_5','Null_1','zone','stlIndex'):assert np.array_equal(m[f],k[f])
    native=rec.read(obs/'verified.json')['request']['observations']
    paths={a:N.scorepath('nativeD1' if a=='Null' else 'nativeD3',n,a) for a in ['Null',*ARMS]}
    for a,d in paths.items():rec.match(d/'verified.json',native[a]);rec.verify(d)
    origin,x,_=P.W.source(n,'tasks1',P.controls());centres=x['x'][x['centres']].astype('f8')*1000.
    req=dict(tag=tag,scan=n,native=stamp,virtual=vpin,depth=D_SCAN[str(n)],observations=D_MATCH[str(n)],
        task=origin['hash'],cameras=list(N.COMMON),controls=BREF,arms=ARMS,**R.meta(__file__,N.__file__,J.__file__,A.__file__,F.__file__,H.__file__))
    if (out/'verified.json').exists():rec.verify(out,req);return
    rec.put(out/'request.json',req)
    # The centre partition is fixed even on a scene where every action is rejected.
    zone=k['zone'];eligible=(zone==2)&(w['strict']!=0)&(k['source_K']>5)&~k['Null_5']
    dist,c=cKDTree(centres).query(gt,workers=2,distance_upper_bound=15.00000001)
    inside=np.isfinite(dist);assert (c[inside]<24).all()
    budget=eligible&inside
    G=T(gt);wire=torch.empty(1600*1200,device='cuda',dtype=torch.int32)
    access=torch.as_tensor(w['strict'],device='cuda');logs=[];files=[]
    labels=['fix','risk','lost','wrong','fixTask','fixExact','fixAllB','lostBlocked','wrongBlocked','hurt20','corrected']
    tab={(b,a):{s:[] for s in labels} for b in BREF for a in ARMS}
    raw={a:rk.arr(obs/(a+'.npz')) for a in ARMS}
    metrics={(r['arm'],int(r['view'])):r for r in read(src/'metrics.csv') if r['part']=='fg'}
    for j,v in enumerate(N.COMMON):
        f=f'v{v:02d}'
        ds={a:rk.arr(p/f/'events.npz') for a,p in paths.items()}
        ref=ds['Null'];assert not len(ref['pixel'])
        bs={'K':ref,**{b:rk.arr(src/b/f/'events.npz') for b in BREF[1:]}}
        for r in [*bs.values(),*ds.values()]:
            assert int(r['camera'][0])==v and np.array_equal(r['K'],ref['K']) and np.array_equal(r['E'],ref['E'])
        K,E=T(ref['K']),T(ref['E']);idx=torch.where((access&(1<<j))!=0)[0]
        xyz=G[idx]@E[:3,:3].T+E[:3,3]*1000
        uv=((xyz@K.T)[:,:2]/xyz[:,2:3]).round().long()
        pix=uv[:,1]*1600+uv[:,0]
        assert (pix>=0).all() and (pix<1600*1200).all()
        m={}
        for a,p in paths.items():
            doc=rec.read(p/f/'verified.json')
            m[a],=[q for q in doc['metrics'] if q['part']=='fg']
        for b,bq in bs.items():
            baseline=m['Null'] if b=='K' else metrics[b,v]
            present=k['Null_5'] if b=='K' else bm[b+'_5']
            for a in ARMS:
                area=tab[b,a];p,z,flags,old,stats=pairframe(bq,ds[a])
                count=int(baseline['n']);assert count==int(m[a]['n'])
                delta=float(m[a]['L200'])-float(baseline['L200'])
                assert abs(delta-stats['diffSum']/count)<1.e-5,(n,b,a,v,delta,stats['diffSum']/count)
                logs.append(dict(scan=n,base=b,arm=a,view=v,n=count,L200_B=float(baseline['L200']),
                    L200_D=m[a]['L200'],diff=delta,psnr_B=float(baseline['psnr']),psnr_D=m[a]['psnr'],**stats))
                wire.fill_(-1)
                wire[torch.as_tensor(p,dtype=torch.long,device='cuda')]=torch.arange(len(p),device='cuda',dtype=torch.int32)
                mapped=wire[pix];use=torch.where(mapped>=0)[0]
                ix=sh.numpy(mapped[use]);point=sh.numpy(idx[use])
                assert (z[ix]>=0).all()
                for key in ('lost','wrong','hurt20','corrected'):
                    flag=flags[key][ix];area[key].append(point[flag])
                    if key in ('lost','wrong'):area[key+'Blocked'].append(point[flag&(z[ix]==2)&(zone[point]==2)])
                g=raw[a]
                if len(g['i']):
                    s=np.flatnonzero((g['v']==v)&g['strict']&(g['z']==2)&g['sameTask']&g['euclid']&g['repair5_added']&eligible[g['i']])
                    i=g['i'][s];ii=np.searchsorted(p,g['px'][s])
                    assert np.array_equal(p[ii],g['px'][s]) and dm[a+'_5'][i].all()
                    changed=~old[ii];ok=changed&~present[i]
                    area['fix'].append(i[ok]);area['fixAllB'].append(i[changed])
                    area['fixTask'].append(i[ok&inside[i]&(g['task'][s]==c[i])])
                    area['fixExact'].append(i[ok&g['sameAction'][s]])
        if (j+1)%7==0:print('JOIN_BD',n,j+1,round(time.monotonic()-start,2),flush=True)
    maps=H.weights(gt,w);tasks=[];summary=[]
    for (b,a),sets in tab.items():
        q={k:np.unique(np.concatenate(v)) if v else np.empty(0,dtype='i4') for k,v in sets.items()}
        q['risk']=np.union1d(q['lost'],q['wrong'])
        q['riskBlocked']=np.union1d(q['lostBlocked'],q['wrongBlocked'])
        q['riskInside']=q['risk'][inside[q['risk']]]
        q['riskEligible']=q['risk'][budget[q['risk']]]
        q['fixInside']=q['fix'][inside[q['fix']]]
        assert np.all(eligible[q['fix']]) and np.all(inside[q['fixTask']])
        q['eligible']=np.where(eligible)[0];q['eligibleTask']=np.where(budget)[0]
        f=out/(b+'-'+a+'.npz');rk.pack(f,**q);files.append(f)
        fields=('fixInside','fixTask','riskInside','riskEligible','eligibleTask')
        for rule,wt in maps.items():
            z=H.tally(wt,q);split=[]
            for k0 in range(24):
                q0={k:q[k][c[q[k]]==k0] for k in fields}
                sub=H.tally(wt,q0)
                split.append(dict(scan=n,base=b,arm=a,rule=rule,task=k0,**sub,
                     net=sub['fixTask']-sub['riskInside'],netEligible=sub['fixTask']-sub['riskEligible']))
            tasks.extend(split)
            for k in fields:assert abs(sum(t[k] for t in split)-z[k])<1.e-6
            y=dict(scan=n,base=b,arm=a,rule=rule,**z,net=z['fix']-z['risk'],netHidden=z['fix']-z['riskBlocked'],
                netTasks=z['fixTask']-z['riskInside'],netEligible=z['fixTask']-z['riskEligible'],
                positive=sum(t['net']>0 for t in split),positiveEligible=sum(t['netEligible']>0 for t in split))
            summary.append(y)
            if rule=='disc' and a=='DepthCheck':
                print('COMPARE_B',n,b,*(round(y[v],4) for v in ['fix','risk','net','netHidden','netTasks','positive','netEligible','positiveEligible']),flush=True)
    assert (len(logs),len(summary),len(tasks))==(252,72,1728)
    for name,rows in [('native.csv',logs),('summary.csv',summary),('tasks.csv',tasks)]:
        rec.table(out/name,rows);files.append(out/name)
    rec.seal(out,req,files+[out/'request.json'],seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(out,req);print('BD_READY',n,rec.sha(out/'verified.json'),flush=True)
VIRTUAL={"24":"2217519aabe687d5f2341c4117428dacb56747ec391aa833fcdd1489be8418ec","37":"edc95c6c68386124431542a1cafa9c95171f585799a7bb58c9a57675d0427a8a","40":"54f78c1bf5ad61508267020ce9cc8b3321cd0b54c28c40fbeeac9278d5ac76b3","106":"20d60d814e024eae744ba276988109e2e44e89b6425202328f48254039d028c4"}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    a=p.parse_args();R.setup()
    with torch.no_grad():
        for n in a.scan:work(n,a.tag,VIRTUAL[str(n)]);gc.collect();torch.cuda.empty_cache()
