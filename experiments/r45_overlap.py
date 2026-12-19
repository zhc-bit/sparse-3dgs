"""45A7 post-hoc upper bounds. Measured labels are never sent back to the route planner."""
from . import r45_stereoread as S
from .r45_stereoread import A,P,R,rec,L,rk,SOURCES,np,argparse,time,Z,csv
from pathlib import Path
A6='b2fbbccc19b5b324167885f8bcf8065e0e7a96c35acf537dd8c4bc4417a6a9ae'
E2='cff014634e858a7fa020f36ec690355ed0bddf349089567e064a4fb3ba2bc883'
def tab(p):
    with p.open() as f:return list(csv.DictReader(f))
def overlap(sel,truth,visible):
    # One fixed point must witness both intervals for each target. Do not merge different points across time.
    same=sel[:,:,None]&visible[:,None,:]
    valid=Z.support(visible)&truth
    return ((same[1:10].sum(0)>=2)&same[10:].any(0)&valid[None]).any(1)
def physical(n,summary,pin):
    d=rec.base(44)/f'results/44D-append-physical/scan{n}/areaE2'
    rec.match(d/'verified.json',pin);r=rec.verify(d)
    assert r['request']['regions']==Z.REACH and r['request']['scan']==n
    key='Low' if n==37 else 'Mid';rows=[w for w in tab(d/'tasks.csv') if w['arm']==key and w['rule']=='disc']
    assert [int(w['task']) for w in rows]==list(range(24))
    net=np.array([float(w['net']) for w in rows]);strong=(net>0)&np.array([float(w['strongTask'])>0 for w in rows])
    s,=[w for w in summary if int(w['scan'])==n and int(w['selected'])==1]
    assert s['arm']==key and int(s['tasks'])==(net>0).sum() and int(s['robust'])==strong.sum()
    assert abs(net.sum()-float(s['withinTask']))<1.e-6
    return key,net,strong
def unit():
    a=np.zeros((16,3),bool);b=np.zeros((16,2),bool)
    a[[1,2,10],:]=1;b[[1,2,12],0]=1;b[[4,5,10],1]=1
    assert not overlap(a,np.ones(2,bool),b).any()
    b[10,0]=1
    assert overlap(a,np.ones(2,bool),b).all()
    assert not overlap(a,np.array([False,True]),b).any()
    assert not overlap(a,np.ones(0,bool),b[:,:0]).any()
    b[0,0]=1;assert not overlap(a,np.ones(2,bool),b).any()
def run(tag):
    unit();tic=time.monotonic()
    d=rec.base(45)/'results/45A-paired-score/routes2'
    rec.match(d/'verified.json',A6);v=rec.verify(d)
    sc=rec.base(44)/'results/44E-protected-summary/protectedE2'
    rec.match(sc/'verified.json',E2);meas=rec.verify(sc)['request'];assert meas['balls']==Z.REACH
    summary=tab(sc/'E2-scenes.csv')
    r0=v['request']['routes'];b=Z.book('routes2');rec.match(b/'verified.json',r0);refs=rec.verify(b)['request']
    points=tab(d/'points.csv');routes=tab(d/'paths.csv')
    results=[];detail=[];counters=[]
    for n in rec.DEV:
        folder=Z.place(n,'routes2');rec.match(folder/'verified.json',refs['pins'][str(n)]);q=rec.verify(folder)
        assert q['request']['location']==Z.REACH
        a=rk.arr(folder/'audit.npz');assert L.digest(a)==q['identity']
        pts=a['points'][1];covered=a['covered'][1];assert pts.shape==(24,5,3)
        balls=rec.base(44)/'results/44E-balls-lock/reach1'
        rec.match(balls/'verified.json',Z.REACH)
        dest=rec.base(44)/f'results/44E-balls/scan{n}/reach1'
        rec.match(dest/'verified.json',rec.verify(balls)['request']['book'][str(n)]);rec.verify(dest)
        origin=rk.arr(dest/'balls.npz');np.testing.assert_array_equal(origin['xyz'].astype('f8'),pts[:,0])
        arm,net,strong=physical(n,summary,meas['physical'][str(n)])
        for ref in SOURCES:
            prefix=f'r{ref}';key=prefix+'_SGM_Opportunity'
            xyz=a[key+'_xyz'];cam=a[prefix+'_poses'];K=a[prefix+'_K'];visible=a[key+'_clear']
            filt=lambda ts:[x for x in ts if int(x['scan'])==n and int(x['ref'])==ref and x['group']=='Opportunity' and x['method']=='SGM']
            p=filt(points);paths=filt(routes)
            assert len(p)==len(xyz) and len(paths)==12 and all(int(x['point'])==i and x['role']==('T' if i%2 else 'C') for i,x in enumerate(p))
            hidden=np.array([bool(int(r['hidden'])) for r in p],bool)
            for row in paths:
                i=int(row['route']);flags=a[prefix+'_target'][i].reshape(16,2,24,5)[:,1]
                c=flags[:,:,0]
                coords=np.stack([P.project(pts.reshape(120,3),K,e)[0] for e in cam[i]]).reshape(16,24,5,2)
                sep=np.linalg.norm(coords[:,:,1:]-coords[:,:,:1],axis=3)
                pair=c[:,:,None]&flags[:,:,1:]&covered[:,1:][None]&covered[:,0][None,:,None]
                split=((pair[1:10].sum(0)>=2)&pair[10:].any(0)&((pair&(sep>=4.)).sum(0)>=2)).any(1)
                seen=visible[i]
                cal=seen[:,::2];test=seen[:,1::2]
                allow=Z.support(cal);allow2=Z.support(test)
                assert (allow&hidden[::2]).sum()==int(row['pairC']) and (allow2&hidden[1::2]).sum()==int(row['pairT'])
                paired=cal[:,allow].any(1)
                valid=(c[1:10].sum(0)>=2)&c[10:].any(0)&covered[:,0]
                joint=valid&(c[1:10]&paired[1:10,None]).any(0)&(c[10:]&paired[10:,None]).any(0)
                old=joint&bool(allow2.any());base=old&split
                assert old.sum()==int(row['both']) and base.sum()==int(row['resolved']) and sum(1<<int(j) for j in np.flatnonzero(old))==int(row['taskBits'])
                cert=base&overlap(c,hidden[::2],cal)&bool((allow2&hidden[1::2]).any())
                tight=cert&overlap(c,hidden[1::2],test)
                subsets=dict(base=base,single=cert,tight=tight,netBase=base&(net>0),netSingle=cert&(net>0),
                    netTight=tight&(net>0),strongSingle=cert&strong,strongTight=tight&strong)
                info=dict(scan=n,ref=ref,route=i,arm=arm,legal=int(row['legal']),actual=int(row['actual']),frozen=int(row['frozen']))
                results.append(dict(**info,**{x:int(y.sum()) for x,y in subsets.items()}))
                for j in range(24):
                    detail.append(dict(**info,task=j,net=net[j],strong=int(strong[j]),**{x:int(y[j]) for x,y in subsets.items()}))
        for mode in ('all','actual','frozen','central'):
            rows=[x for x in results if x['scan']==n and (mode=='all' or (x['actual'] and x['ref']==25 if mode=='central' else x[mode]))]
            assert rows and len(rows)<=36
            if mode in ('actual','central'):assert all(x['legal'] for x in rows)
            r=dict(scan=n,mode=mode,paths=len(rows),count=int((net>0).sum()),hard=int(strong.sum()))
            r.update({key:max(x[key] for x in rows) for key in subsets})
            counters.append(r)
            if mode=='actual':print('INTERSECT',n,len(rows),r['count'],r['hard'],*[r[x] for x in subsets],flush=True)
    assert len(results)==144 and len(detail)==3456
    for mode in ('central','all','frozen','actual'):
        print('ATLEAST2',mode,*(sum(r[key]>=2 for r in counters if r['mode']==mode) for key in subsets))
    assert tag.isalnum();out=rec.checked(rec.base(45)/'results/45A-overlap'/tag)
    req=dict(paths=A6,reach=Z.REACH,areas=E2,tag=tag,**A.meta(__file__,Z.__file__,S.__file__))
    rec.put(out/'request.json',req);files=[out/'request.json']
    for name,rows in [('scenes',counters),('routes',results),('tasks',detail)]:
        f=out/(name+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(out,req,files,seconds=time.monotonic()-tic);rec.verify(out,req)
    print('INTERSECT_SEAL',rec.sha(out/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);run(p.parse_args().tag)
