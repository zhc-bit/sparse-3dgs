"""R37D. Scan-based audit after subset commitment. This is a point support test, not mesh CD."""
from .r37_commit import restore37, saved37, out37, freeze37, finish37, args37, receipt37
from .r36_cloud import (domain36, label36, load36, describe36, digest36, Engine, cKDTree,
                        archive, precise, torch, np, cpu35, time, io, table)
@torch.no_grad()
def audit37(n,ns,tag,src,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    w,M,ctx,q=restore37(n,ns,src);arms=q['arms'][1:]
    if saved37(n,tag,lock,arms):return
    d=out37(n,tag);files={};eng=Engine('cuda',d)
    obs,stl,valid,inputs=load36(n,ns)
    label,hs=label36(n);gt=stl[valid];flags=label(gt)
    hidden=gt[flags[:,0]]
    assert len(hidden)>0
    def knn(x,y):return eng.fit(x).kneighbors(y,1,True)[0].ravel()
    xyz=cpu35(M['parent']['base'][0]).astype(float)*1000.
    xyz=xyz[domain36(xyz,obs)[0]]
    init=knn(xyz,hidden)
    rng=np.random.default_rng(370400+n)
    def independent(x,y,dist,number):
        sel=rng.choice(len(y),min(number,len(y)),replace=False)
        truth=cKDTree(x).query(y[sel],k=1,workers=2)[0]
        error=float(np.max(np.abs(truth-dist[sel])));assert error<1.e-8
        return dict(n=len(sel),error=error)
    pool=cpu35(ctx['x'])*1000.
    dist=knn(stl,pool);inside,known=domain36(pool,obs);classes=label(pool)
    test={'base':independent(xyz,hidden,init,256),'stl':independent(stl,pool,dist,256)}
    old=receipt37(n,'36C' if len(ns)==4 else '36CT')[1]
    assert old['base']==digest36(init) and old['truth']==hs and old['evidence']==inputs
    rows=[]
    for key in arms:
        u=ctx['bank'][key];ix=cpu35(u['ix']);wt=cpu35(u['weight'][0]).astype(float)
        for option,t in [('geometry',wt>=0.),('strong',wt*.86>=.5),('live',wt*.86>=1./255)]:
            take=ix[t];a=take[known[take]];z=pool[take[inside[take]]]
            assert len(a)>0 and len(z)>0
            value=knn(z,hidden)
            if option=='geometry':
                test[key]=independent(z,hidden,value,128)
            both=np.minimum(value,init)
            x=dict(scan=n,arm=key,selection=option,total=len(ix),chosen=len(take),
                in_box=len(z),occ=int(classes[a,0].sum()),visible=int(classes[a,2].sum()),
                **describe36(dist[a],np.ones(len(a),bool),np.ones(len(a))),
                hidden=len(hidden),before=float(init.mean()),after=float(both.mean()),
                c20=float(np.minimum(20.,both).mean()),better=int((value<init).sum()),
                nearest=digest36(value))
            for i in (1,2,5):
                x['new'+str(i)]=int(((init>i)&(both<=i)).sum());x['base'+str(i)]=int((init<=i).sum())
            rows.append(x)
        table(d/'cloud.csv',rows)
        print('CLOUD37',n,key,rows[-3]['new5'],rows[-3]['p5'],round(time.monotonic()-tic,1),flush=True)
    archive(d,files,'diagnosis',dist=dist,cls=classes,inside=inside,known=known)
    files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish37(n,tag,d,files,__file__,tic,arms=arms,src=src,lock=lock,type='cloud',
             checks=test,evidence=inputs,truth=hs,base=digest36(init),queries=len(eng.calls))
if __name__=='__main__':
    a,ns=args37(['src'])
    lock=freeze37([a.src,'36C' if len(ns)==4 else '36CT'],ns)
    for n in a.scan:audit37(n,ns,a.out,a.src,lock)
