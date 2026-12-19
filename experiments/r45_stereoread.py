"""45A6. Post-freeze only. Audit transfer of the source calibration evidence."""
from . import r45_stereovis as Z,r45_peakread as Y
from .r45_stereovis import A,P,R,rec,L,rk,SOURCES,np,argparse,time
import csv
def project(x,d,K,E):
    if not len(x):return np.array([],float),np.array([],bool)
    uv,z=P.project(x,K,E);u,v=np.rint(uv).astype('i8').T
    assert d.shape==(1200,1600)
    depth=d[v.clip(0,1199),u.clip(0,1599)].astype('f8')*.001
    valid=(depth>.1)&(u>=0)&(u<1600)&(v>=0)&(v<1200)
    return (z-depth)*1000.,valid
def run(t,pin):
    d=Z.book(t);rec.match(d/'verified.json',pin);lock=rec.verify(d)['request'];start=time.monotonic()
    out=rec.checked(rec.base(45)/'results'/'45A-paired-score'/t)
    sources={};tables=[];points=[];side=[];frames=[]
    for n in rec.DEV:
        p=Z.place(n,t);rec.match(p/'verified.json',lock['pins'][str(n)]);proof=rec.verify(p)
        q=proof['request'];assert q['location']==Z.REACH and q['stereo']==Z.STEREO and q['generated']==0
        raw=rk.arr(p/'audit.npz');assert L.digest(raw)==proof['identity']
        with open(p/'summary.csv') as f:diag=list(csv.DictReader(f))
        with open(p/'routes.csv') as f:rows=list(csv.DictReader(f))
        assert len(diag)==12 and len(rows)==144
        K,E=R.src.camera(n,SOURCES);ref=[Y.Q.referee(n,c) for c in SOURCES]
        sources[str(n)]=[r[1] for r in ref];dep=[r[0] for r in ref]
        for info in diag:
            cam,method,label=int(info['ref']),info['method'],info['group'];idx=SOURCES.index(cam)
            data=[x for x in rows if x['ref']==info['ref'] and x['method']==method and x['group']==label]
            assert len(data)==12 and len({x['route'] for x in data})==12
            name=f'r{cam}_{method}_{label}'
            x=raw[name+'_xyz'];seen=raw[name+'_clear']
            assert len(x)==int(info['isolated']) and seen.shape==(12,16,len(x))
            check=[project(x,dep[i],K[i],E[i]) for i in range(3)]
            j,k=[q for q in range(3) if q!=idx]
            ok=check[j][1]&check[k][1]
            good=ok&(abs(check[j][0])<=5.)&(abs(check[k][0])<=5.)
            valid=ok&check[idx][1];hidden=good&valid&(check[idx][0]>=8.)
            for m in range(len(x)):
                points.append(dict(scan=n,ref=cam,method=method,group=label,point=m,role='C' if m%2==0 else 'T',validPair=int(ok[m]),
                    pair5=int(good[m]),validAll=int(valid[m]),hidden=int(hidden[m]),a_mm=check[j][0][m],b_mm=check[k][0][m],ref_mm=check[idx][0][m]))
            for line in data:
                i=int(line['route']);use=Z.support(seen[i]);a=use[::2];b=use[1::2]
                assert a.sum()==int(line['C']) and b.sum()==int(line['T'])
                cvalid=a&hidden[::2];tvalid=b&hidden[1::2]
                line.update(pairC=int(cvalid.sum()),pairT=int(tvalid.sum()))
                frames.append(line.copy())
            basic=dict(**info,measured=int(ok.sum()),truePair=int(good.sum()),valid=int(valid.sum()),trueHidden=int(hidden.sum()))
            for mask in ('all','frozen','actual'):
                part=data if mask=='all' else [w for w in data if int(w[mask])]
                def high(col):return max((int(v[col]) for v in part),default=0)
                row=dict(**basic,mask=mask,kept=len(part),ct=sum(int(v['C'])>0 and int(v['T'])>0 for v in part),
                    trueCT=sum(v['pairC']>0 and v['pairT']>0 for v in part),
                    visible=high('visible'),joint=high('joint'),both=high('both'),resolved=high('resolved'),
                    match=sum(int(v['both'])>=2 for v in part))
                tables.append(row)
            if method=='SGM' and label=='Opportunity':
                print('CAN',n,cam,len(x),ok.sum(),good.sum(),hidden.sum(),*(v for r in tables[-3:] for v in (r['kept'],r['both'],r['resolved'])),flush=True)
    req=dict(routes=pin,reference=sources,tag=t,**A.meta(__file__,Z.__file__,Y.__file__,Y.Q.__file__))
    rec.put(out/'request.json',req);paths=[out/'request.json']
    for name,table in [('summary',tables),('points',points),('paths',frames)]:
        if table:
            f=out/(name+'.csv');rec.table(f,table);paths.append(f)
    assert len(tables)==144 and len(frames)==576
    for method in ('SIFT','SGM'):
        for grouping in ('Density','Opportunity'):
            for mask in ('all','frozen','actual'):
                group=[r for r in tables if r['method']==method and r['group']==grouping and r['mask']==mask]
                sums=[sum(int(x[k]) for x in group) for k in ('isolated','measured','truePair','valid','trueHidden','ct','trueCT')]
                passing=[int(any(int(x['scan'])==n and x['both']>=2 for x in group)) for n in rec.DEV]
                strict=[int(any(int(x['scan'])==n and x['resolved']>=2 for x in group)) for n in rec.DEV]
                side.append(dict(method=method,group=grouping,mask=mask,isolated=sums[0],measured=sums[1],pair=sums[2],valid=sums[3],hidden=sums[4],
                    ct=sums[5],trueCT=sums[6],support=sum(passing),resolved=sum(strict)))
                if mask!='frozen':print(method,grouping,mask,*sums,sum(passing),sum(strict),flush=True)
    rec.table(out/'overview.csv',side);paths.append(out/'overview.csv')
    rec.seal(out,req,paths,seconds=time.monotonic()-start);rec.verify(out,req)
    print('PAIR_VERIFIED',rec.sha(out/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--pin',required=True)
    a=p.parse_args();run(a.tag,a.pin)
