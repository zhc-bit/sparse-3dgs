"""119B. Measure drift across repeated endpoints. No truth, ranking, re-selection or source attribution."""
from r53_build import A,B,J,R,k,T,sha,read,load
from pathlib import Path
import numpy as np
P=sha(Path(__file__).resolve());root=J/'reports/119Drift'/P[:12]
def main():
    assert __debug__
    rows=[];proof={}
    for n in A.DEV:
        def take(num,digest):
            p=J/f'results/R{num}A/scan{n}'
            h=read(p.parent/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
            R.match(p/'verified.json',h);req=R.verify(p)['request']
            assert req['program']==digest
            proof[f'{num}-{n}']=h
            return p,req
        a,ra=take(118,'b7cdeec14e59a286a7fee1dff1d806a4bb775fc19dfd7a6e79839a5f867135b1')
        b,rb=take(119,'4430a256db9d723cf85f64b291bbb74ec089aa6165e0a99e77f10ba4021f1129')
        assert ra['source']==rb['source'] and ra['front']==rb['front']
        assert np.array_equal(load(a/'index.npz')['id'],load(b/'index.npz')['id'])
        for p in sorted(b.glob('[CU]???.npz')):
            z=load(a/p.name)['hit'].reshape(2,10,31752)[:,:4]
            w=load(p)['hit'].reshape(2,16,31752)[:,[0,1,14,15]]
            for i,setting in enumerate(['Base','Fine']):
                for j in range(4):
                    x=z[i,j].astype(np.float64);y=w[i,j].astype(np.float64)
                    gap=np.abs(x-y);assert np.isfinite(gap).all()
                    miss=(x==0.)!=(y==0.);active=(x>0.)&(y>0.)
                    count=lambda q:int(np.count_nonzero(q))
                    rows.append(dict(scan=n,tag=p.stem,setting=setting,endpoint='E'+str(j),changed=count(gap>0.),
                        above001=count(active&(gap>.001)),above01=count(active&(gap>.1)),above1=count(active&(gap>1.)),
                        above25=count(active&(gap>2.5)),miss=count(miss),maxmm=float(gap[active].max()),
                        b20=float(np.minimum(gap,20.).mean()),b200=float(np.minimum(gap,200.).mean())))
    assert len(rows)==384
    import csv,io
    def tab(filename,items):
        buf=io.StringIO();out=csv.DictWriter(buf,list(items[0]),lineterminator='\n')
        out.writeheader()
        for d in items:out.writerow({k:'%.8f'%v if isinstance(v,float) else v for k,v in d.items()})
        f=root/filename;f.parent.mkdir(parents=True,exist_ok=True)
        with f.open('xb') as t:t.write(buf.getvalue().encode())
        print(filename,sha(f),flush=True)
    tab('raw.csv',rows);tab('worst.csv',sorted(rows,key=lambda r:-r['changed'])[:10])
    q=[]
    for j in range(4):
        select=[a for a in rows if a['endpoint']=='E'+str(j)]
        assert len(select)==96
        q.append(dict(endpoint='E'+str(j),bad=sum(x['changed']>=.005*31752 for x in select),maximum=max(x['changed'] for x in select),
            **{key:sum(x[key] for x in select) for key in ['changed','above001','above01','above1','above25','miss']},
            b20=float(np.mean([x['b20'] for x in select])),b200=float(np.mean([x['b200'] for x in select]))))
    tab('tally.csv',q)
    R.seal(root,dict(program=P,items=proof),B.allfiles(root));R.verify(root)
    print('REPLAY119',sha(root/'verified.json'),flush=True)
if __name__=='__main__':main()
