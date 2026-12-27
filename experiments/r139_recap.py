"""139. Shapley contributions (all 256 configurations, never select an arm)."""
from pathlib import Path
import math,sys,numpy as np
from r52_ms_rays import S,E,M,B,R,D,eng,V,sha,read,J,audit
P=sha(Path(__file__).resolve())
def main(stem,pin):
    assert __debug__ and stem.isdigit() and len(pin)==64
    root=J/('reports/'+stem+'Swap')/pin[:12]
    tags=['Pile','PermPile','Budget']
    rows=[];assoc=[];facts={};anchor=[];names=['L200','L20','miss','h1','h5','fg','whole']
    for tag in tags:
        for n in S.DEV:
            d=root/tag/f'scan{n}';proof=R.verify(d);assert proof['request']['program']==pin
            facts[tag+str(n)]=sha(d/'verified.json')
            raw=S.A.table(d/'intervention.csv');assert len(raw)==6400
            baseline={'Pile':('R132A','MeanPile'),'PermPile':('R120A','Pile'),'Budget':('R132A','MeanPile')}[tag]
            hashed,metrics=audit(n,{'A':baseline,'B':('R120A' if tag=='Pile' else 'R132A',tag)})
            stage=S.A.table(d/'endpoints.csv')
            assert len(stage)==50
            for j,entry in enumerate(stage):
                label=entry['name'];v=int(entry['camera'])
                assert label==('A' if j%2==0 else 'B')
                assert all(entry[t]==hashed[label][v][t] for t in ('rgb','alpha','id','z'))
                record=raw[256*(j//2)+255*(j%2)]
                assert int(record['camera'])==v
                for reg in ['whole','fg']:
                    assert abs(float(record[reg])-float(metrics[label][v,reg]['psnr']))<1.e-4
                assert abs(float(record['L200'])-float(metrics[label][v,'whole']['L200']))<1.e-5
            print('VERIFIED',n,tag,len(stage),flush=True)
            u=np.array([[float(t[k]) for k in names] for t in raw]).reshape(25,256,7)
            assert np.isfinite(u).all()
            for j in range(25):
                sl=raw[j*256:(j+1)*256];assert len(set(x['camera'] for x in sl))==1 and all(int(t['arm'])==i for i,t in enumerate(sl))
            values=u.mean(0);diff=values-values[:1];diff[:,:3]*=-1
            for ix in [0,21,42,63,64,85,106,127,128,149,170,191,192,213,234,255]:
                anchor.append(dict(scan=n,tag=tag,arm=ix,**dict(zip(names,diff[ix].tolist()))))
            for basis in ['fine','source','frequency']:
                blocks={'fine':[1,2,4,8,16,32,64,128],'source':[3,12,48,64,128],'frequency':[21,42,64,128]}[basis]
                labels={'fine':['C0L','C0H','C1L','C1H','C2L','C2H','Reference','RGB'],'source':['C0','C1','C2','Reference','RGB'],'frequency':['Low','High','Reference','RGB']}[basis]
                estimates=[];b=len(blocks)
                for i,part in enumerate(blocks):
                    phi=np.zeros(7)
                    for m in range(2**b):
                        if (m>>i)&1:continue
                        selected=sum(code for j,code in enumerate(blocks) if (m>>j)&1)
                        phi+=(diff[selected|part]-diff[selected])/(b*math.comb(b-1,bin(m).count('1')))
                    estimates.append(phi);rows.append(dict(scan=n,tag=tag,basis=basis,factor=labels[i],**dict(zip(names,phi.tolist()))))
                assert abs(sum(estimates)-diff[255]).max()<1.e-8
            for c,row in enumerate(u):
                z=row[255]-row[0];z[:3]*=-1;assoc.append(dict(scan=n,tag=tag,cam=int(raw[256*c]['camera']),**dict(zip(names,z.tolist()))))
    means=S.summaries(rows,['tag','basis','factor'],names);inter=S.summaries(anchor,['tag','arm'],names)
    dest=root/'summary';tables=dict(means=means,inter=inter,detail=rows,anchor=anchor,percam=assoc)
    for q,t in tables.items():S.compact(dest/'short',q,list(t[0]),t,7)
    S.record(dest,dict(endpoints=facts,program=P),tables)
if __name__=='__main__':main(*sys.argv[1:])
