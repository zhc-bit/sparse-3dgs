"""82. Shapley contributions (all 128 configurations, never select an arm)."""
from pathlib import Path
import math,sys,numpy as np
from r52_ms_rays import S,E,M,B,R,D,eng,V,sha,read,J,audit
P=sha(Path(__file__).resolve())
def main(stem,pin):
    assert __debug__ and stem.isdigit() and len(pin)==64
    root=J/('reports/'+stem+'Swap')/pin[:12]
    tags=['PointMean','Loose'] if stem in ['82','86'] else ['Conditional','ZeroMiss','Cover'] if stem=='84' else ['Once','NativeOnly','Balanced']
    rows=[];assoc=[];facts={};anchor=[];names=['L200','L20','miss','h1','h5','fg','whole']
    for tag in tags:
        for n in S.DEV:
            d=root/tag/f'scan{n}';proof=R.verify(d);assert proof['request']['program']==pin
            facts[tag+str(n)]=sha(d/'verified.json')
            raw=S.A.table(d/'intervention.csv');assert len(raw)==3200
            u=np.array([[float(t[k]) for k in names] for t in raw]).reshape(25,128,7)
            assert np.isfinite(u).all()
            for j in range(25):
                sl=raw[j*128:(j+1)*128];assert len(set(x['camera'] for x in sl))==1 and all(int(t['arm'])==i for i,t in enumerate(sl))
            rises=[0,1,4,5,16,17,20,21]
            assert (u[:,rises,2]-u[:,0:1,2]).max()<=1.e-8
            assert (u[:,[2,8,10,32,34,40,42],2]-u[:,0:1,2]).min()>=-1.e-8
            values=u.mean(0);diff=values-values[:1];diff[:,:3]*=-1
            for ix in [0,1,2,4,8,16,32,21,42,63,64,85,106,127]:
                anchor.append(dict(scan=n,tag=tag,arm=ix,**dict(zip(names,diff[ix].tolist()))))
            for basis in ['cell','region','sign']:
                blocks={'cell':[1,2,4,8,16,32,64],'region':[3,12,48,64],'sign':[21,42,64]}[basis]
                labels={'cell':['OldUp','OldDown','WeakUp','WeakDown','StrongUp','StrongDown','RGB'],'region':['Old','Weak','Strong','RGB'],'sign':['Up','Down','RGB']}[basis]
                estimates=[];b=len(blocks)
                for i,part in enumerate(blocks):
                    phi=np.zeros(7)
                    for m in range(2**b):
                        if (m>>i)&1:continue
                        selected=sum(code for j,code in enumerate(blocks) if (m>>j)&1)
                        phi+=(diff[selected|part]-diff[selected])/(b*math.comb(b-1,bin(m).count('1')))
                    estimates.append(phi);rows.append(dict(scan=n,tag=tag,basis=basis,factor=labels[i],**dict(zip(names,phi.tolist()))))
                assert abs(sum(estimates)-diff[127]).max()<1.e-8
            for c,row in enumerate(u):
                z=row[127]-row[0];z[:3]*=-1;assoc.append(dict(scan=n,tag=tag,cam=int(raw[128*c]['camera']),**dict(zip(names,z.tolist()))))
    means=S.summaries(rows,['tag','basis','factor'],names);inter=S.summaries(anchor,['tag','arm'],names)
    dest=root/'summary';tables=dict(means=means,inter=inter,detail=rows,anchor=anchor,percam=assoc)
    for q,t in tables.items():S.compact(dest/'short',q,list(t[0]),t,7)
    S.record(dest,dict(endpoints=facts,program=P),tables)
if __name__=='__main__':main(*sys.argv[1:])
