"""Measure signed coalition contributions to first-hit performance after sealing."""
from itertools import permutations
from pathlib import Path
import gc,numpy as np,torch
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());ROOT=J/'results/R77A'
def one(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    a=load(path/'baseline.npz');z=T(a['z']);layer=T(a['layer']);pool=T(a['pool']).bool();seen=y>0.
    e0=(z.double()-y).abs().clamp_max(20.);rows=[]
    steps=S.A.table(path/'detail.csv');assert len(steps)==59
    for draw in range(-1,32):
        data=load(path/f'grid{draw}.npz')
        for item in [t for t in steps if int(t['draw'])==draw]:
            label=item['tag'];value=a['z'].copy()
            value.flat[np.cumsum(data[label+'Id'])]=data[label+'Val']
            assert k.rawsha(value)==item['hash']
            depth=T(value);e1=(depth.double()-y).abs().clamp_max(20.)
            for part,mask in [('all',seen),('selected',pool),('remainder',~pool),('near',layer==1),('local',layer==2),('far',layer==3)]:
                m=mask&seen;avg=lambda x:float(torch.where(m,x.double(),0.).sum()/m.sum())
                rows.append(dict(scan=n,tag=label,part=part,draw=draw,region=int(m.sum()),num=int(item['num']),base=avg(e0),
                      gain=avg(e0-e1),h1=100*(avg(e1<=1.)-avg(e0<=1.)),help=100*avg(e1<e0),
                      harm=100*avg(e1>e0),changed=100*avg(depth!=z),miss=100*(avg(depth<=0.)-avg(z<=0.))))
    print('EVALUATED',n,len(rows),r['mismatch'],flush=True)
    return rows,dict(verified=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];lock={}
    for n in S.DEV:
        r,p=one(n);raw+=r;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    keys=['tag','part'];fields=['region','num','base','gain','h1','help','harm','changed','miss']
    detail=S.summaries(raw,['scan']+keys,fields)
    avg=S.summaries(detail,keys,fields)
    contrib=[]
    for n in S.DEV:
        for part in ['all','selected','remainder','near','local','far']:
            rows={t['tag']:t for t in detail if int(t['scan'])==n and t['part']==part}
            for orig in ['0','S']:
                metrics=['gain','h1','help','harm']
                changes=np.zeros((3,len(metrics)))
                val=lambda tag:np.array([float(rows['G'+''.join(tag)][k]) for k in metrics])
                for order in permutations(range(3)):
                    tag=[orig]*3
                    for i in order:
                        before=val(tag);tag[i]='P'
                        changes[i]+=(val(tag)-before)/6.
                assert np.max(np.abs(changes.sum(0)-(val('PPP')-val(orig*3))))<1.e-7
                for i,name in enumerate(['near','local','far']):
                    count=rows['G'+('0'*i+'P'+'0'*(2-i))]['num']
                    contrib.append(dict(scan=n,part=part,base='Empty' if orig=='0' else 'Self',layer=name,count=count,**dict(zip(metrics,changes[i].tolist()))))
    means=S.summaries(contrib,['part','base','layer'],['count','gain','h1','help','harm'])
    dest=J/'reports/77Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,contrib=contrib,means=means,raw=raw)
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
