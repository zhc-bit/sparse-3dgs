"""Source scoring after sealed optical-support controls."""
from pathlib import Path
import gc,numpy as np,torch
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load,parent
P=sha(Path(__file__).resolve());ROOT=J/'results/R81A'
def one(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    a=load(path/'baseline.npz');z=T(a['z']);pool=T(a['free']).bool();seen=y>0.
    e0=(z.double()-y).abs().clamp_max(20.);rows=[]
    steps=S.A.table(path/'detail.csv');assert len(steps)==32
    l0=(z.double()-y).abs().clamp_max(200.)
    for draw in range(32):
        data=load(path/f'grid{draw}.npz')
        for item in [t for t in steps if int(t['draw'])==draw]:
            label=item['tag'];value=a['z'].copy()
            value.flat[np.cumsum(data[label+'Id'])]=data[label+'Val']
            assert k.rawsha(value)==item['hash']
            if label in ('B000','B511'):
                orig=a['z'] if label=='B511' else a['fine']
                frac=float(np.mean(orig!=value))
                assert frac<.005
                print('MATCH',n,label,frac)
            depth=T(value);e1=(depth.double()-y).abs().clamp_max(20.)
            l1=(depth.double()-y).abs().clamp_max(200.)
            regions=[('all',seen),('free',pool),('old',~pool)]+[('cam'+str(i),(torch.arange(3,device=y.device)==i)[:,None,None]) for i in range(3)]
            for part,mask in regions:
                m=mask&seen;avg=lambda x:float(torch.where(m,x.double(),0.).sum()/m.sum())
                rows.append(dict(scan=n,tag=label,part=part,draw=draw,events=int(item['num']),base=avg(e0),
                      delta=avg(l0-l1),gain=avg(e0-e1),h1=100*(avg(e1<=1.)-avg(e0<=1.)),help=100*avg(e1<e0),
                      harm=100*avg(e1>e0),changed=100*avg(depth!=z),miss=100*(avg(depth<=0.)-avg(z<=0.))))
    print('EVALUATED',n,len(rows),r['mismatch'],flush=True)
    return rows,dict(verified=v,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];lock={}
    for n in S.DEV:
        r,p=one(n);raw+=r;lock[str(n)]=p;gc.collect();torch.cuda.empty_cache()
    keys=['tag','part'];fields=['delta','events','base','gain','h1','help','harm','changed','miss']
    detail=S.summaries(raw,['scan']+keys,fields)
    avg=S.summaries(detail,keys,fields)
    from itertools import permutations
    contrib=[];parts=['all','free','old','cam0','cam1','cam2']
    for n in S.DEV:
        scales=read(ROOT/f'scan{n}/scales.json')['scale']
        for part in parts:
            mt=['gain','delta','h1','miss']
            u={int(t['tag'][1:]):np.array([t[q] for q in mt]) for t in raw if t['scan']==n and t['part']==part}
            for typ,blocks in [('camera',[7,56,448]),('scale',[73,146,292]),('cell',[1<<i for i in range(9)])]:
                phi=np.zeros((len(blocks),len(mt)))
                if typ!='cell':
                    for perm in permutations(range(3)):
                        b=0
                        for i in perm:
                            c=b|blocks[i];phi[i]+=(u[c]-u[b])/6.;b=c
                    assert np.max(np.abs(phi.sum(0)-(u[511]-u[0])))<1.e-7
                for i,b in enumerate(blocks):
                    start=u[b]-u[0];last=u[511]-u[511-b]
                    if typ=='cell':phi[i]=(start+last)*.5
                    fac='C'+str(i) if typ=='camera' else 'S'+str(scales[i]) if typ=='scale' else 'C'+str(i//3)+'S'+str(scales[i%3])
                    contrib.append(dict(scan=n,part=part,kind=typ,factor=fac,first=start[0],last=last[0],**dict(zip(mt,phi[i].tolist()))))
    means=S.summaries(contrib,['part','kind','factor'],['first','last']+mt)
    dest=J/'reports/81Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,means=means,contrib=contrib)
    for key,x in payload.items():S.compact(dest/'short',key,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=lock),payload)
if __name__=='__main__':main()
