"""112A. Report all factor permutations and additive transition terms without selecting a new field."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R112A'
def scene(n):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);r=R.verify(path)
    assert r['request']['program']=='ccb5efdb99ae03c1ce8f25da9cda716ab143fd73fb6b1641d56c920554a44038'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]
    v0=v;rows=[];trans=[]
    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    labels=['Center','Projection','Extinction','Total']
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash'] and max(float(row['A']),float(row['B']))<.005
        z=T(a['hit']).double();ids=T(a['owner'],torch.int64)
        assert z.shape==(8,len(idx)) and ids.shape==(2,len(idx)) and torch.equal(ids<0,z[[0,7]]==0)
        rr=(z-y).abs()
        score=torch.stack([-rr.clamp_max(20.),100.*(rr<=1.).double(),-rr.clamp_max(200.)],2)
        pieces=[]
        for bit in (1,2,4):
            d=torch.zeros_like(score[0])
            for mask in range(8):
                if not mask&bit:
                    wgt=2. if mask in (0,7-bit) else 1.
                    d+=(score[mask+bit]-score[mask])*(wgt/6.)
            pieces.append(d)
        end=score[7]-score[0];assert float((sum(pieces)-end).abs().max())<1.e-9
        h,j=ids;valid=(h>=0)&(j>=0)
        stay=valid&(h==j)
        own=(h//338688)==(j//338688)
        diff=z[7]-z[0]
        modes=dict(Same=stay,Within=valid&~stay&own,Between=valid&~own,Miss=~valid)
        jump=dict(Early=valid&(diff< -2.5),Late=valid&(diff>2.5),Near=valid&(diff.abs()<=2.5),Miss=~valid)
        own0=h//338688==idx//338688;own1=j//338688==idx//338688
        dirs=dict(Self=valid&own0&own1,In=valid&~own0&own1,Out=valid&own0&~own1,Other=valid&~own0&~own1,Miss=~valid)
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            for name,d in zip(labels,pieces+[end]):
                x,v,q=d[mask].mean(0).tolist()
                rows.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,term=name,g20=x,h1=v,g200=q))
            for family,parts in [('Identity',modes),('Depth',jump),('Origin',dirs)]:
                assert torch.stack(list(parts.values())).long().sum(0).eq(1).all()
                for group,sel in parts.items():
                    x,v,q=(end*sel[:,None])[mask].mean(0).tolist()
                    trans.append(dict(scan=n,amp=tag[0],order=tag[1:],part=part,family=family,group=group,
                        pct=float(sel[mask].double().mean()*100.),g20=x,h1=v,g200=q))
    return rows,trans,dict(path=v0,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];tr=[];proof={}
    for n in S.DEV:
        rows,move,v=scene(n);raw+=rows;tr+=move;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    assert len(raw)==576 and len(tr)==1872
    keys=['amp','part','term'];metrics=['g20','h1','g200']
    detail=S.summaries(raw,['scan']+keys,metrics);avg=S.summaries(detail,keys,metrics)
    keys=['amp','part','family','group'];mt=['pct']+metrics
    byscene=S.summaries(tr,['scan']+keys,mt);transition=S.summaries(byscene,keys,mt)
    for row in avg:
        if row['term']!='Total':continue
        for family in ['Identity','Depth','Origin']:
            v=[a for a in transition if a['amp']==row['amp'] and a['part']==row['part'] and a['family']==family]
            assert abs(sum(x['pct'] for x in v)-100.)<1.e-8
            for k0 in metrics:assert abs(sum(x[k0] for x in v)-row[k0])<1.e-8
    dest=J/'reports/112Tests'/P[:12]/'summary'
    payload=dict(avg=avg,detail=detail,raw=raw,byorder=tr,byscene=byscene,transition=transition)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
