"""119A. Shapley decomposition of three training interventions and one query."""
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,load
import numpy as np,math,torch,gc
from pathlib import Path
P=sha(Path(__file__).resolve());ROOT=J/'results/R119A'
def scene(n,checks):
    path=ROOT/f'scan{n}';v=read(ROOT/(['even.json','odd.json'][list(A.DEV).index(n)%2]))[str(n)]
    R.match(path/'verified.json',v);v0=v;r=R.verify(path)
    assert r['request']['program']=='4430a256db9d723cf85f64b291bbb74ec089aa6165e0a99e77f10ba4021f1129'
    trip,w,h=B.inputs(n);y,_,_,pins=X.profiles(n,w);y=T(y,torch.float64)
    src=A.ROOT/f'scan{n}'
    reg=load(R.match(src/'regions.npz',read(src/'sealed.json')['tables']['regions.npz']))
    idx=T(load(path/'index.npz')['id'],torch.int64).flatten();assert len(idx)==31752 and int(idx.unique().numel())==31752
    y=y.flatten()[idx];seen=y>0.
    weak=T(reg['weak']).bool().flatten()[idx];rel=T(reg['reliable']).bool().flatten()[idx]

    trace=S.A.table(path/'detail.csv');assert len(trace)==12
    control=J/f'results/R118A/scan{n}'
    check=R.verify(control)
    assert check['request']['program']=='b7cdeec14e59a286a7fee1dff1d806a4bb775fc19dfd7a6e79839a5f867135b1'
    assert np.array_equal(load(control/'index.npz')['id'],k.arr(idx))
    rows=[]
    for row in trace:
        tag=row['tag'];a=load(path/(tag+'.npz'))
        assert k.rawsha(a['hit'])==row['hash']
        z=T(a['hit']).double().view(2,16,-1);assert z.shape==(2,16,len(y))
        anchors=T(load(control/(tag+'.npz'))['hit']).double().view(2,10,-1)[:,:4]
        different=(z[:,[0,1,14,15]]!=anchors).double().mean(-1)
        checks.append(dict(scan=n,tag=tag,peak=float(different.max()),avg=float(different.mean())))
        assert checks[-1]['peak']<.005,checks[-1]
        for part,mask in [('all',seen),('weak',seen&weak),('reliable',seen&rel)]:
            for val,g in zip(z,['Base','Fine']):
                v=val[:,mask];e=(v-y[mask]).abs()
                score=torch.stack([-e.clamp_max(20.).mean(-1),100.*(e<=1.).double().mean(-1),-e.clamp_max(200.).mean(-1),100.*(v>0.).double().mean(-1)],-1)
                def diff(i,j):return score[i]-score[j]
                pieces={}
                for bit,name in enumerate(['Read','Self','Other','Side']):
                    maskbit=1<<bit
                    pieces[name]=sum(diff(a+maskbit,a)/(4*math.comb(3,bin(a).count('1'))) for a in range(16) if not a&maskbit)
                assert float((sum(pieces.values())-diff(15,0)).abs().max())<1.e-8
                pieces.update(Total=diff(15,0),SelfOnly=diff(2,0),OtherOnly=diff(4,0),SideOnly=diff(8,0),WorkOnly=diff(6,0),NoSide=diff(7,0))
                for name,d in pieces.items():
                    x,y0,q,c=d.tolist()
                    rows.append(dict(scan=n,amp=tag[0],setting=g,order=tag[1:],part=part,test=name,g20=x,h1=y0,g200=q,cover=c))
    return rows,dict(path=v0,ref=pins)
@torch.no_grad()
def main():
    assert __debug__ and all((ROOT/t).is_file() for t in ['even.json','odd.json'])
    eng.setup();k.precise();torch.set_num_threads(2);raw=[];proof={};checks=[]
    for n in S.DEV:
        a,v=scene(n,checks);raw+=a;proof[str(n)]=v;gc.collect();torch.cuda.empty_cache()
    keys=['amp','setting','part','test'];mt=['g20','h1','g200','cover']
    detail=S.summaries(raw,['scan']+keys,mt);avg=S.summaries(detail,keys,mt)
    assert len(raw)==2880 and len(detail)==480 and len(avg)==120
    for row in avg:
        m=[q['g20'] for q in detail if all(row[k]==q[k] for k in keys)];assert len(m)==4
        row.update(wins=sum(int(x>0.) for x in m),loo=(sum(m)-max(m))/3.)
    assert len(checks)==48
    print('ANCHOR_MAX',max(row['peak'] for row in checks),flush=True)
    dest=J/'reports/119Tests'/P[:12]/'summary';payload=dict(avg=avg,detail=detail,raw=raw,checks=checks)
    for name,x in payload.items():S.compact(dest/'short',name,list(x[0]),x,7)
    S.record(dest,dict(code=P,pins=proof),payload)
if __name__=='__main__':main()
