"""86A. Fixed endpoints, change only coefficients at readout. Post-fit evaluation only."""
from pathlib import Path
import math,gc,sys,torch,numpy as np
from types import SimpleNamespace as NS
from r52_ms_rays import S,E,M,B,R,D,eng,V,sha,read,J,audit
from r48_depth import Q
P=sha(Path(__file__).resolve());OUT=J/'reports/86Swap'/P[:12]
def field(n,task,name):
    d=J/f'results/{task}/scan{n}';q=read(d/'sealed.json',read(d.parent/'dev-sealed.json')[str(n)])
    p=d/name;key=q['cells'][name];R.match(p/'verified.json',key);t=R.verify(p)
    return M.fetched(p,t['field']['sha']),key
def run(n,task,tag):
    ref,fa=field(n,'R54C','Fine');new,fb=field(n,task,tag)
    d=OUT/tag/f'scan{n}';req=dict(n=n,tag=tag,program=P,baseline=fa,candidate=fb)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    for key in ref.geo:
        if key!='axis':assert torch.equal(ref.geo[key],new.geo[key])
    a=ref.geo['axis'];b=new.geo['axis'];assert a.shape==b.shape==(1016064,2)
    hashes,metrics=audit(n,{'A':('R54C','Fine'),'B':(task,tag)})
    bank,_=E.A.E.bank(n);assert len(bank)==25
    # same color for every axis combination within either branch
    rows=[];stage=[]
    f=J/f'results/R79A/scan{n}';R.match(f/'verified.json',read(f.parent/['even.json','odd.json'][list(S.DEV).index(n)%2])[str(n)])
    R.verify(f)
    with np.load(f/'baseline.npz') as q:
        free=torch.from_numpy(q['free']).to(a.device).bool().flatten();p=torch.from_numpy(q['mass']).to(a.device).flatten()
    zone=free.long()+(free&(p>.5)).long()
    code=zone[:,None]*2+(b<a).long()
    assert code.shape==a.shape
    R.table(d/'split.csv',[dict(endpoint=i,key=j,total=int((code[:,i]==j).sum()),l1=float((a[:,i]-b[:,i]).abs()[code[:,i]==j].double().sum())) for i in range(2) for j in range(6)])
    unit=1<<code
    for v,kv,e,im,y,s in bank:
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        idx=(y>0).reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        fg=s['fg'][0].reshape(-1).bool()
        c=Q.center(view)
        with M.strict():
            colors=[ref.run(c),new.run(c)]
            for arm in range(128):
                m=arm&63
                axis=torch.where((unit&m).bool(),b,a).reshape_as(a).contiguous()
                geo=dict(ref.geo,axis=axis)
                r=eng.render(Q.uniform(geo,colors[arm>>6]),view)
                if arm in (0,127):
                    key='A' if arm==0 else 'B'
                    assert all(V.msha(r[t])==hashes[key][v][t] for t in ('id','alpha','z','rgb'))
                depth=D.states(r,idx);err=(depth-truth).abs()
                rgb=r['rgb'];assert rgb.shape==im.shape and rgb.shape[-1]==3
                mse=(rgb.clamp(0,1)-im).double().square().mean(-1).flatten()
                rec=dict(scan=n,tag=tag,camera=int(v),arm=arm,L200=float(err.clamp_max(200.).mean()),L20=float(err.clamp_max(20.).mean()),
                    miss=float((~depth.isfinite()).double().mean()*100.),h1=float((err<=1.).double().mean()*100.),h5=float((err<=5.).double().mean()*100.),
                    fg=float(-10.*torch.log10(mse[fg].mean())),whole=float(-10.*torch.log10(mse.mean())))
                if arm in (0,127):
                    for reg in ['whole','fg']:
                        diff=abs(rec[reg]-float(metrics[key][v,reg]['psnr']))
                        assert diff<1.e-4,(reg,diff)
                    assert abs(rec['L200']-float(metrics[key][v,'whole']['L200']))<1.e-5
                    stage.append(dict(name=key,camera=v,rgb=V.msha(rgb),z=V.msha(r['z'])))
                if arm>=64:
                    assert all(rec[t]==rows[-64][t] for t in ('L200','miss','h1'))
                rows.append(rec)
        print('SWAP',n,tag,v,len(rows),flush=True)
    assert len(rows)==3200 and len(stage)==50
    R.table(d/'intervention.csv',rows);R.table(d/'endpoints.csv',stage)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('SEALED',n,tag,sha(d/'verified.json'),flush=True)
@torch.no_grad()
def main(part):
    assert __debug__ and part in ['even','odd']
    assert int((J/'logs/83limitA.log').read_text().split()[0])+1940000000+44000000+560000000<=1024000000000
    eng.setup();torch.set_num_threads(2)
    for n in list(S.DEV)[int(part=='odd')::2]:
        for task,tag in [('R75C','PointMean'),('R76A','Loose')]:
            run(n,task,tag);gc.collect();torch.cuda.empty_cache()
    print('SWAPS_OK',part,flush=True)
if __name__=='__main__':main(sys.argv[1])
