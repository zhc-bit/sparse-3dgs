"""117A. Fixed endpoints, change only coefficients at readout. Post-fit evaluation only."""
from pathlib import Path
import math,gc,sys,torch,numpy as np
from types import SimpleNamespace as NS
from r52_ms_rays import S,E,M,B,R,D,eng,V,sha,read,J,audit
from r48_depth import Q
P=sha(Path(__file__).resolve());stem='117';OUT=J/('reports/'+stem+'Swap')/P[:12]
def field(n,task,name):
    d=J/f'results/{task}/scan{n}';q=read(d/'sealed.json',read(d.parent/'dev-sealed.json')[str(n)])
    p=d/name;key=q['cells'][name];R.match(p/'verified.json',key);t=R.verify(p)
    return M.fetched(p,t['field']['sha']),key
def run(n,task,tag):
    baseline={'SensorBare':('R54C','Fine'),'SensorBand':('R83A','NativeOnly'),'SensorAll':('R75C','PointMean')}[tag]
    ref,fa=field(n,*baseline);new,fb=field(n,task,tag)
    d=OUT/tag/f'scan{n}';req=dict(n=n,tag=tag,program=P,baseline=fa,candidate=fb)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    for key in ref.geo:
        if key not in ('axis','reference'):assert torch.equal(ref.geo[key],new.geo[key])
    a=ref.geo['axis'];b=new.geo['axis'];assert a.shape==b.shape==(1016064,2)
    assert 'reference' in ref.geo
    ratio=new.geo['reference']/ref.geo['reference']
    assert ratio.min()>1. and torch.isfinite(ratio).all()
    hashes,metrics=audit(n,{'A':baseline})
    bank,_=E.A.E.bank(n);assert len(bank)==25
    # same color for every axis combination within either branch
    rows=[];stage=[];code=torch.arange(6,device=a.device).view(3,1,2)
    for v,kv,e,im,y,s in bank:
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        idx=(y>0).reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        fg=s['fg'][0].reshape(-1).bool()
        c=Q.center(view)
        with M.strict():
            colors=[ref.run(c),new.run(c)]
            for arm in range(256):
                m=arm&63
                axis=torch.where(((1<<code)&m).bool(),b.view(3,-1,2),a.view(3,-1,2)).reshape_as(a).contiguous()
                geo=dict(ref.geo,axis=axis,reference=(new if arm&64 else ref).geo['reference'])
                r=eng.render(Q.uniform(geo,colors[arm>>7]),view)
                if arm in (0,255):
                    key='A' if arm==0 else 'B'
                    if not arm:assert all(V.msha(r[t])==hashes[key][v][t] for t in ('id','alpha','z','rgb'))
                depth=D.states(r,idx);err=(depth-truth).abs()
                rgb=r['rgb'];assert rgb.shape==im.shape and rgb.shape[-1]==3
                mse=(rgb.clamp(0,1)-im).double().square().mean(-1).flatten()
                rec=dict(scan=n,tag=tag,camera=int(v),arm=arm,L200=float(err.clamp_max(200.).mean()),L20=float(err.clamp_max(20.).mean()),
                    miss=float((~depth.isfinite()).double().mean()*100.),h1=float((err<=1.).double().mean()*100.),h5=float((err<=5.).double().mean()*100.),
                    fg=float(-10.*torch.log10(mse[fg].mean())),whole=float(-10.*torch.log10(mse.mean())))
                if arm in (0,255):
                    for reg in ([] if arm else ['whole','fg']):
                        diff=abs(rec[reg]-float(metrics[key][v,reg]['psnr']))
                        assert diff<1.e-4,(reg,diff)
                    if not arm:assert abs(rec['L200']-float(metrics[key][v,'whole']['L200']))<1.e-5
                    stage.append(dict(name=key,camera=int(v),**{t:V.msha(r[t]) for t in ('id','alpha','z','rgb')}))
                if arm>=128:
                    assert all(rec[t]==rows[-128][t] for t in ('L200','miss','h1'))
                rows.append(rec)
        print('SWAP',n,tag,v,len(rows),flush=True)
    assert len(rows)==6400 and len(stage)==50
    R.table(d/'intervention.csv',rows);R.table(d/'endpoints.csv',stage)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('SEALED',n,tag,sha(d/'verified.json'),flush=True)
@torch.no_grad()
def main(part):
    assert __debug__ and part in ['even','odd']
    assert int((J/'logs/115duA.log').read_text().split()[0])+135000000+210000000+120000000+120000000+560000000<=1024000000000
    eng.setup();torch.set_num_threads(2)
    for n in list(S.DEV)[int(part=='odd')::2]:
        for task,tag in [('R115A',t) for t in ('SensorBare','SensorBand','SensorAll')]:
            run(n,task,tag);gc.collect();torch.cuda.empty_cache()
    print('SWAPS_OK',part,flush=True)
if __name__=='__main__':main(sys.argv[1])
