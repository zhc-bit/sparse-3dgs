"""90A. Full field supersampling of held views. Reference valid and depth held at center."""
from pathlib import Path
import math,gc,sys,torch,numpy as np
from types import SimpleNamespace as NS
from r52_ms_rays import S,E,M,B,R,D,eng,V,sha,read,J,audit
from r48_depth import Q
P=sha(Path(__file__).resolve());OUT=J/'reports/90Area'/P[:12]
def field(n,task,name):
    d=J/f'results/{task}/scan{n}';q=read(d/'sealed.json',read(d.parent/'dev-sealed.json')[str(n)])
    p=d/name;key=q['cells'][name];R.match(p/'verified.json',key);t=R.verify(p)
    return M.fetched(p,t['field']['sha']),key
spec=[('R54C','Fine')]+[('R80A',v) for v in ['Conditional','ZeroMiss','Cover']]+[('R83A',v) for v in ['Once','NativeOnly','Balanced']]
def run(n):
    state={};proof={}
    for task,t in spec:
        state[t],proof[t]=field(n,task,t)
        assert torch.equal(state[t].geo['xyz'],state['Fine'].geo['xyz'])
    d=OUT/f'scan{n}';req=dict(n=n,program=P,pins=proof)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    checks,_=audit(n,{t:(task,t) for task,t in spec})
    bank,_=E.A.E.bank(n);assert len(bank)==25
    rows=[];endpoints=[];sweep=[]
    for v,kv,e,im,y,l in bank:
        idx=(y>0).reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        for task,t in spec:
            obj=state[t];view=eng.P.View('score',kv,e,1200,1600,'readout',-1);center=D.render(obj,view)
            h={key:V.msha(center[key]) for key in ('z','rgb','alpha','id')}
            if t in checks:assert all(checks[t][v][key]==h[key] for key in h)
            endpoints.append(dict(camera=int(v),tag=t,**h))
            z=D.states(center,idx);hit=z.isfinite();alpha=center['alpha'].flatten()[idx]
            if t=='Fine':fine=hit.clone()
            lost=fine&~hit
            sr=torch.zeros_like(z,dtype=torch.int32)
            sh=sr.clone();sp=z.new_zeros(z.shape);tot=[]
            for j in range(64):
                dx,dy=((j%8-3.5)/8.,(j//8-3.5)/8.)
                sub=kv.clone() if torch.is_tensor(kv) else np.asarray(kv).copy()
                sub[0,2]-=dx;sub[1,2]-=dy
                cam=eng.P.View('score',sub,e,1200,1600,'readout',-1)
                r=D.render(obj,cam)
                zz=D.states(r,idx);alive=zz.isfinite();err=(zz-truth).abs()
                sr+=alive.int();sh+=(err<=1.).int();sp+=err.clamp_max(200.)
                tot.append(torch.stack((alive.double().mean(),err.clamp_max(200.).mean(),(err<=1.).double().mean())))
            for j,(alive,loss,h1) in enumerate(torch.stack(tot).cpu().tolist()):
                sweep.append(dict(scan=n,camera=v,tag=t,j=j,alive=alive,L200=loss,h1=h1))
            pct=lambda m:float(m.double().mean()*100)
            rows.append(dict(scan=n,camera=v,tag=t,hit=pct(hit),hit64=pct(sr==64),miss64=pct(sr==0),mean=pct(sr)/64,
              fragile=pct((sr!=0)&(sr!=64)),h1=pct((z-truth).abs()<=1.),h164=pct(sh==64),mh=pct(sh)/64,loss=float(sp.mean()/64),
              L200=float((z-truth).abs().clamp_max(200.).mean()),newmiss=pct(lost),persistent=pct(lost&(sr==0)),partial=pct(lost&((sr>0)&(sr<64))),marginal=pct(lost&(alpha>.45))))
        print('AREA',n,v,len(rows),flush=True)
    assert len(rows)==175 and len(sweep)==11200
    R.table(d/'rays.csv',rows);R.table(d/'endpoints.csv',endpoints);R.table(d/'grid.csv',sweep)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('SEALED',n,sha(d/'verified.json'),flush=True)
def summary():
    raw=[];proof={}
    for n in S.DEV:
        d=OUT/f'scan{n}';R.verify(d);proof[str(n)]=sha(d/'verified.json')
        raw+=S.A.table(d/'rays.csv')
    names=list(raw[0])[3:]
    detail=S.summaries(raw,['scan','tag'],names);means=S.summaries(detail,['tag'],names)
    dest=OUT/'summary';tables=dict(means=means,detail=detail)
    for key,t in tables.items():S.compact(dest/'short',key,list(t[0]),t,7)
    S.record(dest,dict(proof=proof,program=P),tables)
@torch.no_grad()
def main(part):
    if part=='summary':return summary()
    assert __debug__ and part in ['even','odd']
    assert int((J/'logs/87duA.log').read_text().split()[0])+360000000+90000000+560000000<=1024000000000
    eng.setup();torch.set_num_threads(2)
    for n in list(S.DEV)[int(part=='odd')::2]:
        run(n);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main(sys.argv[1])
