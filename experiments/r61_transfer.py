"""60C onward. Decompose L200 and photometric MSE after sealed fits. Keep all pixels.
Each whole-view total must reproduce the original held camera measurement.
"""
import gc,sys,torch,math
from pathlib import Path
import r52_ms_rays as Y
from r52_ms_rays import S,R,J,k,eng,E,M,V,sha,read,X,B,D
P=sha(Path(__file__).resolve())
def pairscan(n,d,req,pack,src):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    h,m=Y.audit(n,src)
    fields={a:M.fetched(b[n][1],b[n][0]['model']) for a,b in pack.items()}
    bank,_=E.A.E.bank(n);assert len(bank)==25
    rows=[];audit=[]
    for v,kv,e,im,y,meta in bank:
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        truth=y.flatten().double();idx=torch.where(truth>0)[0]
        for t,field in fields.items():
            rr=D.render(field,view)
            checks={a:V.msha(rr[a]) for a in ('id','z','rgb','alpha')}
            assert all(checks[key]==h[t][v][key] for key in checks)
            a=rr['alpha'].flatten().double()
            err=(rr['rgb'].clamp(0.,1.)-im).square().mean(-1).flatten().double()
            residual=D.states(rr,idx)-truth[idx];l=residual.abs().clamp_max(200)
            q=m[t][v,'whole']
            assert len(idx)==int(q['n']) and len(err)==int(q['pixels'])
            errm=float(err.mean());ps=-10.*math.log10(errm)
            assert abs(float(l.mean())-float(q['L200']))<1.e-6
            assert abs(ps-float(q['psnr']))<1.e-6
            audit.append(dict(scan=n,view=v,tag=t,**checks,l=float(l.mean()),psnr=ps))
            if t=='Fine':
                base=(residual,l,a,err,ps)
                continue
            old,b,aa,ee,pp=base
            common=(old.isfinite()&residual.isfinite())
            drop=old.isfinite()&~residual.isfinite();add=~old.isfinite()&residual.isfinite()
            early=common&(residual< -5.);late=common&(residual>5.)
            near=common&~(early|late)
            inc=l-b
            loss=lambda q0:float((q0*inc).mean())
            stats=dict(miss=loss(drop),recover=loss(add),front=loss(early),back=loss(late),close=loss(near))
            total=float(inc.mean());assert abs(sum(stats.values())-total)<1.e-7
            rate=lambda m0:100.*float(m0.double().mean())
            dm=(err-ee)*1.e6
            # Optical partition on ALL pixels. Dense means originally over .95 in opacity.
            sets=[(aa>=.5)&(a<.5),(aa<.5)&(a>=.5),(aa<.5)&(a<.5),
                  (aa>=.5)&(a>=.5)&(aa<.95),(aa>=.95)&(a>=.5)]
            tab=dict(zip(['disappear','appear','both_miss','partial','dense'],[float((s*dm).mean()) for s in sets]))
            assert abs(sum(tab.values())-float(dm.mean()))<1.e-6
            rows.append(dict(scan=n,tag=t,view=v,L200=total,**stats,newMiss=rate(drop),newCover=rate(add),
                  worse=loss(common&(inc>0)),better=loss(common&(inc<0)),psnr=ps-pp,mse=float(dm.mean()),
                  **tab,alpha=float((a-aa).mean()),toMiss=rate(sets[0]),toCover=rate(sets[1]),
                  m1=rate(residual.abs()<=1)-rate(old.abs()<=1),m5=rate(residual.abs()<=5)-rate(old.abs()<=5)))
        if len(audit)%(len(pack)*5)==0:print('RAYS',n,len(audit),flush=True)
    assert len(audit)==25*len(pack)
    R.table(d/'change.csv',rows);R.table(d/'audit.csv',audit)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def main(phase):
    assert __debug__ and phase.startswith('R') and phase.isalnum()
    eng.setup();k.precise();torch.set_num_threads(2)
    tags=read(J/'results'/phase/'dev.json')['tags']
    assert all(t.isalnum() and t not in ('Fine','High') for t in tags)
    plans=[('R54C',{'Fine':'Fine'}),('R60B',{'High':'High'}),(phase,{t:t for t in tags})]
    pin,pack,src=Y.Y.extract(plans,'dev')
    assert list(pack)[0]=='Fine'
    out=J/'reports/61Transfer'/P[:12]/phase
    locks={};rows=[]
    receipts=[sha(J/f'results/{t}-score/dev/both.csv') for t,_ in plans]
    for n in S.DEV:
        d=out/f'scan{n}';pairscan(n,d,dict(code=P,pin=pin,scores=receipts,phase=phase,scan=n),pack,src)
        rows+=S.A.table(d/'change.csv');locks[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['tag'],[key for key in rows[0] if key not in ('view','tag','scan')])
    dest=out/'summary'
    for k0,fields in [('geom','L200 miss recover front back close newMiss newCover m1 m5'),
                      ('rgb','psnr mse disappear appear both_miss partial dense alpha toMiss toCover')]:
        S.compact(dest/'short',k0,['tag']+fields.split(),avg,7)
    S.record(dest,dict(locks=locks,code=P,group=phase,base='Fine',unit='L200 mm, mse times 1e6, rates percent, deltas candidate minus Fine'),dict(avg=avg,series=rows))
if __name__=='__main__':main(sys.argv[1])
