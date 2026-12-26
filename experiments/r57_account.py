"""Postseal R57. Audit direct evidence, solver redistribution and surface depth.
All ablations use the U70 reference. Conditional and all-valid denominators separate.
"""
from pathlib import Path
import sys,gc,torch,numpy as np
import r57_obstacle as O,r57_reverse as D,r57_witness as W
import r52_ms_rays as Y
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
P=sha(Path(__file__).resolve());OUT=J/'reports/57Audit'/P[:12]
SPEC={'R57A':O,'R57B':W,'R57C':D}
def block(n,p,req):
    if (p/'verified.json').is_file():R.verify(p,req);return
    R.put(p/'request.json',req)
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    b=load(src/'stereo-U70/measurement.npz')
    old=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    R.match(src/'U70/verified.json',old['cells']['U70']);R.verify(src/'U70')
    base=T(u['z'])*1000.;m=T(b['valid']).bool();d=T(b['d'])
    med0=T(load(src/'U70/median.npz')['z'])*1000.;z0=T(v['z'])*1000.
    se={};med={};lock={};pair=[]
    for name,mod in SPEC.items():
        a=J/'results'/name/f'scan{n}'
        proof=read(a/'sealed.json',req['seals'][name])
        assert proof['request']['front']==h
        for t in mod.TAGS:
            file=t+'-state.npz';se[t]=load(R.match(a/file,proof['tables'][file]))
            R.match(a/t/'verified.json',proof['cells'][t]);r=R.verify(a/t)
            assert B.sig(se[t])==r['request']['data'];lock[t]=proof['cells'][t]
            med[t]=T(load(a/t/'median.npz')['z'])*1000.
    # Regenerate all measurement inputs from photos only. Verify full endpoints.
    K,_,imgs,_=trip
    ww,ev=W.evidence(n,w,T(K),T(np.stack(imgs))/255.,T(u['z']),b)
    rr,diag=D.columns(n,trip,w,u,b)
    for r in diag:
        a={k:v for k,v in r.items() if type(v) in (float,int)}
        for t in D.TAGS[:3]:
            for key,x in r[t].items():a[t+'_'+key]=x
        pair.append(dict(scan=n,**a))
    R.table(p/'pair.csv',pair)
    data={**ww,**rr}
    replay,_=D.refine(n,w,u,b,data)
    for t,(a,_) in replay.items():assert B.sig(a)==B.sig(se[t]),t
    assert B.sig(se['WriteS'])==B.sig(dict(v,z=se['Witness']['z']))
    data['WriteS']=ww['Witness']
    lower,upper,recs,counts=O.bounds(O.frames(w),T(v['z']).double()*1000.,T(v['target']).double(),T(v['mask']).bool())
    R.put(p/'source_checks.json',dict(locks=lock,counts=counts,columns=ev['counts']))
    target=T(X.profiles(n,w)[0],torch.float64)
    hit=(target>0.);N=int(hit.sum());lab=Y.labels(n,w)
    def error(z):return (z.double()-target).abs().clamp_max(20.)
    def diff(y,x):return (y<=1.).double()-(x<=1.).double()
    e0=error(base+d*m);a0=error(z0);b0=error(med0)
    rows=[];points=[]
    for t,a in se.items():
        zz=T(a['z'])*1000.;cover=T(a['mask']).bool()
        raw0=base
        var=data.get(t,dict(cycle=d,cycle_valid=m))
        q=var['cycle_valid'];new=var['cycle']
        extra=q&~m;lost=m&~q;changed=q&m&((d-new).abs()>1.e-5)
        region=dict(all=hit,weak=lab['weak'],edge=lab['edge'],trusted=lab['reliable'])
        if t in O.TAGS:
            region.update(front=lower>0,back=upper<0,clear=(lower==0)&(upper==0),prop=(lower==0)&(upper==0)&((zz-z0).abs()>.0001))
        else:
            region.update(added=extra,dropped=lost,changed=changed,same=m&q&~changed,empty=~m&~q)
        raw=error(base+new*q);s=error(zz);g=error(med[t])
        points.append(dict(scan=n,tag=t,old=int(m.sum()),read=int(q.sum()),add=int(extra.sum()),lost=int(lost.sum()),changed=int(changed.sum()),
                           tadded=int((cover&~T(v['mask']).bool()).sum()),tlost=int((~cover&T(v['mask']).bool()).sum())))
        for part,regionmask in region.items():
            mask=regionmask&hit;cnt=int(mask.sum())
            if not cnt:continue
            avg=lambda z:float(z[mask].double().mean())
            pct=lambda z:100.*avg(z)
            rel=cnt/N
            row=dict(scan=n,part=part,tag=t,count=cnt,rate=rel,orig=avg(e0),new=avg(raw),
                read=rel*avg(e0-raw),solve=rel*avg(a0-s),median=rel*avg(b0-g),
                read1=pct(diff(raw,e0)),solve1=pct(diff(s,a0)),median1=pct(diff(g,b0)),
                old1=pct(e0<=1.),new1=pct(raw<=1.),old5=pct(e0<=5.),new5=pct(raw<=5.),
                initial=avg(a0),solved=avg(s),step=avg((zz-z0).abs()),origfront=pct((z0-target)<-1.),
                origback=pct((z0-target)>1.),save=pct((a0>1.)&(s<=1.)),hurt=pct((a0<=1.)&(s>1.)))
            rows.append(row)
    R.table(p/'events.csv',rows);R.table(p/'input.csv',points)
    R.seal(p,req,B.allfiles(p));R.verify(p,req);print('AUDIT',n,len(rows),flush=True)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    seals={};paths={};signs={}
    for r,m in SPEC.items():
        root=J/'results'/r
        d=read(root/'dev.json');assert d['program']==m.P and d['base']==PIN and d['tags']==m.TAGS and d['scenes']==list(S.DEV)
        f=root/'dev-sealed.json';signs[r]=sha(f);seals[r]=read(f)
    rows=[];points=[];pairs=[];allrows={}
    for n in S.DEV:
        p=OUT/f'scan{n}';req=dict(code=P,scan=n,base=PIN,reader=Y.PROG,seals={r:d[str(n)] for r,d in seals.items()})
        block(n,p,req);paths[str(n)]=sha(p/'verified.json')
        for tag,dst in [('events',rows),('input',points),('pair',pairs)]:dst+=S.A.table(p/(tag+'.csv'))
        gc.collect();torch.cuda.empty_cache()
    avg=S.summaries(rows,['tag','part'],[k for k in rows[0] if k not in ('scan','part','tag')])
    totals=[]
    for t in dict.fromkeys(r['tag'] for r in points):
        chosen=[r for r in points if r['tag']==t];assert len(chosen)==4
        totals.append(dict(tag=t,**{k:sum(int(r[k]) for r in chosen) for k in chosen[0] if k not in ('scan','tag')}))
    summary={k:sum(float(r[k]) for r in pairs) for k in pairs[0] if k not in ('scan','i','j')}
    d=OUT/'summary'
    for name,fields in [('contrib','tag part rate read solve median'),('hits','tag part solve1 median1 save hurt'),('point','tag part orig new old1 new1 old5 new5'),('occ','tag part initial solved origfront origback step')]:
        S.compact(d/'short',name,fields.split(),avg,7)
    S.compact(d/'short','counts',list(totals[0]),totals,0)
    S.record(d,dict(code=P,seals=signs,source=paths,metric='U70 reference. Global capped L20 contribution averaged equally over scenes. Conditional hit rates on same valid subset. Raw when absent is U70 pre-solve.'),
             dict(by=rows,avg=avg,counts=points,pairs=pairs,totals=totals,sumpair=[summary]))
    print('PAIR',summary)
if __name__=='__main__':main()
