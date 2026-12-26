"""R56B postseal fixed source reference replay with an algebraic check of
the propagation terms. No selection from six or held-out data.
"""
import sys,torch,gc
from pathlib import Path
import r52_ms_rays as Y,r56_parts as H
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
from r52_ms_rays import S,X,eng
P=sha(Path(__file__).resolve());ROOT=J/'results/R56B';OUT=J/'reports/56Relative'/P[:12]
def analyze(n,p,req):
    if (p/'verified.json').exists():R.verify(p,req);return
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    a,state,obs=H.origin(n,src);z,steps,info,l=H.parts(w,a,obs,state)
    r=ROOT/f'scan{n}';proof=read(r/'sealed.json',req['seal'])
    assert proof['request']['front']==h
    hashes={};zs={}
    for tag,dx in steps.items():
        file=tag+'-state.npz'
        data=load(R.match(r/file,proof['tables'][file]))
        assert torch.equal(H.render(z,dx),T(data['z']))
        assert B.sig(data)==B.sig(dict(state,z=data['z']))
        R.match(r/tag/'verified.json',proof['cells'][tag]);R.verify(r/tag)
        hashes[tag]=B.sig(data);zs[tag]=T(data['z']).double()*1000.
    R.put(p/'match.json',hashes)
    truth=T(X.profiles(n,w)[0],torch.float64);lab=Y.labels(n,w);valid=truth>0.
    parts=dict(all=valid,trusted=lab['reliable'],weak=lab['weak'],weak0=lab['weak']&~l['m'],read=l['m'],empty=~l['m'],
        edge=lab['edge'],smooth=lab['smooth'],trusted0=lab['reliable']&~l['m'],lost=l['h']<.5)
    zs['Original']=T(state['z']).double()*1000.;zs['D7']=T(w['center']).double()*1000.
    mae={t:(vv-truth).abs().clamp_max(20.) for t,vv in zs.items()}
    rows=[]
    for i in range(3):
        for key,g in parts.items():
            mask=g[i]&valid[i];count=int(mask.sum())
            if not count:continue
            mean=lambda x:float(x[i][mask].double().mean())
            gain=lambda tag:mean(mae['Bare']-mae[tag])
            d1=lambda tag:100.*mean((mae[tag]<=1.).double()-(mae['Bare']<=1.).double())
            d5=lambda tag:100.*mean((mae[tag]<=5.).double()-(mae['Bare']<=5.).double())
            N=gain('Mass');D=gain('Shape');both=gain('Exact')
            row=dict(scan=n,source=i,part=key,count=count,rate=count/int(valid[i].sum()),response=mean(l['h']),
                p=mean(l['p'].abs()),mass=mean(l['N'].abs()),shape=mean(l['D'].abs()),residual=mean((l['N']+l['D']).abs()),
                N=N,D=D,joint=both,interaction=both-N-D,absolute=(N+both-D)*.5,relative=(D+both-N)*.5,
                dn=d1('Mass'),dd=d1('Shape'),dj=d1('Exact'),f5n=d5('Mass'),f5d=d5('Shape'),f5j=d5('Exact'),
                base=mean(mae['Bare']),original=mean(mae['Original']),D7=mean(mae['D7']),numerical=mean(mae['Original']-mae['Exact']))
            rows.append(row)
    R.table(p/'sources.csv',rows);R.seal(p,req,B.allfiles(p));R.verify(p,req)
    print('REGIONS',n,len(rows),flush=True)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    spec=read(ROOT/'dev.json')
    assert spec['program']==H.P and spec['base']==PIN and spec['scenes']==list(S.DEV)
    root=read(ROOT/'dev-sealed.json');rows=[];locks={}
    for n in S.DEV:
        p=OUT/f'scan{n}';req=dict(code=P,scan=n,parent=H.P,seal=root[str(n)],base=PIN,ray=Y.PROG)
        analyze(n,p,req);locks[str(n)]=sha(p/'verified.json');rows+=S.A.table(p/'sources.csv')
        gc.collect();torch.cuda.empty_cache()
    keys=[t for t in rows[0] if t not in ('scan','source','part')]
    by=S.summaries(rows,['scan','part'],keys)
    avg=S.summaries(by,['part'],keys);d=OUT/'summary'
    for tag,fields in [('units','part rate response p mass shape residual base original D7'),('term','part N D joint interaction absolute relative numerical'),('hits','part dn dd dj f5n f5d f5j')]:
        S.compact(d/'short',tag,fields.split(),avg,7)
    S.record(d,dict(code=P,source=locks,seal=sha(ROOT/'dev-sealed.json'),metric='all differences from Bare. Gain is lower source L20. Equal camera within scene and then equal scene.'),dict(by=by,avg=avg))
if __name__=='__main__':main()
