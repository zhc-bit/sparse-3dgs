"""Predeclared paired reports for R52. Every ratio is a ratio of scene means.
No view, repeat, or source point is treated as another independent scene.
"""
from r52_seal import *
import r52_paired as T
from statistics import mean,median
import numpy as np
DIR=PAPER/'analysis'
PROG=sha(Path(__file__))
def verified(s):
    p=PAPER/s
    assert R.verify(p)['request']['gate']==gate()[1]
    return read(p/'all.json')
def finish(name,data,inputs):
    d=DIR/name
    spec=dict(gate=gate()[1],reader=PROG,stats=sha(Path(T.__file__)),inputs=inputs,seed=520023,draws=10000)
    files=[]
    for label,rows in data.items():
        f=d/(label+'.csv');R.table(f,rows);files.append(f)
    p=d/'values.json';R.put(p,data);files.append(p)
    R.seal(d,spec,files);R.verify(d)
    print('ANALYSIS52',name,sha(d/'verified.json'),flush=True)
def comparison(rows,x,y,ns,cols,den,sub,unit,ratios=()):
    vals=[]
    for c in cols:
        a=[rows[x,n][c] for n in ns];b=[rows[y,n][c] for n in ns]
        v=T.dist(list(ns),a,b,1 if c in den else -1,c in ratios)
        vals.append(dict(group=sub,metric=c,unit=unit.get(c,'native'),x=x,y=y,**v))
    return vals
def timing():
    raw=PAPER/'timing/full';p=J/'results/52/cost/resident'
    R.verify(raw);R.verify(p)
    times=read(raw/'timing.json')
    assert len(times)==66
    allrows={(r['method'],r['scan'],r['repeat']):r for r in times}
    resident=read(p/'values.json');assert len(resident)==24
    fields=[];kc=[];rates=[];loaders=[];summary=[]
    for method in Z.METHODS:
        ns=ALL if method.startswith('K5') else L.COMPARE
        for n in ns:
            q=allrows[method,n,1];rows=[allrows[method,n,r] for r in ((1,2,3) if method=='K5' else (1,))]
            c=dict(scan=n,tag=method,model=q['model'],count=q['count'],bytes=q['model_bytes'],mesh_bytes=q['mesh_bytes'],
                   peak_mib=q['peak_mib'],seconds=q['seconds'],field=q['field'],native=q.get('native_s',q['seconds']))
            if method.startswith('K5'):
                for k in ['runtime','weights','load_native','depth_flow','position','measure','remeasure','graph','extinction','geometry_checks','appearance_input','colour','field_verify','field','common','receipts']:
                    c[k+'_s']=q['t_'+k]
            fields.append(c)
            f=PAPER/'fps'/method/f'scan{n}'
            a=R.verify(f);assert a['request']['source']==q['model']
            with (f/'render.csv').open() as fp:records=list(csv.DictReader(fp))
            assert len(records)==75
            assert [int(r['camera']) for r in records]==list(HELD)*3
            assert abs(1./mean(float(r['time_s']) for r in records)-a['fps'])<1.e-7
            rates.append(dict(scan=n,tag=method,fps=a['fps'],render_peak_b=a['peak'],seconds=1/a['fps'],receipt=sha(f/'verified.json')))
            if method!='K5':continue
            t=[r['seconds'] for r in rows]
            r0=dict(scan=n,tag='K5',t1=t[0],t2=t[1],t3=t[2],mean_s=mean(t),span=max(t)-min(t),field_s=mean(v['field'] for v in rows),
                peak_mib=max(r['peak_mib'] for r in rows),model_mb=mean(v['model_bytes'] for v in rows)*1e-6)
            kc.append(r0)
            if n in SIX:
                w=[w for w in resident if w['scan']==n and w['repeat']]
                assert len(w)==3
                loaders.append(dict(scan=n,tag='resident',mean_s=mean(z['seconds'] for z in w),field_s=mean(z['field'] for z in w)))
    vals={(r['tag'],r['scan']):r for r in kc+loaders}
    tests=comparison(vals,'resident','K5',SIX,['mean_s','field_s'],[],'six',{},['mean_s','field_s'])
    vals={(r['tag'],r['scan']):r for r in fields}
    for a,b in [('K5Center','DPGS'),('K5','DPGS'),('K5','MAtCha'),('K5','MAtChaDA3'),('K5','K5Center')]:
        ns=ALL if b=='K5Center' else L.COMPARE
        tests+=comparison(vals,a,b,ns,['seconds','native','field','bytes'],[],'all15' if len(ns)==15 else 'checks2',{},['seconds','native','field','bytes'])
    for ns,key in [(ALL,'all15'),(SIX,'six')]:
        v=[r for r in kc if r['scan'] in ns]
        t=[r['mean_s'] for r in v]
        out=dict(group=key,scenes=len(v),mean=mean(t),median=median(t),span=mean(r['span'] for r in v),field=mean(r['field_s'] for r in v),
            peak=max(r['peak_mib'] for r in v),model=mean(r['model_mb'] for r in v),**T.interval(np.asarray(t)[T.samples(len(t))[0]].mean(1)))
        summary.append(out)
        print('T52',key,*[round(x,6) for x in (out['mean'],out['median'],out['span'],out['lo95'],out['hi95'],out['field'],out['model'])],flush=True)
    print('W52',*[round(tests[0][k],7) for k in ['mean_x','mean_y','ratio','ratio_lo95','ratio_hi95','p_exact']],flush=True)
    finish('timing',dict(cold=kc,resident=loaders,first=fields,fps=rates,contrasts=tests,summary=summary),[sha((d/'verified.json')) for d in [raw,p]])
def dtu():
    geom=verified('geometry');vis=verified('views')
    v={(r['tag'],r['scan']):r for r in vis}
    c0=['keep','d2s_keep','s2d_keep','F1','F5','d2s_F1','s2d_F1','cap20','bad']
    c1=[a+'_'+b for a in ('whole','fg') for b in ('psnr','ssim','L5','L200','miss_rate','hit5')]
    higher=['F1','F5','d2s_F1','s2d_F1']+[a+'_'+b for a in ('whole','fg') for b in ('psnr','ssim','hit5')]
    values=[];summary=[];tests=[];spread=[];inter=[]
    for g in geom:
        tag,n=g['tag'],g['scan']
        x=dict(tag=tag,scan=n,provenance=g['provenance'],mesh=g['mesh'],**{k:g[k] for k in c0})
        if (tag,n) in v:
            q=v[tag,n];x.update(model=q['model'],**{k:q[k] for k in c1})
        values.append(x)
    rows={(r['tag'],r['scan']):r for r in values}
    for name in sorted(set(r['tag'] for r in values)):
        for ns,label in [(ALL,'all15'),(F.DEV,'dev4'),(SIX,'six'),(F.FIVE,'rest5'),(L.COMPARE,'checks2')]:
            if not all((name,n) in rows for n in ns):continue
            cols=c0+c1 if (name,ns[0]) in v else c0
            t=dict(tag=name,group=label,n=len(ns),**{k:mean(rows[name,n][k] for n in ns) for k in cols});summary.append(t)
            if label in ('all15','checks2') and (label=='all15' or name not in F.TAGS+['D7','D0','D3']):
                print('TAB52',label,name,*[round(t[k],6) for k in ('keep','d2s_keep','s2d_keep','F1','cap20','whole_psnr','fg_psnr','fg_L200') if k in t],flush=True)
    comparisons=[('111',x) for x in F.TAGS[:-1]]+[('D7','D3'),('D7','D0'),('K5','K5Center'),('K5','111'),('K5','D7'),('K5-r2','K5'),('K5-r3','K5')]
    for a,b in comparisons:
        for ns,label in [(ALL,'all15'),(F.DEV,'dev4'),(SIX,'six'),(F.FIVE,'rest5')]:
            tests+=comparison(rows,a,b,ns,c0+c1,higher,label,{})
    for a,b in [('K5',PAST),('K5Center',PAST),('K5Center','DPGS'),('K5','DPGS'),('K5Center','DPgrid'),('K5sil','DPsil'),('K5','MAtCha'),('K5','MAtChaDA3'),('K5','M0grid'),('K5','M1grid'),('MAtChaDA3','MAtCha'),('DPsil','DPgrid'),('K5sil','K5Center')]:
        ns=SIX if b==PAST else L.COMPARE
        cols=c0+c1 if (a,ns[0]) in v and (b,ns[0]) in v else c0
        tests+=comparison(rows,a,b,ns,cols,higher,'historical6' if b==PAST else 'checks2',{})
    for n in ALL:
        x=[rows[t,n] for t in ('K5','K5-r2','K5-r3')]
        spread.append(dict(scan=n,**{k:max(r[k] for r in x)-min(r[k] for r in x) for k in c0+c1},cd1=x[0]['keep'],cd2=x[1]['keep'],cd3=x[2]['keep']))
        z={t:rows[t,n]['keep'] for t in F.TAGS}
        inter.append(dict(scan=n,M=z['011']-z['111'],T=z['101']-z['111'],S=z['110']-z['111'],all=z['000']-z['111'],
            MxS=(z['010']-z['011'])-(z['110']-z['111']),TxS=(z['100']-z['101'])-(z['110']-z['111']),
            MxT=(z['001']-z['011'])-(z['101']-z['111']),D3_D7=rows['D3',n]['keep']-rows['D7',n]['keep'],D0_D7=rows['D0',n]['keep']-rows['D7',n]['keep']))
    for k in ('MxS','TxS','MxT'):
        tests.append(dict(group='all15',x=k,y='zero',metric='keep',unit='mm',**T.dist(list(ALL),[r[k] for r in inter],[0]*15,-1)))
    finish('dtu',dict(scene=values,summary=summary,contrasts=tests,spread=spread,margin=inter),[sha(PAPER/k/'verified.json') for k in ('geometry','views')])
def eth():
    events=verified('external')
    meta=Z.CAM['registration']
    main=tuple(meta['scenes']);sites=tuple(meta['sites'])
    cols='hit2 hit5 hit10 hit20 valid cap20 psnr ssim conditional_cm'.split()
    inc=['hit2','hit5','hit10','hit20','valid','psnr','ssim']
    stats=[];sums=[]
    for key,ns in [('new6',main),('sites4',sites),('indoor',meta['indoor']),('outdoor',meta['outdoor'])]:
        for sel in ('near','all','far','source'):
            rows={(r['arm'],r['scene']):r for r in events if r['part']==sel}
            if any((a,n) not in rows for n in ns for a in Z.ETH):continue
            for a in Z.ETH:
                sub=[rows[a,n] for n in ns]
                c={k:mean(r[k] for r in sub) if all(r[k] is not None for r in sub) else None for k in cols}
                sums.append(dict(group=key,part=sel,arm=a,n=len(ns),cameras=sum(r['views'] for r in sub),black=sum(r['black'] for r in sub),**c))
            for alt in ('D3','D0'):
                valid=[c for c in cols if all(rows[a,n][c] is not None for a in ('D7',alt) for n in ns)]
                stats+=comparison(rows,'D7',alt,ns,valid,inc,key+'-'+sel,{})
    for v in stats:
        if v['group'] in ['new6-near','sites4-near','new6-all','sites4-all'] and v['metric'] in ['hit5','psnr']:
            print('PAIR_ETH',v['group'],v['y'],v['metric'],*[round(v[k],7) for k in ['diff','wins','lo95','hi95','p_exact','jack_low','jack_high']],flush=True)
    finish('eth',dict(summary=sums,contrasts=stats,scene=events),[sha(PAPER/'external/verified.json')])
if __name__=='__main__':
    gate();T.selftest()
    {'time':timing,'dtu':dtu,'eth':eth}[sys.argv[1]]()
