"""Read-only post-seal diagnostic of interacting K5 interventions on identical held rays.
No model search, no new reconstructions. Frozen camera order and masks. Replay checked
against the pre-existing depth, alpha and median-ID hash for every field and camera.
Counterfactual patterns across fully fitted fields are not within-model training histories.
"""
from r52_seal import *
import r52_views as V
from experiments import r33_full as E
import torch,numpy as np,gc
from statistics import mean,median
import r52_paired as T
PROG=sha(Path(__file__))
ROOT=PAPER/'paths'/PROG[:12]
FULL=tuple(F.TAGS)
EXTRA=('D7','D3','D0','K5','K5Center','K5-r2','K5-r3')
TAGS=FULL+EXTRA
PAIRS=[('M','011','111'),('T','101','111'),('S','110','111'),('all','000','111'),
       ('D3','D3','D7'),('D0','D0','D7'),('crop','K5Center','K5'),
       ('repeat2','K5','K5-r2'),('repeat3','K5','K5-r3')]
LEVELS=(1,5,20)
SPEC=dict(gate=gate()[1],code=PROG,fields=list(TAGS),patterns=list(FULL),view_table=sha(PAPER/'views/verified.json'),
    chain='bits ordered as patterns in this receipt, from least significant to most significant. Tests 1/5/20mm on exactly the original positive-depth reference.',
    states='0 within 5 mm, 1 early, 2 late, 3 absent. source-pixel ID correspondence only for the same grid, never compare cropped and native ids.',
    parents=[list(a) for a in PAIRS],cutoffs=list(LEVELS),units='counts per view, then equal camera and equal scene rates in percentage points',
    scope='post hoc descriptive check of frozen factorial arms, repetitions and initializers. No selection. Same ray is not the same surfel. No completion.')
def rows(f):
    with f.open() as z:return list(csv.DictReader(z))
def records(n):
    info={}
    for t in TAGS:
        h=O/'views'/t/f'scan{n}';w=R.verify(h)
        u=read(h/'summary.json')
        assert w['request']['gate']==SPEC['gate'] and u['model']==gate()[0]['dtu'][str(n)]['fields'][t]['sha']
        p=J/u['origin'];match(p/'verified.json',u['proof']);R.verify(p)
        hs={int(r['camera']):r for r in rows(p/'hash.csv')}
        ms={(int(r['camera']),r['part']):r for r in rows(p/'metrics.csv')}
        assert set(hs)==set(HELD) and len(ms)==50
        info[t]=hs,ms
    return info
def masks(b):
    return {t:(b&(1<<j))!=0 for j,t in enumerate(FULL)}
def summarize(counts):
    a=masks(np.arange(256))
    def N(x):return int(counts[x].sum())
    p=a['010'];m=a['110'];s=a['011'];both=a['111']
    gain=~m&both;loss=m&~both
    # Each category is a subset of the S gain conditional on final M and T.
    d=dict(n=int(counts.sum()),gain=N(gain),loss=N(loss),base=N(p),final=N(both),
        already=N(gain&p&s),replace=N(gain&~p&s),joint=N(gain&~p&~s),reversal=N(gain&p&~s),
        noS_damage=N(p&~m),noS_fix=N(~p&m),withS_damage=N(s&~both),withS_fix=N(~s&both),
        noS_Mnet=N(m)-N(p),withS_Mnet=N(both)-N(s),noM_Snet=N(s)-N(p),
        net=N(both)-N(m),overlap=N(gain&p),unique111=N(both&(np.arange(256)==(1<<FULL.index('111')))),
        unanimous_yes=int(counts[-1]),unanimous_no=int(counts[0]))
    d['interaction']=d['net']-d['noM_Snet']
    assert d['interaction']==d['withS_Mnet']-d['noS_Mnet']
    assert d['gain']==sum(d[k] for k in ['already','replace','joint','reversal']) and d['net']==d['gain']-d['loss']
    assert d['overlap']==d['already']+d['reversal'] and d['unique111']<=d['joint']
    return d
def test():
    assert set(FULL)=={format(i,'03b') for i in range(8)}
    x=summarize(np.eye(1,256,128,dtype=int)[0])
    assert x['joint']==x['gain']==x['unique111']==1 and x['loss']==0
    x=summarize(np.ones(256,dtype=int))
    assert x['gain']==x['loss']==64 and x['joint']==x['already']==16 and x['interaction']==0 and x['overlap']==32
    print('PATH52_TEST',PROG,flush=True)
def binc(x,idx,n):
    a=x[idx].detach().cpu().numpy()
    return np.bincount(a,minlength=n)
@torch.no_grad()
def replay(n):
    assert n in ALL
    spec=dict(SPEC,scan=n)
    d=ROOT/f'scan{n}'
    if (d/'verified.json').exists():R.verify(d,spec);return
    data=records(n);begin=time.monotonic()
    views,truth=V.bank(n)
    models={t:V.prediction(n,t,None) for t in TAGS}
    patt=[];effect=[];tensor=[]
    for v,k,e,im,y,regions in views:
        dy={};ids={};st={};valid=y>0
        for t in TAGS:
            r=models[t][0](v,k,e);V.W.check(r)
            hashes=data[t][0][v]
            for key in ('z','id','alpha'):assert E.msha(r[key])==hashes[key],(n,t,v,key)
            z=E.depths(r['z']);ids[t]=r['id'].reshape_as(y)
            assert torch.equal(ids[t]>=0,z.isfinite())
            a=z-y.double();dy[t]=a.abs()
            st[t]=torch.where(dy[t]<=5,0,torch.where(a < -5,1,torch.where(z.isfinite(),2,3))).byte()
            del r
        for name,(mask,_) in regions.items():
            assert name in ('whole','fg')
            idx=mask&valid;N=int(idx.sum());assert N>0
            meta=dict(scan=n,camera=v,part=name)
            for cutoff in LEVELS:
                code=torch.zeros_like(y,dtype=torch.uint8)
                for j,t in enumerate(FULL):code.add_((dy[t]<=cutoff).byte()*(1<<j))
                cnt=binc(code,idx,256);assert cnt.shape==(256,) and cnt.sum()==N
                if cutoff in (1,5):
                    for t,sel in masks(np.arange(256)).items():
                        u=data[t][1][v,name]
                        assert int(cnt[sel].sum())==int(u['within'+str(cutoff)]) and int(u['n'])==N
                patt.append(dict(**meta,threshold=cutoff,**summarize(cnt)));tensor.append(cnt.astype('<u4'))
            for arm,a,b in PAIRS:
                base=4*st[a]+st[b]
                different=(ids[a]!=ids[b])&(st[a]!=3)&(st[b]!=3)
                if arm=='crop':different.zero_()
                comb=binc(base+16*different.byte(),idx,32).reshape(2,4,4)
                m=comb.sum(0)
                for t,y0 in ((a,m.sum(1)),(b,m.sum(0))):
                    u=data[t][1][v,name]
                    assert [int(u[k]) for k in ('within5','early','late','miss')]==y0.tolist(),(n,t,v,name,y0)
                assert int(m.sum())==N
                effect.append(dict(**meta,arm=arm,before=a,after=b,n=N,gain=int(m[1:,0].sum()),loss=int(m[0,1:].sum()),
                    from_miss=int(m[3,0]),to_miss=int(m[0,3]),from_early=int(m[1,0]),to_early=int(m[0,1]),
                    from_late=int(m[2,0]),to_late=int(m[0,2]),same_hit=int(m[0,0]),
                    changed_gain=int(comb[1,1:3,0].sum()) if arm!='crop' else None,
                    changed_loss=int(comb[1,0,1:3].sum()) if arm!='crop' else None,
                    L200_gain=float((dy[a].clamp_max(200)[idx]-dy[b].clamp_max(200)[idx]).mean())))
        del dy,st,ids
    assert len(views)==25 and len(patt)==150 and len(effect)==450
    R.table(d/'path.csv',patt);R.table(d/'transitions.csv',effect)
    with R.produce(d/'histogram.npz') as w:np.savez_compressed(w,cells=np.stack(tensor))
    R.seal(d,spec,[d/'path.csv',d/'transitions.csv',d/'histogram.npz'],seconds=time.monotonic()-begin)
    R.verify(d,spec)
    print('PATH52',n,len(views)*len(models),round(time.monotonic()-begin,3),sha(d/'verified.json'),flush=True)
def shift(r,k):return float(r[k])*100./int(r['n'])
def combine():
    paths=[];effects=[];signed=[];raw=[];proof={}
    for n in ALL:
        d=ROOT/f'scan{n}';R.verify(d,dict(SPEC,scan=n));proof[str(n)]=sha(d/'verified.json')
        p=rows(d/'path.csv');z=rows(d/'transitions.csv')
        with np.load(d/'histogram.npz',allow_pickle=False) as ar:
            m=ar['cells'];assert m.shape==(150,256)
            assert all(all(int(r[k])==v for k,v in summarize(x).items()) for r,x in zip(p,m))
        for part in ('whole','fg'):
            for level in LEVELS:
                a=[t for t in p if t['part']==part and int(t['threshold'])==level]
                assert len(a)==25 and len({t['camera'] for t in a})==25
                c={k:mean(shift(r,k) for r in a) for k in a[0] if k not in ('scan','camera','part','threshold','n')}
                for k in ('already','replace','joint','reversal','overlap','unique111'):
                    c[k+'_pct']=100*c[k]/c['gain'] if c['gain']>0 else None
                paths.append(dict(scan=n,part=part,threshold=level,**c))
            for key,x,y in PAIRS:
                a=[t for t in z if t['part']==part and t['arm']==key]
                assert len(a)==25 and all(r['before']==x and r['after']==y for r in a)
                c={k:mean(shift(r,k) for r in a) for k in a[0] if k not in ('scan','camera','part','arm','n','before','after','L200_gain') and a[0][k]!=''}
                c.update(net=c['gain']-c['loss'],turnover=c['gain']+c['loss'],coverage=c['from_miss']-c['to_miss'],
                    early=c['from_early']-c['to_early'],late=c['from_late']-c['to_late'],L200_gain=mean(float(r['L200_gain']) for r in a))
                assert abs(c['net']-c['coverage']-c['early']-c['late'])<1.e-8
                if key=='S':
                    u=next(r for r in paths if r['scan']==n and r['part']==part and r['threshold']==5)
                    assert all(abs(c[k]-u[k])<1.e-9 for k in ['net','gain','loss'])
                effects.append(dict(scan=n,part=part,arm=key,**c))
    for part in ('whole','fg'):
        for selector,bank,labels in [('threshold',paths,LEVELS),('arm',effects,[v[0] for v in PAIRS])]:
            for name in labels:
                selected=[r for r in bank if r['part']==part and r[selector]==name]
                assert [r['scan'] for r in selected]==list(ALL)
                avg={k:mean(r[k] for r in selected) for k in selected[0] if k not in ('scan','part',selector) and all(t[k]!=None for t in selected)}
                raw.append(dict(kind=selector,key=name,part=part,**avg))
                keys=['net','gain','loss','interaction','overlap_pct','joint_pct'] if selector=='threshold' else ['net','turnover','coverage','L200_gain']
                for k in keys:
                    if k not in avg:continue
                    q=T.dist(list(ALL),[r[k] for r in selected],[0]*15,1)
                    signed.append(dict(kind=selector,key=name,part=part,metric=k,**q))
                if part=='whole':
                    cols=['gain','loss','already_pct','replace_pct','joint_pct','reversal_pct','overlap_pct','unique111_pct','interaction'] if selector=='threshold' else ['gain','loss','net','coverage','early','late','L200_gain']
                    print('TURN52',name,*[round(avg[c],6) if c in avg else None for c in cols],flush=True)
    out=ROOT/'total';files=[]
    for key,a in [('path',paths),('effects',effects),('mean',raw),('paired',signed)]:
        f=out/(key+'.csv');R.table(f,a);files.append(f)
    R.put(out/'audit.json',dict(path=paths,effects=effects,summary=raw,paired=signed));files.append(out/'audit.json')
    R.seal(out,dict(program=PROG,policy=SPEC,inputs=proof),files);R.verify(out)
    print('PATHS52_DONE',len(proof),15*25*15,sha(out/'verified.json'),flush=True)
if __name__=='__main__':
    test()
    if sys.argv[1]=='combine':combine()
    else:
        assert sys.argv[1]=='run'
        V.start('native')
        for n in ([int(t) for t in sys.argv[2:]] or ALL):replay(n);gc.collect();torch.cuda.empty_cache()
