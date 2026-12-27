"""R172 source-preserving paired tests and registered development gates."""
from pathlib import Path
import os,sys,math,csv,itertools
import numpy as np
from statistics import fmean
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path.insert(0,str(J/'src/1c299b9c5d2eeee0ad8693357baf4cb7afd44026'))
import r172_measure as M
from r172_measure import R,B,O,read,sha,match,SCANS
assert M.P=='7fc8201e82c258101080daa47eeb36c6d8c70beb41a64196ffbe1f86779af35c'
sys.path.insert(0,str(J/'src/e66ebed10bce386d218529db23ca1089280676ea'))
import r171_report as Q
assert Q.P=='76381ea8245905c64d96ac493c9cb9ce60f220acdc1a68c03e4e72b30bd57803'
P=sha(Path(__file__))
GEOM=M.G
VIEW=tuple(a+'_'+b for a in ['fg','whole'] for b in ['miss_pct','h1','h5','L200','L5','L20','overlap_pct','early_pct','late_pct','coverage'])
TOPO=('faces','vertices','area_mm2','components','tiny','bdensity','boundary_mm','nonmanifold','nonmanifold_ppm','largest','minor','degenerate','orientation_conflicts','edge50','edge99','unreferenced')
KEYS=GEOM+VIEW+TOPO
def decision(diff):
    assert len(diff)==4
    mean=lambda c:fmean(r[c] for r in diff)
    n=sum(r['keep']<0 for r in diff);bad=max(r['keep'] for r in diff)
    tiny=sum(r['tiny']<0 for r in diff)
    bound=sum(r['bdensity']<0 for r in diff)
    either=sum(r['tiny']<0 or r['bdensity']<0 for r in diff)
    gate=dict(mean=mean('keep')<=-.005,wins=n>=3,worst=bad<=.02,accuracy=mean('d2s_keep')<=.005,
        completeness=mean('s2d_keep')<=.005,F1=mean('F1')>=-.10,miss=mean('fg_miss_pct')<=.2,cap=mean('cap20')<=.005)
    show=dict(mean=mean('keep')<=.01,worst=bad<=.03,F1=mean('F1')>=-.30,miss=gate['miss'],topology=either>=3)
    fails=lambda d:' '.join(k for k in d if not d[k]) or '-'
    return dict(geometry=all(gate.values()),display=all(show.values()),failed_geometry=fails(gate),failed_display=fails(show),
         wins=n,max_loss=bad,tiny_wins=tiny,boundary_wins=bound,either=either)
def check():
    clean=dict.fromkeys(KEYS,0.)
    clean.update(keep=-.005,d2s_keep=-.010,bdensity=-1.,fg_miss_pct=.2,F1=-.10)
    assert decision([clean]*4)['geometry'] and decision([clean]*4)['display']
    for key,value in [('F1',-.101),('fg_miss_pct',.201),('keep',-.0049),('s2d_keep',.0051),('cap20',.0051)]:
        assert not decision([dict(clean,**{key:value})]*4)['geometry']
    poor=dict(clean,keep=.031)
    assert not decision([clean]*3+[poor])['display']
    assert not decision([dict(clean,bdensity=1.)]*4)['display']
def delta_table(data,t,b,ids):
    dif=[dict(n=n,tag=t,base=b,**{k:data[t,n][k]-data[b,n][k] for k in KEYS}) for n in ids]
    n=len(ids)
    bs=np.random.default_rng(520023).integers(0,n,(10000,n))
    signs=2*((np.arange(2**n)[:,None]>>np.arange(n))&1)-1
    for k in KEYS:
        x=np.array([d[k] for d in dif],'f8')
        a,c=np.percentile(x[bs].mean(axis=1),[2.5,97.5])
        yield dict(tag=t,base=b,metric=k,count=n,avg=float(x.mean()),median=float(np.median(x)),
            min=float(x.min()),max=float(x.max()),negative=int((x<0).sum()),positive=int((x>0).sum()),lo95=a,hi95=c,
            p=float((np.abs((x*signs).sum(axis=1))>=abs(x.sum())).mean()))
def audit(n,t):
    built=B.verify(t,n)
    dest=M.D/t/f'summary/scan{n}'
    s=R.verify(dest)
    assert s['request']['seal']==sha(B.cell(t,n)/'verified.json')
    a=M.verify(n,t)
    assert a['tag']==t and a['n']==n and a['mesh']==built['mesh']['sha']
    assert all(math.isfinite(a[k]) for k in KEYS)
    assert abs(a['keep']-.5*(a['d2s_keep']+a['s2d_keep']))<1e-9
    folder=dest/'views'
    assert read(folder/'verified.json')['request']['views']==O.HOLD
    with (folder/'sanity.csv').open() as f:chk=list(csv.DictReader(f))
    with (folder/'cameras.csv').open() as f:v=list(csv.DictReader(f))
    assert len(v)==50 and len(chk)==2
    for k in VIEW:
        lbl,col=k.split('_',1)
        vs=[x for x in v if x['part']==lbl]
        assert sorted(int(x['camera']) for x in vs)==O.HOLD
        assert abs(fmean(float(x[col]) for x in vs)-a[k])<1.e-8
    assert sorted(int(z['view']) for z in chk)==sorted(O.DRAW)
    a.update(signature=sha(dest/'verified.json'),build=s['request']['seal'],seconds=sum(s['periods']),readout_peak=built['peak'],
        score_peak=s['peak'],cast_rays=sum(int(z['N']) for z in chk),cast_errors=sum(int(z['off_005']) for z in chk),
        median_max=max(float(z['median']) for z in chk),cast_miss=sum(int(z['vis_diff']) for z in chk))
    return a
def export(ids,tags,out,data,events):
    files=[]
    def put(key,z):
        dst=out/(key+'.csv');R.table(dst,z);files.append(dst)
    summary=[];paired=[];decisions=[];slim=[];other=[]
    for t in tags:
        batch=[data[t,n] for n in ids]
        means={k:fmean(row[k] for row in batch) for k in KEYS}
        cast=sum(x['cast_errors'] for x in batch)
        rays=sum(x['cast_rays'] for x in batch)
        summary.append(dict(tag=t,count=len(ids),**means,cast_errors=cast,cast_rays=rays,cast_miss=sum(x['cast_miss'] for x in batch),
            vram_max=max(max(x['readout_peak'],x['score_peak']) for x in batch)))
        print('SUMMARY172',t,len(ids),*[round(means[k],6) for k in GEOM+('fg_miss_pct','fg_L200','fg_overlap_pct','tiny','bdensity')],cast,rays,flush=True)
        for row in batch:
            fmt=lambda *ks:[format(row[k],'.6f') for k in ks]
            slim.append(dict(zip('tag n CD A C F1 F5 cap L200 miss hit1 hit5 overlap'.split(),[t,row['n']]+fmt(*GEOM,'fg_L200','fg_miss_pct','fg_h1','fg_h5','fg_overlap_pct'))))
            other.append(dict(zip('tag n vertices faces parts bad tiny length main area degenerate'.split(),[t,row['n'],row['vertices'],row['faces'],row['components'],row['nonmanifold']]+fmt('tiny','bdensity','largest','area_mm2')+[row['degenerate']])) )
        if t=='A':continue
        diff=[{k:data[t,n][k]-data['A',n][k] for k in KEYS} for n in ids]
        if ids==SCANS[:4]:
            d=decision(diff)
            decisions.append(dict(tag=t,**d))
            print('DECISION172',t,d,flush=True)
        for b in ['A']+({'L':['T'],'F':['T'],'P':['T','F','L']}.get(t,[])):
            if b not in tags:continue
            stat=list(delta_table(data,t,b,ids))
            print('PAIR172',t,b,*[round(stat[0][k],7) for k in ('avg','median','max','lo95','hi95','p')],stat[0]['negative'],flush=True)
            paired+=stat
    put('scores',[data[t,n] for t in tags for n in ids])
    put('summary',summary);put('tests',paired)
    if decisions:put('decisions',decisions)
    put('Mesh',slim);put('Topology',other)
    if events:put('Movement',events)
    lock={t+str(n):data[t,n]['signature'] for t in tags for n in ids}
    req=dict(program=P,builder=B.P,evaluator=M.P,control=Q.P,source=B.U.PIN,scans=ids,group=tags,verified=lock,seed=520023)
    R.seal(out,req,files);R.verify(out,req)
    print('AUDITED172',out,sha(out/'verified.json'),flush=True)
def run(group):
    check()
    assert group=='dev'
    tags=['A']+list(B.TAGS)
    assert tags==['A','T','L','F','P']
    previous=J/'reports/171/analysis'/Q.P[:12]/'dev-A_B0_B_D_H_E_C'
    match(previous/'verified.json','f7bf3f49b88f308b0cf79405f601f9351a7311c93f1cf76e716d7e95962214d8')
    pin=R.verify(previous)['request']['verified']
    data={};moves=[]
    for n in SCANS[:4]:
        q=Q.audit(n,'A')
        assert pin['A'+str(n)]==q['signature']
        data['A',n]=q
        conn=set()
        for t in B.TAGS:
            m=audit(n,t);data[t,n]=m
            b=B.verify(t,n)
            org=Q.B.verify('A',n)
            for k in ['seal','model','median','source','views']:assert b['request'][k]==org['request'][k]
            z=read(B.cell(t,n)/'readout.json')
            assert m['faces']+z['removed']==q['faces'] and z['peak_mm']<=.6500001
            assert [(p['view'],p['repairs']) for p in z['inputs']]==[(22,0),(25,0),(28,0)]
            if t=='T':assert z['peak_mm']==0
            conn.add((z['connectivity'],m['vertices'],m['faces']))
            moves.append(dict(n=n,tag=t,**{k:z[k] for k in ('avg_mm','signed','peak_mm','clipped','removed','connectivity')}))
        assert len(conn)==1
    export(SCANS[:4],tags,J/'reports/171/analysis'/P[:12]/'dev-A_T_L_F_P',data,moves)
if __name__=='__main__':run(sys.argv[1])
